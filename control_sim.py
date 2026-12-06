"""Mamdani energy FIS, 15-minute room thermal simulator, and four controllers.

The plant is a discrete RC zone. HVAC thermal power drives ``T_indoor`` toward
``T_set`` up to a rated capacity (cooling when the zone is above the setpoint,
heating when it is below). Bidirectional tracking is required for the
chronological test split, which falls in the heating season; a cooling-only
coil cannot hold the comfort band against the outdoor temperatures in that split.

Evaluation cost on a logged trajectory is

    J = w1 * sum_t E_total(t) + w2 * sum_t V_comfort(t).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import skfuzzy as fuzz
import torch
from skfuzzy import control as ctrl
from sklearn.preprocessing import MinMaxScaler
from torch import nn

from config import Config, DEFAULT_CONFIG

METHOD_ORDER: Tuple[Tuple[str, str], ...] = (
    ("fixed_schedule", "Fixed schedule"),
    ("pid", "PID"),
    ("reactive_flc", "Reactive FLC"),
    ("lstm_mamdani", "LSTM-Mamdani"),
)


@dataclass(frozen=True)
class ControlAction:
    """Crisp actuation u* = [T_set, D_light, M_plug]."""

    t_set: float
    d_light: float
    m_plug: float


@dataclass(frozen=True)
class ControlObs:
    """Measurements available to a controller at the start of a 15-minute step."""

    timestamp: pd.Timestamp
    t_indoor: float
    t_outdoor: float
    occupancy: float
    window: np.ndarray  # (lookback, 2): past occupancy and raw indoor °C


RoomId = Union[int, str]


def _room_key(value: object) -> RoomId:
    """Keep numeric ids as ints and named rooms (``Living_Room``) as strings."""
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text
    if isinstance(value, (int, np.integer)):
        return int(value)
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)


@dataclass
class RoomSimResult:
    """Closed-loop log and scalar metrics for one room and one controller."""

    room_id: RoomId
    method: str
    frame: pd.DataFrame
    metrics: Dict[str, float]


def _clip_to_universe(value: float, universe: np.ndarray, eps: float = 1e-6) -> float:
    """Clip a crisp input strictly inside the universe so every MF has support."""
    lo = float(universe[0]) + eps
    hi = float(universe[-1]) - eps
    if hi <= lo:
        return float(universe[0])
    return float(np.clip(value, lo, hi))


def _bilinear(grid_a: np.ndarray, grid_b: np.ndarray, table: np.ndarray, a: float, b: float) -> float:
    """Bilinear sample of a centroid lookup. ``table`` is indexed ``[ia, ib]``."""
    a = float(np.clip(a, grid_a[0], grid_a[-1]))
    b = float(np.clip(b, grid_b[0], grid_b[-1]))
    i = int(np.searchsorted(grid_a, a, side="right") - 1)
    j = int(np.searchsorted(grid_b, b, side="right") - 1)
    i = min(max(i, 0), len(grid_a) - 2)
    j = min(max(j, 0), len(grid_b) - 2)
    a0, a1 = float(grid_a[i]), float(grid_a[i + 1])
    b0, b1 = float(grid_b[j]), float(grid_b[j + 1])
    ta = 0.0 if a1 == a0 else (a - a0) / (a1 - a0)
    tb = 0.0 if b1 == b0 else (b - b0) / (b1 - b0)
    v00 = float(table[i, j])
    v01 = float(table[i, j + 1])
    v10 = float(table[i + 1, j])
    v11 = float(table[i + 1, j + 1])
    return (
        v00 * (1.0 - ta) * (1.0 - tb)
        + v01 * (1.0 - ta) * tb
        + v10 * ta * (1.0 - tb)
        + v11 * ta * tb
    )


def _fill_nonfinite(grid: np.ndarray, fallback: float) -> np.ndarray:
    """Replace failed defuzzification cells from finite 4-neighbors."""
    out = grid.copy()
    if not np.isfinite(fallback):
        fallback = 0.0
    for _ in range(12):
        if np.isfinite(out).all():
            return out
        filled = out.copy()
        holes = np.argwhere(~np.isfinite(out))
        for i, j in holes:
            neigh: List[float] = []
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = int(i + di), int(j + dj)
                if 0 <= ni < out.shape[0] and 0 <= nj < out.shape[1] and np.isfinite(out[ni, nj]):
                    neigh.append(float(out[ni, nj]))
            if neigh:
                filled[i, j] = float(np.mean(neigh))
        out = filled
    return np.where(np.isfinite(out), out, fallback)


class MamdaniEnergyFIS:
    """3-input-term Mamdani controller for setpoint, lighting, and plugs.

    Inputs
        occ_pred in [0, 1]: Low / Medium / High
        thermal_error = T_indoor - T_target in [-4, 4]: Negative / Zero / Positive
    Outputs
        t_set in the configured HVAC bounds (default [22, 28])
        d_light in [0, 100]
        m_plug in [0, 1]

    Nine rules. Conjunction is ``min``, rule aggregation is ``max``, and each
    crisp output is the centroid of the aggregated set. Online queries are
    clipped into the antecedent universes and read from a centroid grid so a
    boundary sample cannot produce an empty-area defuzzification error.
    """

    # occ, error, t_set, d_light, m_plug
    # Vacancy relaxes the setpoint toward the cheap edge of the band:
    # Low when the zone is cold (less heating), High when it is hot (less cooling).
    # Occupied rules hold the comfort centroid, and cool/heat harder only when
    # the zone is hot and occupancy is high. Lights and plugs follow occupancy.
    RULES: Tuple[Tuple[str, str, str, str, str], ...] = (
        ("Low", "Negative", "Low", "Low", "Low"),
        ("Low", "Zero", "Medium", "Low", "Low"),
        ("Low", "Positive", "High", "Low", "Low"),
        ("Medium", "Negative", "Medium", "Medium", "Medium"),
        ("Medium", "Zero", "Medium", "Medium", "Medium"),
        ("Medium", "Positive", "Medium", "Medium", "Medium"),
        ("High", "Negative", "Medium", "High", "High"),
        ("High", "Zero", "Medium", "High", "High"),
        ("High", "Positive", "Low", "High", "High"),
    )

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or DEFAULT_CONFIG
        t_lo, t_hi = self.config.control.hvac_bounds
        self.t_lo = float(t_lo)
        self.t_hi = float(t_hi)
        self.t_fallback = float(self.config.control.t_target)

        self.occ = ctrl.Antecedent(np.linspace(0.0, 1.0, 101), "occ_pred")
        self.err = ctrl.Antecedent(np.linspace(-4.0, 4.0, 161), "thermal_error")
        self.t_set = ctrl.Consequent(np.linspace(self.t_lo, self.t_hi, 121), "t_set")
        self.d_light = ctrl.Consequent(np.linspace(0.0, 100.0, 101), "d_light")
        self.m_plug = ctrl.Consequent(np.linspace(0.0, 1.0, 101), "m_plug")

        self.occ["Low"] = fuzz.trapmf(self.occ.universe, [0.00, 0.00, 0.25, 0.50])
        self.occ["Medium"] = fuzz.trimf(self.occ.universe, [0.25, 0.50, 0.75])
        self.occ["High"] = fuzz.trapmf(self.occ.universe, [0.50, 0.75, 1.00, 1.00])

        self.err["Negative"] = fuzz.trapmf(self.err.universe, [-4.0, -4.0, -1.5, 0.0])
        self.err["Zero"] = fuzz.trimf(self.err.universe, [-1.5, 0.0, 1.5])
        self.err["Positive"] = fuzz.trapmf(self.err.universe, [0.0, 1.5, 4.0, 4.0])

        span = self.t_hi - self.t_lo
        self.t_set["Low"] = fuzz.trapmf(
            self.t_set.universe,
            [self.t_lo, self.t_lo, self.t_lo + 0.16 * span, self.t_lo + 0.36 * span],
        )
        self.t_set["Medium"] = fuzz.trimf(
            self.t_set.universe,
            [self.t_lo + 0.20 * span, self.t_lo + 0.42 * span, self.t_lo + 0.64 * span],
        )
        self.t_set["High"] = fuzz.trapmf(
            self.t_set.universe,
            [self.t_lo + 0.50 * span, self.t_lo + 0.74 * span, self.t_hi, self.t_hi],
        )

        self.d_light["Low"] = fuzz.trapmf(self.d_light.universe, [0.0, 0.0, 10.0, 30.0])
        self.d_light["Medium"] = fuzz.trimf(self.d_light.universe, [20.0, 50.0, 80.0])
        self.d_light["High"] = fuzz.trapmf(self.d_light.universe, [70.0, 85.0, 100.0, 100.0])

        self.m_plug["Low"] = fuzz.trapmf(self.m_plug.universe, [0.00, 0.00, 0.10, 0.35])
        self.m_plug["Medium"] = fuzz.trimf(self.m_plug.universe, [0.25, 0.50, 0.75])
        self.m_plug["High"] = fuzz.trapmf(self.m_plug.universe, [0.65, 0.85, 1.00, 1.00])

        rules = []
        for idx, (occ_term, err_term, t_term, light_term, plug_term) in enumerate(self.RULES, start=1):
            antecedent = self.occ[occ_term] & self.err[err_term]
            consequent = (
                self.t_set[t_term],
                self.d_light[light_term],
                self.m_plug[plug_term],
            )
            rules.append(
                ctrl.Rule(
                    antecedent,
                    consequent,
                    label=f"r{idx}_{occ_term}_{err_term}",
                    and_func=np.fmin,
                    or_func=np.fmax,
                )
            )
        self.system = ctrl.ControlSystem(rules)
        self._compiled = False
        self._last_error = ""
        self.occ_grid = np.linspace(0.0, 1.0, 41)
        self.err_grid = np.linspace(-4.0, 4.0, 61)
        self.tables: Dict[str, np.ndarray] = {}

    def compile(self) -> None:
        """Evaluate the centroid surface on a dense grid (min / max / centroid)."""
        if self._compiled:
            return
        if self._load_centroid_cache():
            self._compiled = True
            return
        n_occ = len(self.occ_grid)
        n_err = len(self.err_grid)
        t_grid = np.full((n_occ, n_err), np.nan)
        light_grid = np.full((n_occ, n_err), np.nan)
        plug_grid = np.full((n_occ, n_err), np.nan)
        for i, occ in enumerate(self.occ_grid):
            for j, err in enumerate(self.err_grid):
                t_set, d_light, m_plug = self._evaluate_point(float(occ), float(err))
                t_grid[i, j] = t_set
                light_grid[i, j] = d_light
                plug_grid[i, j] = m_plug
        failed = int(np.isnan(t_grid).sum())
        if failed:
            print(f"Centroid failed on {failed}/{t_grid.size} cells ({self._last_error}).")
        if failed > 0.05 * t_grid.size:
            raise RuntimeError(
                f"Mamdani defuzzification failed on {failed}/{t_grid.size} cells. Last error: {self._last_error}"
            )
        self.tables = {
            "t_set": np.clip(_fill_nonfinite(t_grid, self.t_fallback), self.t_lo, self.t_hi),
            "d_light": np.clip(_fill_nonfinite(light_grid, 0.0), 0.0, 100.0),
            "m_plug": np.clip(_fill_nonfinite(plug_grid, 0.0), 0.0, 1.0),
        }
        self._save_centroid_cache()
        self._compiled = True

    def _centroid_cache_candidates(self) -> Tuple[Path, Path]:
        from data_model import _bundle_dir, app_dir

        bundled = _bundle_dir() / "models" / "fis_centroid.npz"
        local = app_dir() / "models" / "fis_centroid.npz"
        return bundled, local

    def _load_centroid_cache(self) -> bool:
        bundled, local = self._centroid_cache_candidates()
        path = bundled if bundled.is_file() else local
        if not path.is_file():
            return False
        try:
            cached = np.load(path)
            occ = np.asarray(cached["occ_grid"], dtype=float)
            err = np.asarray(cached["err_grid"], dtype=float)
            if occ.shape != self.occ_grid.shape or err.shape != self.err_grid.shape:
                return False
            if not np.allclose(occ, self.occ_grid) or not np.allclose(err, self.err_grid):
                return False
            self.tables = {
                "t_set": np.asarray(cached["t_set"], dtype=float),
                "d_light": np.asarray(cached["d_light"], dtype=float),
                "m_plug": np.asarray(cached["m_plug"], dtype=float),
            }
        except (OSError, KeyError, ValueError):
            return False
        return all(name in self.tables for name in ("t_set", "d_light", "m_plug"))

    def _save_centroid_cache(self) -> None:
        _bundled, local = self._centroid_cache_candidates()
        try:
            local.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                local,
                occ_grid=self.occ_grid,
                err_grid=self.err_grid,
                t_set=self.tables["t_set"],
                d_light=self.tables["d_light"],
                m_plug=self.tables["m_plug"],
            )
        except OSError:
            return

    def _new_simulation(self) -> ctrl.ControlSystemSimulation:
        try:
            return ctrl.ControlSystemSimulation(self.system, clip_to_bounds=True, cache=False)
        except TypeError:
            return ctrl.ControlSystemSimulation(self.system)

    def _evaluate_point(self, occ_pred: float, thermal_error: float) -> Tuple[float, float, float]:
        occ_c = _clip_to_universe(occ_pred, self.occ.universe)
        err_c = _clip_to_universe(thermal_error, self.err.universe)
        sim = self._new_simulation()
        sim.input["occ_pred"] = occ_c
        sim.input["thermal_error"] = err_c
        try:
            sim.compute()
            t_set = float(sim.output["t_set"])
            d_light = float(sim.output["d_light"])
            m_plug = float(sim.output["m_plug"])
        except (AssertionError, ValueError, KeyError, ZeroDivisionError, TypeError) as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            return float("nan"), float("nan"), float("nan")
        if not (np.isfinite(t_set) and np.isfinite(d_light) and np.isfinite(m_plug)):
            self._last_error = "non-finite centroid"
            return float("nan"), float("nan"), float("nan")
        return t_set, d_light, m_plug

    def infer(self, occ_pred: float, thermal_error: float) -> ControlAction:
        """Clip ``(occ_pred, e_t)`` and return the centroid actuation."""
        self.compile()
        occ_c = float(np.clip(occ_pred, 0.0, 1.0))
        err_c = float(np.clip(thermal_error, -4.0, 4.0))
        t_set = _bilinear(self.occ_grid, self.err_grid, self.tables["t_set"], occ_c, err_c)
        d_light = _bilinear(self.occ_grid, self.err_grid, self.tables["d_light"], occ_c, err_c)
        m_plug = _bilinear(self.occ_grid, self.err_grid, self.tables["m_plug"], occ_c, err_c)
        return ControlAction(
            t_set=float(np.clip(t_set, self.t_lo, self.t_hi)),
            d_light=float(np.clip(d_light, 0.0, 100.0)),
            m_plug=float(np.clip(m_plug, 0.0, 1.0)),
        )

    def input_memberships(self) -> Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]]:
        """Universe and membership arrays for the two antecedents."""

        def _pack(variable: ctrl.Antecedent) -> List[Tuple[str, np.ndarray, np.ndarray]]:
            packed = []
            for name, term in variable.terms.items():
                packed.append((str(name), np.asarray(variable.universe, dtype=float), np.asarray(term.mf, dtype=float)))
            return packed

        return {"occ_pred": _pack(self.occ), "thermal_error": _pack(self.err)}

    def surface_t_set(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(occ_grid, err_grid, t_set[occ, err])`` from the centroid table."""
        self.compile()
        return self.occ_grid, self.err_grid, self.tables["t_set"]


class RoomThermalEnv:
    """15-minute RC zone with internal gains and HVAC tracking of ``T_set``.

    Thermal balance over ``dt`` hours::

        T_free = T + dt/(R C) (T_out - T) + dt/C Q_gains
        T_next = T_free + clip(T_set - T_free, ± dt Q_max / C)

    ``Q_gains`` includes occupant sensible heat and the convective fraction of
    lighting and plug loads. HVAC electricity is ``|Q_hvac| / COP``.
    ``V_comfort`` is nonzero only while the room is occupied and ``T_indoor``
    is outside the comfort band; the step contribution is excess °C times dt.
    """

    C_KWH_PER_C = 1.8
    R_C_PER_KW = 5.5
    Q_HVAC_MAX_KW = 7.0
    COP = 3.2
    P_LIGHT_MAX_KW = 0.15
    P_PLUG_MAX_KW = 0.30
    P_OCC_KW = 0.12
    LIGHT_HEAT_FRAC = 0.90
    PLUG_HEAT_FRAC = 0.70

    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.dt_h = self.config.sampling_interval_min / 60.0
        self.t_target = float(self.config.control.t_target)
        self.comfort_low, self.comfort_high = (float(v) for v in self.config.control.comfort_band)
        self.t_lo, self.t_hi = (float(v) for v in self.config.control.hvac_bounds)
        self.w1 = float(self.config.control.w1)
        self.w2 = float(self.config.control.w2)
        self.t_indoor = self.t_target

    def reset(self, t_indoor: float) -> None:
        self.t_indoor = float(t_indoor)

    def step(
        self,
        action: ControlAction,
        occupancy: float,
        t_outdoor: float,
        timestamp: pd.Timestamp,
        room_id: RoomId,
    ) -> Dict[str, object]:
        occ = float(np.clip(occupancy, 0.0, 1.0))
        t_set = float(np.clip(action.t_set, self.t_lo, self.t_hi))
        d_light = float(np.clip(action.d_light, 0.0, 100.0))
        m_plug = float(np.clip(action.m_plug, 0.0, 1.0))

        p_light = (d_light / 100.0) * self.P_LIGHT_MAX_KW
        p_plug = m_plug * self.P_PLUG_MAX_KW
        q_gain = self.P_OCC_KW * occ + self.LIGHT_HEAT_FRAC * p_light + self.PLUG_HEAT_FRAC * p_plug

        t = self.t_indoor
        dt = self.dt_h
        c = self.C_KWH_PER_C
        t_free = t + (dt / (self.R_C_PER_KW * c)) * (float(t_outdoor) - t) + (dt / c) * q_gain
        max_delta = dt * self.Q_HVAC_MAX_KW / c
        t_next = t_free + float(np.clip(t_set - t_free, -max_delta, max_delta))
        t_next = float(np.clip(t_next, 8.0, 40.0))
        q_hvac = (t_next - t_free) * c / dt
        p_hvac = abs(q_hvac) / self.COP
        p_kw = float(p_hvac + p_light + p_plug)
        e_total = p_kw * dt

        if occ >= 0.5 and t_next < self.comfort_low:
            excess = self.comfort_low - t_next
        elif occ >= 0.5 and t_next > self.comfort_high:
            excess = t_next - self.comfort_high
        else:
            excess = 0.0
        v_comfort = float(excess * dt)

        self.t_indoor = t_next
        return {
            "timestamp": timestamp,
            "room_id": room_id,
            "occupancy": occ,
            "t_outdoor": float(t_outdoor),
            "t_indoor": t_next,
            "t_set": t_set,
            "d_light": d_light,
            "m_plug": m_plug,
            "e_total": float(e_total),
            "p_kw": p_kw,
            "v_comfort": v_comfort,
        }


def metrics_from_log(frame: pd.DataFrame, config: Optional[Config] = None) -> Dict[str, float]:
    """Aggregate a room log into the reported energy, comfort, and cost metrics."""
    config = config or DEFAULT_CONFIG
    dt_h = config.sampling_interval_min / 60.0
    total_kwh = float(frame["e_total"].sum())
    days = max(len(frame) * dt_h / 24.0, 1e-9)
    peak_kw = float(frame["p_kw"].max()) if len(frame) else 0.0
    violation = float(frame["v_comfort"].sum())
    occ = frame["occupancy"].to_numpy(dtype=float) >= 0.5
    temp = frame["t_indoor"].to_numpy(dtype=float)
    lo, hi = config.control.comfort_band
    if np.any(occ):
        inside = occ & (temp >= lo) & (temp <= hi)
        satisfaction = 100.0 * float(inside.sum()) / float(occ.sum())
    else:
        satisfaction = 100.0
    w1 = float(config.control.w1)
    w2 = float(config.control.w2)
    return {
        "total_kwh": total_kwh,
        "daily_kwh": total_kwh / days,
        "peak_kw": peak_kw,
        "comfort_satisfaction_pct": float(satisfaction),
        "comfort_violation": violation,
        "cost_j": w1 * total_kwh + w2 * violation,
    }


class BaseController:
    key: str = "base"
    label: str = "Base"

    def reset(self) -> None:
        return None

    def act(self, obs: ControlObs) -> ControlAction:
        raise NotImplementedError

    def occupancy_forecast(self, obs: ControlObs) -> Optional[float]:
        """15-minute-ahead occupancy when this controller forecasts; otherwise none."""
        return None


class FixedScheduleController(BaseController):
    """Clock schedule: comfort service from 08:00 inclusive to 22:00 exclusive.

    Outside that window lights and plugs are off and the setpoint is relaxed
    to the energy-saving edge of the HVAC range (lower edge when it is colder
    outdoors than the target, upper edge otherwise).
    """

    key = "fixed_schedule"
    label = "Fixed schedule"

    def __init__(self, config: Optional[Config] = None) -> None:
        config = config or DEFAULT_CONFIG
        self.t_target = float(config.control.t_target)
        self.t_lo, self.t_hi = (float(v) for v in config.control.hvac_bounds)

    def act(self, obs: ControlObs) -> ControlAction:
        hour = obs.timestamp.hour + obs.timestamp.minute / 60.0 + obs.timestamp.second / 3600.0
        if 8.0 <= hour < 22.0:
            return ControlAction(t_set=self.t_target, d_light=80.0, m_plug=1.0)
        t_set = self.t_hi if obs.t_outdoor >= self.t_target else self.t_lo
        return ControlAction(t_set=t_set, d_light=0.0, m_plug=0.0)


class PIDController(BaseController):
    """Discrete PID regulating ``T_indoor`` to 24 °C. Occupancy is ignored.

    Lighting and plugs stay at a fixed service level because the controller
    has no vacancy signal. The setpoint command is clipped to the HVAC bounds.
    """

    key = "pid"
    label = "PID"

    def __init__(self, config: Optional[Config] = None) -> None:
        config = config or DEFAULT_CONFIG
        self.t_target = float(config.control.t_target)
        self.t_lo, self.t_hi = (float(v) for v in config.control.hvac_bounds)
        self.kp = 0.90
        self.ki = 0.08
        self.kd = 0.15
        self._integral = 0.0
        self._prev_error: Optional[float] = None

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None

    def act(self, obs: ControlObs) -> ControlAction:
        error = self.t_target - obs.t_indoor
        self._integral = float(np.clip(self._integral + error, -8.0, 8.0))
        deriv = 0.0 if self._prev_error is None else error - self._prev_error
        self._prev_error = error
        t_set = self.t_target + self.kp * error + self.ki * self._integral + self.kd * deriv
        t_set = float(np.clip(t_set, self.t_lo, self.t_hi))
        return ControlAction(t_set=t_set, d_light=80.0, m_plug=1.0)


class ReactiveFLCController(BaseController):
    """Ablation: the same Mamdani FIS driven by the measured occupancy ``O(t)``."""

    key = "reactive_flc"
    label = "Reactive FLC"

    def __init__(self, fis: MamdaniEnergyFIS, config: Optional[Config] = None) -> None:
        config = config or DEFAULT_CONFIG
        self.fis = fis
        self.t_target = float(config.control.t_target)

    def act(self, obs: ControlObs) -> ControlAction:
        e_t = obs.t_indoor - self.t_target
        return self.fis.infer(obs.occupancy, e_t)


class LSTMMamdaniController(BaseController):
    """Algorithm 1: ``occ_pred = f_LSTM(window)``, ``e_t = T_indoor - T_target``, ``u = g_FIS``.

    The window matches ``prepare_sequences``: the previous ``lookback`` samples
    of occupancy and indoor temperature, excluding the current index. With
    ``horizon = 1`` the network target is occupancy at the next step, so the
    FIS acts on a 15-minute-ahead vacancy forecast.
    """

    key = "lstm_mamdani"
    label = "LSTM-Mamdani"

    def __init__(
        self,
        model: nn.Module,
        scaler: MinMaxScaler,
        fis: MamdaniEnergyFIS,
        config: Optional[Config] = None,
    ) -> None:
        config = config or DEFAULT_CONFIG
        self.model = model
        self.scaler = scaler
        self.fis = fis
        self.t_target = float(config.control.t_target)
        self.lookback = int(config.lookback)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def _predict(self, window: np.ndarray) -> float:
        temps = np.asarray(window[:, 1], dtype=np.float64).reshape(-1, 1)
        scaled = np.asarray(self.scaler.transform(temps), dtype=np.float64).reshape(-1)
        feats = np.column_stack([np.asarray(window[:, 0], dtype=np.float64), scaled]).astype(np.float32)
        x = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = float(self.model(x).detach().cpu().item())
        return float(np.clip(pred, 0.0, 1.0))

    def act(self, obs: ControlObs) -> ControlAction:
        e_t = obs.t_indoor - self.t_target
        window = np.asarray(obs.window, dtype=np.float64)
        if window.ndim != 2 or window.shape[0] != self.lookback or window.shape[1] != 2:
            return self.fis.infer(float(np.clip(obs.occupancy, 0.0, 1.0)), e_t)
        occ_pred = self._predict(window)
        return self.fis.infer(occ_pred, e_t)

    def occupancy_forecast(self, obs: ControlObs) -> Optional[float]:
        window = np.asarray(obs.window, dtype=np.float64)
        if window.ndim != 2 or window.shape[0] != self.lookback or window.shape[1] != 2:
            return float(np.clip(obs.occupancy, 0.0, 1.0))
        return self._predict(window)


def _seed_history(
    warmup: pd.DataFrame, lookback: int, t_init: float, occ_init: float
) -> Tuple[Deque[float], Deque[float]]:
    if len(warmup):
        occ = warmup["occupancy"].to_numpy(dtype=float).tolist()
        tin = warmup["t_indoor"].to_numpy(dtype=float).tolist()
    else:
        occ = [float(occ_init)]
        tin = [float(t_init)]
    while len(occ) < lookback:
        occ.insert(0, occ[0])
        tin.insert(0, tin[0])
    return deque(occ[-lookback:], maxlen=lookback), deque(tin[-lookback:], maxlen=lookback)


def simulate_room(
    controller: BaseController,
    room_test: pd.DataFrame,
    warmup: pd.DataFrame,
    config: Optional[Config] = None,
) -> RoomSimResult:
    """Closed-loop rollout. Indoor temperature fed back into the LSTM window is simulated."""
    config = config or DEFAULT_CONFIG
    lookback = int(config.lookback)
    room_test = room_test.sort_values("timestamp")
    if room_test.empty:
        raise ValueError("Room test frame is empty.")
    room_id = _room_key(room_test["room_id"].iloc[0])
    t_init = float(room_test["t_indoor"].iloc[0])
    occ_init = float(room_test["occupancy"].iloc[0])
    occ_hist, tin_hist = _seed_history(warmup, lookback, t_init, occ_init)

    env = RoomThermalEnv(config)
    env.reset(t_init)
    controller.reset()
    rows: List[Dict[str, object]] = []
    for record in room_test.itertuples(index=False):
        window = np.column_stack(
            [
                np.asarray(occ_hist, dtype=np.float64),
                np.asarray(tin_hist, dtype=np.float64),
            ]
        )
        obs = ControlObs(
            timestamp=pd.Timestamp(record.timestamp),
            t_indoor=env.t_indoor,
            t_outdoor=float(record.t_outdoor),
            occupancy=float(record.occupancy),
            window=window,
        )
        action = controller.act(obs)
        rows.append(
            env.step(
                action,
                occupancy=float(record.occupancy),
                t_outdoor=float(record.t_outdoor),
                timestamp=pd.Timestamp(record.timestamp),
                room_id=room_id,
            )
        )
        occ_hist.append(float(record.occupancy))
        tin_hist.append(env.t_indoor)

    frame = pd.DataFrame(rows)
    return RoomSimResult(
        room_id=room_id,
        method=controller.key,
        frame=frame,
        metrics=metrics_from_log(frame, config),
    )


def _room_slices(
    df: pd.DataFrame, test_df: pd.DataFrame, lookback: int
) -> List[Tuple[RoomId, pd.DataFrame, pd.DataFrame]]:
    slices: List[Tuple[RoomId, pd.DataFrame, pd.DataFrame]] = []
    ordered = test_df.sort_values(["room_id", "timestamp"])
    for room_id, room in ordered.groupby("room_id", sort=True):
        room = room.sort_values("timestamp")
        t0 = pd.Timestamp(room["timestamp"].iloc[0])
        hist = df[(df["room_id"] == room_id) & (df["timestamp"] < t0)].sort_values("timestamp")
        slices.append((_room_key(room_id), room, hist.tail(lookback)))
    return slices


def build_controllers(
    model: nn.Module,
    scaler: MinMaxScaler,
    config: Optional[Config] = None,
) -> Tuple[List[BaseController], MamdaniEnergyFIS]:
    config = config or DEFAULT_CONFIG
    fis = MamdaniEnergyFIS(config)
    controllers: List[BaseController] = [
        FixedScheduleController(config),
        PIDController(config),
        ReactiveFLCController(fis, config),
        LSTMMamdaniController(model, scaler, fis, config),
    ]
    return controllers, fis


def run_controllers(
    df: pd.DataFrame,
    test_df: pd.DataFrame,
    model: nn.Module,
    scaler: MinMaxScaler,
    config: Optional[Config] = None,
) -> Tuple[Dict[str, List[RoomSimResult]], MamdaniEnergyFIS]:
    """Simulate the four controllers on every room of the chronological test split."""
    config = config or DEFAULT_CONFIG
    if test_df.empty:
        raise ValueError("Test split is empty.")
    controllers, fis = build_controllers(model, scaler, config)
    print(f"Compiling Mamdani centroid grid ({len(fis.occ_grid)} x {len(fis.err_grid)})...")
    fis.compile()
    print("FIS grid ready.")
    rooms = _room_slices(df, test_df, config.lookback)
    results: Dict[str, List[RoomSimResult]] = {}
    for controller in controllers:
        print(f"Simulating {controller.label}...")
        room_results: List[RoomSimResult] = []
        for _room_id, room_test, warmup in rooms:
            room_results.append(simulate_room(controller, room_test, warmup, config))
        results[controller.key] = room_results
    return results, fis
