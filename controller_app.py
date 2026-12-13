"""Live view of one Algorithm 1 control step at a time.

Each tick is one 15-minute sample from the chronological test split. Playback
advances one sample per second. Indoor temperature is the simulated room;
occupancy and outdoor temperature come from the dataset.
"""

from __future__ import annotations

import os
import tkinter as tk
from collections import deque
from tkinter import ttk
from typing import Deque, Dict, List, Optional

import numpy as np
import pandas as pd

from config import DEFAULT_CONFIG, Config
from control_sim import (
    BaseController,
    ControlObs,
    RoomThermalEnv,
    _room_slices,
    _seed_history,
    build_controllers,
)
from onnx_forecast import OnnxOccupancyPredictor
from paths import onnx_model_path
from replay_data import replay_bundle

PLAYBACK_MS = 1000
TRACE_STEPS = 96
LOG_KEEP = 5


class RoomSession:
    """One closed-loop room replay, stepped one 15-minute sample at a time."""

    def __init__(
        self,
        controller: BaseController,
        room_test: pd.DataFrame,
        warmup: pd.DataFrame,
        config: Optional[Config] = None,
    ) -> None:
        self.controller = controller
        self.room_test = room_test.sort_values("timestamp").reset_index(drop=True)
        self.warmup = warmup
        self.config = config or DEFAULT_CONFIG
        self.lookback = int(self.config.lookback)
        self.lo, self.hi = (float(v) for v in self.config.control.comfort_band)
        self.env = RoomThermalEnv(self.config)
        self.index = 0
        self.kwh = 0.0
        self.violation = 0.0
        self.occ_hist: Deque[float] = deque()
        self.tin_hist: Deque[float] = deque()
        self.trace: Deque[float] = deque(maxlen=TRACE_STEPS)
        self.set_trace: Deque[float] = deque(maxlen=TRACE_STEPS)
        self._restart()

    def _restart(self) -> None:
        if self.room_test.empty:
            raise ValueError("Room test frame is empty.")
        t_init = float(self.room_test["t_indoor"].iloc[0])
        occ_init = float(self.room_test["occupancy"].iloc[0])
        self.occ_hist, self.tin_hist = _seed_history(self.warmup, self.lookback, t_init, occ_init)
        self.env.reset(t_init)
        self.controller.reset()
        self.index = 0
        self.kwh = 0.0
        self.violation = 0.0
        self.trace.clear()
        self.set_trace.clear()

    @property
    def done(self) -> bool:
        return self.index >= len(self.room_test)

    @property
    def total(self) -> int:
        return len(self.room_test)

    def step(self) -> Optional[Dict[str, object]]:
        if self.done:
            return None
        record = self.room_test.iloc[self.index]
        window = np.column_stack(
            [
                np.asarray(self.occ_hist, dtype=np.float64),
                np.asarray(self.tin_hist, dtype=np.float64),
            ]
        )
        obs = ControlObs(
            timestamp=pd.Timestamp(record["timestamp"]),
            t_indoor=self.env.t_indoor,
            t_outdoor=float(record["t_outdoor"]),
            occupancy=float(record["occupancy"]),
            window=window,
        )
        forecast = self.controller.occupancy_forecast(obs)
        action = self.controller.act(obs)
        logged = self.env.step(
            action,
            occupancy=float(record["occupancy"]),
            t_outdoor=float(record["t_outdoor"]),
            timestamp=pd.Timestamp(record["timestamp"]),
            room_id=record["room_id"],
        )
        self.occ_hist.append(float(record["occupancy"]))
        self.tin_hist.append(self.env.t_indoor)
        self.kwh += float(logged["e_total"])
        self.violation += float(logged["v_comfort"])
        cost_j = self.env.w1 * self.kwh + self.env.w2 * self.violation
        self.trace.append(float(logged["t_indoor"]))
        self.set_trace.append(float(logged["t_set"]))
        self.index += 1
        occupied = float(record["occupancy"]) >= 0.5
        indoor = float(logged["t_indoor"])
        comfortable = (not occupied) or (self.lo <= indoor <= self.hi)
        return {
            "timestamp": pd.Timestamp(record["timestamp"]),
            "occupancy": float(record["occupancy"]),
            "forecast": forecast,
            "t_before": float(logged["t_before"]),
            "t_indoor": indoor,
            "t_outdoor": float(record["t_outdoor"]),
            "t_set": float(logged["t_set"]),
            "d_light": float(logged["d_light"]),
            "m_plug": float(logged["m_plug"]),
            "p_hvac": float(logged["p_hvac"]),
            "p_light": float(logged["p_light"]),
            "p_plug": float(logged["p_plug"]),
            "p_kw": float(logged["p_kw"]),
            "kwh": self.kwh,
            "violation": self.violation,
            "cost_j": cost_j,
            "w1": self.env.w1,
            "w2": self.env.w2,
            "t_target": self.env.t_target,
            "comfortable": comfortable,
            "step": self.index,
            "total": self.total,
        }


def load_rooms(epochs: int = 50):
    """Load the dataset, ONNX occupancy net, and one warmup/test slice per room."""
    del epochs  # The window only runs a saved network. Training stays in main.py.
    config = DEFAULT_CONFIG
    bundle = replay_bundle(config)
    network = onnx_model_path()
    if not network.is_file():
        raise FileNotFoundError(f"ONNX occupancy network was not found at {network}.")
    model = OnnxOccupancyPredictor(network)
    controllers, fis = build_controllers(model, bundle["scaler"], config)
    fis.compile()
    slices = _room_slices(bundle["frame"], bundle["test"], config.lookback)
    ready = os.environ.get("CONTROLLER_READY_FILE")
    if ready:
        open(ready, "w", encoding="utf-8").write("ok")
    return config, slices, controllers


class ControllerApp:
    def __init__(self, config: Config, slices, controllers: List[BaseController]) -> None:
        self.config = config
        self.slices = {str(room_id): (room_test, warmup) for room_id, room_test, warmup in slices}
        self.controllers = {controller.key: controller for controller in controllers}
        self.session: Optional[RoomSession] = None
        self.playing = False
        self._after_id: Optional[str] = None

        self.paper = "#f3efe6"
        self.card = "#fffdf9"
        self.ink = "#241f1b"
        self.muted = "#6e665c"
        self.line = "#e0d8cc"
        self.ok = "#1f6b45"
        self.bad = "#9a4032"
        self.rail_now = "#8a8175"
        self.rail_temp = "#a34b3c"
        self.rail_power = "#3d5c78"
        self.temp_bg = "#fbf6f1"
        self.power_bg = "#f4f7f8"
        self.bar_track = "#e4ddd2"
        self.cost_bg = "#2c2824"
        self.cost_ink = "#f6f3ec"
        self.cost_muted = "#c9c0b4"
        self.hvac_max_kw = RoomThermalEnv.Q_HVAC_MAX_KW / RoomThermalEnv.COP
        self.light_max_kw = RoomThermalEnv.P_LIGHT_MAX_KW
        self.plug_max_kw = RoomThermalEnv.P_PLUG_MAX_KW

        self.root = tk.Tk()
        self.root.title("Room controller")
        self.root.geometry("1120x1020")
        self.root.minsize(1020, 900)
        self.root.configure(bg=self.paper)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=self.paper)
        style.configure("TLabel", background=self.paper, foreground=self.ink, font=("Segoe UI", 11))
        style.configure("Title.TLabel", background=self.paper, foreground=self.ink, font=("Segoe UI", 18))
        style.configure("Muted.TLabel", background=self.paper, foreground=self.muted, font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 6))
        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 10),
            padding=(14, 6),
            background="#2c2824",
            foreground="#f6f3ec",
            borderwidth=0,
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#3d3833"), ("pressed", "#1a1714")],
            foreground=[("disabled", "#a39c92")],
        )
        style.configure("TCombobox", font=("Segoe UI", 10), padding=4)

        outer = ttk.Frame(self.root, padding=(20, 14, 20, 12))
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Room controller", style="Title.TLabel").pack(anchor="w")
        self.blurb = ttk.Label(
            outer,
            text="One second is one 15-minute step. Indoor temperature is the simulated room.",
            style="Muted.TLabel",
        )
        self.blurb.pack(anchor="w", pady=(1, 8))

        controls = ttk.Frame(outer)
        controls.pack(fill="x")
        ttk.Label(controls, text="Room").pack(side="left")
        self.room_var = tk.StringVar(value=next(iter(self.slices)))
        room_box = ttk.Combobox(
            controls, textvariable=self.room_var, values=list(self.slices), state="readonly", width=16
        )
        room_box.pack(side="left", padx=(8, 18))
        room_box.bind("<<ComboboxSelected>>", lambda _event: self.restart())

        ttk.Label(controls, text="Controller").pack(side="left")
        labels = [controller.label for controller in controllers]
        self.label_to_key = {controller.label: controller.key for controller in controllers}
        self.controller_var = tk.StringVar(value="LSTM-Mamdani")
        method_box = ttk.Combobox(
            controls, textvariable=self.controller_var, values=labels, state="readonly", width=18
        )
        method_box.pack(side="left", padx=(8, 18))
        method_box.bind("<<ComboboxSelected>>", lambda _event: self.restart())

        ttk.Button(controls, text="Play", style="Primary.TButton", command=self.play).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Pause", command=self.pause).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Step", command=self.step_once).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Restart", command=self.restart).pack(side="left")

        self.status = tk.StringVar(value="Ready")
        ttk.Label(controls, textvariable=self.status, style="Muted.TLabel").pack(side="right")

        self.readouts: Dict[str, tk.StringVar] = {}
        self.details: Dict[str, tk.StringVar] = {}
        self.value_labels: Dict[str, tk.Label] = {}
        self.bars: Dict[str, tk.Canvas] = {}
        self.bar_fill_color = {
            "hvac": self.rail_temp,
            "lights": "#c4a15a",
            "plugs": self.rail_power,
        }

        columns = tk.Frame(outer, bg=self.paper)
        columns.pack(fill="both", expand=True, pady=(12, 0))
        columns.columnconfigure(0, weight=3)
        columns.columnconfigure(1, weight=2)
        columns.rowconfigure(0, weight=1)
        left = tk.Frame(columns, bg=self.paper)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = tk.Frame(columns, bg=self.paper)
        right.grid(row=0, column=1, sticky="nsew")

        now_shell, now_body = self._panel(left, "Status", self.rail_now, self.card)
        now_shell.pack(fill="x")
        now_grid = tk.Frame(now_body, bg=self.card)
        now_grid.pack(fill="x")
        for column in range(4):
            now_grid.columnconfigure(column, weight=1)
        for index, (caption, key) in enumerate(
            (("When", "time"), ("Occupancy", "occupancy"), ("Forecast", "forecast"), ("Outdoor", "outdoor"))
        ):
            self._fact(now_grid, 0, index, caption, key, self.card)

        power_shell, power_body = self._panel(left, "Devices", self.rail_power, self.power_bg)
        power_shell.pack(fill="both", expand=True, pady=(10, 0))
        self._meter(power_body, "HVAC", "hvac", "air conditioning")
        self._meter(power_body, "Lights", "lights", "of 0.15 kW")
        self._meter(power_body, "Plugs", "plugs", "of 0.30 kW")
        total_row = tk.Frame(power_body, bg=self.power_bg)
        total_row.pack(fill="x", pady=(8, 0))
        tk.Label(total_row, text="Total", bg=self.power_bg, fg=self.ink, font=("Segoe UI", 11)).pack(side="left")
        self.readouts["total"] = tk.StringVar(value="—")
        tk.Label(
            total_row,
            textvariable=self.readouts["total"],
            bg=self.power_bg,
            fg=self.ink,
            font=("Segoe UI", 12, "bold"),
        ).pack(side="right")

        temp_shell, temp_body = self._panel(right, "Room temperature", self.rail_temp, self.temp_bg)
        temp_shell.pack(fill="both", expand=True)
        self.readouts["indoor"] = tk.StringVar(value="—")
        indoor = tk.Label(
            temp_body,
            textvariable=self.readouts["indoor"],
            bg=self.temp_bg,
            fg=self.ink,
            font=("Segoe UI", 28),
        )
        indoor.pack(anchor="w")
        self.value_labels["indoor"] = indoor
        self.details["indoor"] = tk.StringVar(value="comfort band 23.0–25.5 °C")
        tk.Label(
            temp_body,
            textvariable=self.details["indoor"],
            bg=self.temp_bg,
            fg=self.muted,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 10))
        self._temp_row(temp_body, "Setpoint", "setpoint")
        self._temp_row(temp_body, "This step", "change")
        self.details["change"] = tk.StringVar(value="")
        self.value_labels["change"] = tk.Label(
            temp_body,
            textvariable=self.details["change"],
            bg=self.temp_bg,
            fg=self.ink,
            font=("Segoe UI", 11),
        )
        self.value_labels["change"].pack(anchor="w", pady=(2, 10))

        log_shell, log_body = self._panel(outer, "Log", self.rail_now, self.card)
        log_shell.pack(fill="x", pady=(12, 0))
        self.log_summary = tk.StringVar(value="No steps yet")
        tk.Label(
            log_shell.winfo_children()[0],
            textvariable=self.log_summary,
            bg=self.card,
            fg=self.muted,
            font=("Segoe UI", 10),
        ).pack(side="right")
        self.log = tk.Text(
            log_body,
            height=LOG_KEEP,
            wrap="word",
            font=("Segoe UI", 12),
            bg=self.card,
            fg=self.ink,
            relief="flat",
            highlightthickness=0,
            padx=0,
            pady=0,
            cursor="arrow",
            spacing3=6,
        )
        self.log.tag_configure("time", foreground=self.muted)
        self.log.tag_configure("heated", foreground=self.bad)
        self.log.tag_configure("cooled", foreground=self.ok)
        self.log.tag_configure("held", foreground=self.muted)
        self.log.pack(fill="x")
        self.log.configure(state="disabled")
        self.events: Deque[Dict[str, str]] = deque(maxlen=LOG_KEEP)
        self.event_counts = {"heated": 0, "cooled": 0, "held": 0}

        cost = tk.Frame(outer, bg=self.cost_bg)
        cost.pack(fill="x", pady=(12, 0))
        cost_top = tk.Frame(cost, bg=self.cost_bg)
        cost_top.pack(fill="x", padx=14, pady=(12, 0))
        tk.Label(cost_top, text="Cost J", bg=self.cost_bg, fg=self.cost_muted, font=("Segoe UI", 11)).pack(side="left")
        self.readouts["cost"] = tk.StringVar(value="—")
        tk.Label(
            cost_top,
            textvariable=self.readouts["cost"],
            bg=self.cost_bg,
            fg=self.cost_ink,
            font=("Segoe UI", 18),
        ).pack(side="right")
        self.formula = tk.StringVar(value="J = w1 × E_total + w2 × V_comfort")
        self.formula_label = tk.Label(
            cost,
            textvariable=self.formula,
            bg=self.cost_bg,
            fg=self.cost_ink,
            font=("Segoe UI", 12),
            justify="left",
            anchor="w",
            wraplength=1040,
        )
        self.formula_label.pack(fill="x", padx=14, pady=(4, 2))
        terms = tk.Frame(cost, bg=self.cost_bg)
        terms.pack(fill="x", padx=14, pady=(0, 12))
        self.readouts["energy"] = tk.StringVar(value="—")
        self.readouts["comfort"] = tk.StringVar(value="—")
        tk.Label(terms, text="Energy", bg=self.cost_bg, fg=self.cost_muted, font=("Segoe UI", 10)).pack(side="left")
        tk.Label(
            terms, textvariable=self.readouts["energy"], bg=self.cost_bg, fg=self.cost_ink, font=("Segoe UI", 11)
        ).pack(side="left", padx=(6, 18))
        tk.Label(terms, text="Comfort violation", bg=self.cost_bg, fg=self.cost_muted, font=("Segoe UI", 10)).pack(side="left")
        tk.Label(
            terms, textvariable=self.readouts["comfort"], bg=self.cost_bg, fg=self.cost_ink, font=("Segoe UI", 11)
        ).pack(side="left", padx=(6, 0))

        chart_head = tk.Frame(outer, bg=self.paper)
        chart_head.pack(fill="x", pady=(12, 4))
        mark = tk.Frame(chart_head, bg=self.rail_temp, width=3, height=14)
        mark.pack(side="left", padx=(0, 8))
        mark.pack_propagate(False)
        tk.Label(chart_head, text="Last 24 hours", bg=self.paper, fg=self.ink, font=("Segoe UI", 12)).pack(side="left")
        self.canvas = tk.Canvas(outer, height=120, bg=self.card, highlightthickness=1, highlightbackground=self.line)
        self.canvas.pack(fill="x")
        self.canvas.bind("<Configure>", lambda _event: self._draw())

        self.restart()

    def _panel(self, parent: tk.Frame, title: str, rail: str, fill: str) -> tuple:
        shell = tk.Frame(parent, bg=fill, highlightbackground=self.line, highlightthickness=1)
        head = tk.Frame(shell, bg=fill)
        head.pack(fill="x", padx=14, pady=(12, 8))
        mark = tk.Frame(head, bg=rail, width=3, height=16)
        mark.pack(side="left", padx=(0, 8))
        mark.pack_propagate(False)
        tk.Label(head, text=title, bg=fill, fg=self.ink, font=("Segoe UI", 13)).pack(side="left")
        body = tk.Frame(shell, bg=fill)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        return shell, body

    def _fact(self, grid: tk.Frame, row: int, column: int, caption: str, key: str, fill: str) -> None:
        holder = tk.Frame(grid, bg=fill)
        holder.grid(row=row, column=column, sticky="nsew", padx=(0, 8) if column < 3 else 0)
        tk.Label(holder, text=caption, bg=fill, fg=self.muted, font=("Segoe UI", 9)).pack(anchor="w")
        var = tk.StringVar(value="—")
        self.readouts[key] = var
        value = tk.Label(holder, textvariable=var, bg=fill, fg=self.ink, font=("Segoe UI", 15, "bold"))
        value.pack(anchor="w", pady=(2, 0))
        self.value_labels[key] = value
        detail = tk.StringVar(value="")
        self.details[key] = detail
        tk.Label(holder, textvariable=detail, bg=fill, fg=self.muted, font=("Segoe UI", 9)).pack(anchor="w")

    def _temp_row(self, parent: tk.Frame, caption: str, key: str) -> None:
        row = tk.Frame(parent, bg=self.temp_bg)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=caption, bg=self.temp_bg, fg=self.muted, font=("Segoe UI", 10), width=12, anchor="w").pack(
            side="left"
        )
        var = tk.StringVar(value="—")
        self.readouts[key] = var
        label = tk.Label(row, textvariable=var, bg=self.temp_bg, fg=self.ink, font=("Segoe UI", 12, "bold"))
        label.pack(side="left")
        self.value_labels[key] = label

    def _meter(self, parent: tk.Frame, caption: str, key: str, role: str) -> None:
        row = tk.Frame(parent, bg=self.power_bg)
        row.pack(fill="x", pady=5)
        tk.Label(
            row, text=caption, bg=self.power_bg, fg=self.ink, font=("Segoe UI", 11), width=8, anchor="w"
        ).pack(side="left")
        bar = tk.Canvas(row, height=14, bg=self.power_bg, highlightthickness=0)
        bar.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.bars[key] = bar
        bar.bind("<Configure>", lambda _event, name=key: self._paint_bar(name))
        var = tk.StringVar(value="—")
        self.readouts[key] = var
        tk.Label(row, textvariable=var, bg=self.power_bg, fg=self.ink, font=("Segoe UI", 12, "bold"), width=10, anchor="e").pack(
            side="right"
        )
        detail = tk.StringVar(value=role)
        self.details[key] = detail
        tk.Label(row, textvariable=detail, bg=self.power_bg, fg=self.muted, font=("Segoe UI", 9), width=16, anchor="e").pack(
            side="right"
        )

    def _paint_bar(self, key: str, fraction: Optional[float] = None) -> None:
        bar = self.bars[key]
        if fraction is None:
            fraction = float(getattr(bar, "fraction", 0.0))
        else:
            bar.fraction = float(fraction)
        fraction = min(max(float(fraction), 0.0), 1.0)
        bar.delete("all")
        width = max(bar.winfo_width(), 8)
        bar.create_rectangle(0, 4, width, 10, fill=self.bar_track, outline="")
        if fraction > 0:
            bar.create_rectangle(0, 4, max(width * fraction, 2), 10, fill=self.bar_fill_color[key], outline="")

    def current_controller(self) -> BaseController:
        return self.controllers[self.label_to_key[self.controller_var.get()]]

    def restart(self) -> None:
        self.pause()
        room_test, warmup = self.slices[self.room_var.get()]
        self.session = RoomSession(self.current_controller(), room_test, warmup, self.config)
        self.status.set(f"Step 0 of {self.session.total}")
        self.formula.set("J = w1 × E_total + w2 × V_comfort")
        for var in self.readouts.values():
            var.set("—")
        self.details["time"].set("")
        self.details["occupancy"].set("")
        self.details["forecast"].set("")
        self.details["outdoor"].set("")
        self.details["indoor"].set("comfort band 23.0–25.5 °C")
        self.details["change"].set("")
        self.details["hvac"].set("air conditioning")
        self.details["lights"].set("of 0.15 kW")
        self.details["plugs"].set("of 0.30 kW")
        for label in self.value_labels.values():
            label.configure(fg=self.ink)
        self.events.clear()
        self.event_counts = {"heated": 0, "cooled": 0, "held": 0}
        self._render_log()
        for key in self.bars:
            self._paint_bar(key, 0.0)
        self._draw()

    def play(self) -> None:
        if self.session is None or self.session.done:
            return
        self.playing = True
        self._tick()

    def pause(self) -> None:
        self.playing = False
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def step_once(self) -> bool:
        if self.session is None:
            return False
        snap = self.session.step()
        if snap is None:
            self.pause()
            self.status.set("End of the test split for this room.")
            return False
        self._show(snap)
        return True

    def _tick(self) -> None:
        if not self.playing:
            return
        advanced = self.step_once()
        if advanced and self.playing:
            self._after_id = self.root.after(PLAYBACK_MS, self._tick)

    def _show(self, snap: Dict[str, object]) -> None:
        forecast = snap["forecast"]
        before = float(snap["t_before"])
        after = float(snap["t_indoor"])
        delta = after - before
        if delta < -0.005:
            move = f"cooled {abs(delta):.2f} °C"
        elif delta > 0.005:
            move = f"heated {delta:.2f} °C"
        else:
            move = "temperature held"
        error = before - float(snap["t_target"])
        occupied = float(snap["occupancy"]) >= 0.5
        comfortable = bool(snap["comfortable"])
        stamp = pd.Timestamp(snap["timestamp"])

        self.readouts["time"].set(stamp.strftime("%H:%M"))
        self.details["time"].set(stamp.strftime("%d %b %Y"))
        self.readouts["occupancy"].set("Occupied" if occupied else "Empty")
        self.details["occupancy"].set("in the room")
        if forecast is None:
            self.readouts["forecast"].set("—")
            self.details["forecast"].set("no forecast")
        else:
            self.readouts["forecast"].set(f"{float(forecast):.2f}")
            self.details["forecast"].set("15 min ahead")
        self.readouts["outdoor"].set(f"{float(snap['t_outdoor']):.1f} °C")
        self.details["outdoor"].set("logged air")

        self.readouts["indoor"].set(f"{after:.1f} °C")
        self.details["indoor"].set("inside 23.0–25.5 °C" if comfortable else "outside 23.0–25.5 °C")
        self.value_labels["indoor"].configure(fg=self.ok if comfortable else self.bad)
        self.readouts["setpoint"].set(f"{float(snap['t_set']):.2f} °C")
        self.readouts["change"].set(f"{before:.2f} → {after:.2f}")
        self.details["change"].set(move)
        self.value_labels["change"].configure(fg=self.bad if delta > 0.005 else self.ok if delta < -0.005 else self.ink)

        self.readouts["hvac"].set(f"{float(snap['p_hvac']):.3f} kW")
        self.details["hvac"].set("air conditioning")
        self._paint_bar("hvac", float(snap["p_hvac"]) / self.hvac_max_kw)
        self.readouts["lights"].set(f"{float(snap['p_light']):.3f} kW")
        self.details["lights"].set(f"{float(snap['d_light']):.0f}% of 0.15 kW")
        self._paint_bar("lights", float(snap["d_light"]) / 100.0)
        self.readouts["plugs"].set(f"{float(snap['p_plug']):.3f} kW")
        self.details["plugs"].set(f"{float(snap['m_plug']):.2f} of 0.30 kW")
        self._paint_bar("plugs", float(snap["m_plug"]))
        self.readouts["total"].set(f"{float(snap['p_kw']):.3f} kW")

        self.readouts["energy"].set(f"{float(snap['kwh']):.2f} kWh")
        self.readouts["comfort"].set(f"{float(snap['violation']):.2f} °C·h")
        self.readouts["cost"].set(f"{float(snap['cost_j']):.2f}")

        self.status.set(f"Step {snap['step']} of {snap['total']}")
        self.formula.set(
            f"J = {float(snap['w1']):.1f} × {float(snap['kwh']):.2f} kWh + "
            f"{float(snap['w2']):.1f} × {float(snap['violation']):.2f} °C·h = {float(snap['cost_j']):.2f}"
        )
        self.formula_label.configure(wraplength=max(self.root.winfo_width() - 80, 640))
        if delta < -0.005:
            kind = "cooled"
            verb = f"Cooled {abs(delta):.2f} °C"
        elif delta > 0.005:
            kind = "heated"
            verb = f"Heated {delta:.2f} °C"
        else:
            kind = "held"
            verb = "Temperature held"
        self.event_counts[kind] += 1
        self.events.appendleft(
            {
                "time": stamp.strftime("%H:%M"),
                "who": "Occupied" if occupied else "Empty",
                "kind": kind,
                "verb": verb,
                "rest": (
                    f",  {before:.2f} → {after:.2f} °C.  "
                    f"Error {error:+.2f} °C, setpoint {float(snap['t_set']):.2f} °C.  "
                    f"HVAC {float(snap['p_hvac']):.2f} kW, "
                    f"lights {float(snap['p_light']):.2f}, "
                    f"plugs {float(snap['p_plug']):.2f}."
                ),
            }
        )
        self._render_log()
        self._draw()

    def _render_log(self) -> None:
        heated = self.event_counts["heated"]
        cooled = self.event_counts["cooled"]
        held = self.event_counts["held"]
        total = heated + cooled + held
        if total == 0:
            self.log_summary.set("No steps yet")
        else:
            self.log_summary.set(f"{total} steps · {heated} heated · {cooled} cooled · {held} held")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        if not self.events:
            self.log.insert("end", "Each step will be written here.", "held")
        for index, event in enumerate(self.events):
            if index:
                self.log.insert("end", "\n")
            self.log.insert("end", event["time"] + "    ", "time")
            self.log.insert("end", event["who"] + ".  ")
            self.log.insert("end", event["verb"], event["kind"])
            self.log.insert("end", event["rest"])
        self.log.configure(state="disabled")

    def _draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 800)
        height = max(canvas.winfo_height(), 120)
        left, right, top, bottom = 46, 16, 12, 22
        plot_w = width - left - right
        plot_h = height - top - bottom
        t_min, t_max = 18.0, 30.0
        indoor_color = "#b55248"
        setpoint_color = "#3d6d99"

        def y_of(temp: float) -> float:
            clipped = min(max(temp, t_min), t_max)
            return top + (t_max - clipped) / (t_max - t_min) * plot_h

        canvas.create_rectangle(left, y_of(25.5), left + plot_w, y_of(23.0), fill="#e7f2e4", outline="")
        canvas.create_text(
            left + plot_w - 8,
            y_of(25.5) - 7,
            text="comfort 23–25.5 °C",
            anchor="se",
            fill="#5e7a58",
            font=("Segoe UI", 8),
        )
        for temp in (18, 22, 24, 26, 28, 30):
            y = y_of(temp)
            canvas.create_line(left, y, left + plot_w, y, fill="#efeae2")
            canvas.create_text(left - 8, y, text=str(temp), anchor="e", fill=self.muted, font=("Segoe UI", 8))
        canvas.create_line(left, top, left, top + plot_h, fill="#d9d1c5")
        canvas.create_line(left, top + plot_h, left + plot_w, top + plot_h, fill="#d9d1c5")

        if self.session is None or not self.session.trace:
            canvas.create_text(
                left + plot_w / 2,
                top + plot_h / 2,
                text="The trace appears after the first step.",
                fill=self.muted,
                font=("Segoe UI", 10),
            )
            return

        def polyline(values: Deque[float], color: str) -> None:
            points: List[float] = []
            count = len(values)
            for index, temp in enumerate(values):
                x = left + (index + 1) / TRACE_STEPS * plot_w if count < TRACE_STEPS else left + index / max(count - 1, 1) * plot_w
                points.extend((x, y_of(temp)))
            if len(points) >= 4:
                canvas.create_line(*points, fill=color, width=2, smooth=False)

        polyline(self.session.set_trace, setpoint_color)
        polyline(self.session.trace, indoor_color)
        legend_y = top + plot_h + 14
        canvas.create_line(left, legend_y, left + 16, legend_y, fill=indoor_color, width=2)
        canvas.create_text(left + 22, legend_y, text="Indoor", anchor="w", fill=self.ink, font=("Segoe UI", 9))
        canvas.create_line(left + 78, legend_y, left + 94, legend_y, fill=setpoint_color, width=2)
        canvas.create_text(left + 100, legend_y, text="Setpoint", anchor="w", fill=self.ink, font=("Segoe UI", 9))

    def close(self) -> None:
        self.pause()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    config, slices, controllers = load_rooms()
    if not slices:
        raise SystemExit("The test split has no rooms.")
    ControllerApp(config, slices, controllers).run()


if __name__ == "__main__":
    main()
