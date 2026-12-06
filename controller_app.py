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
import torch

from config import DEFAULT_CONFIG, Config
from control_sim import (
    BaseController,
    ControlObs,
    RoomThermalEnv,
    _room_slices,
    _seed_history,
    build_controllers,
)
from data_model import (
    LSTMOccupancyForecaster,
    load_or_generate_data,
    occupancy_model_path,
    prepare_sequences,
)

PLAYBACK_MS = 1000
TRACE_STEPS = 96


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
            "t_indoor": indoor,
            "t_outdoor": float(record["t_outdoor"]),
            "t_set": float(logged["t_set"]),
            "d_light": float(logged["d_light"]),
            "m_plug": float(logged["m_plug"]),
            "p_kw": float(logged["p_kw"]),
            "kwh": self.kwh,
            "violation": self.violation,
            "comfortable": comfortable,
            "step": self.index,
            "total": self.total,
        }


def _load_weights(path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_rooms(epochs: int = 50):
    """Load the dataset, trained LSTM, and one warmup/test slice per room."""
    del epochs  # The window only runs a saved checkpoint. Training stays in main.py.
    config = DEFAULT_CONFIG
    df = load_or_generate_data(config=config)
    bundle = prepare_sequences(df, config, build_windows=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMOccupancyForecaster(config).to(device)
    weights = occupancy_model_path()
    if not weights.is_file():
        raise FileNotFoundError(f"Trained weights were not found at {weights}. Run main.py once first.")
    model.load_state_dict(_load_weights(weights, device))
    model.eval()
    controllers, fis = build_controllers(model, bundle["scaler"], config)
    fis.compile()
    slices = _room_slices(df, bundle["splits"]["test"], config.lookback)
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

        self.root = tk.Tk()
        self.root.title("Room controller")
        self.root.geometry("860x640")
        self.root.configure(bg="#f4f1ea")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f1ea")
        style.configure("TLabel", background="#f4f1ea", foreground="#1c1915", font=("Segoe UI", 11))
        style.configure("Card.TLabel", background="#fffdf8", foreground="#1c1915", font=("Segoe UI", 12))
        style.configure("Title.TLabel", background="#f4f1ea", font=("Segoe UI", 18, "bold"))
        style.configure("Muted.TLabel", background="#f4f1ea", foreground="#5c564c", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10))
        style.configure("TCombobox", font=("Segoe UI", 10))

        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="LSTM–Mamdani room controller", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Test-split replay. One step is 15 minutes of logged occupancy and outdoor temperature. "
            "Indoor temperature is simulated. Playback moves one step per second.",
            style="Muted.TLabel",
            wraplength=820,
        ).pack(anchor="w", pady=(4, 12))

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(0, 12))
        ttk.Label(controls, text="Room").pack(side="left")
        self.room_var = tk.StringVar(value=next(iter(self.slices)))
        room_box = ttk.Combobox(
            controls, textvariable=self.room_var, values=list(self.slices), state="readonly", width=16
        )
        room_box.pack(side="left", padx=(6, 16))
        room_box.bind("<<ComboboxSelected>>", lambda _event: self.restart())

        ttk.Label(controls, text="Controller").pack(side="left")
        labels = [controller.label for controller in controllers]
        self.label_to_key = {controller.label: controller.key for controller in controllers}
        self.controller_var = tk.StringVar(value="LSTM-Mamdani")
        method_box = ttk.Combobox(
            controls, textvariable=self.controller_var, values=labels, state="readonly", width=18
        )
        method_box.pack(side="left", padx=(6, 16))
        method_box.bind("<<ComboboxSelected>>", lambda _event: self.restart())

        ttk.Button(controls, text="Play", command=self.play).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Pause", command=self.pause).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Step", command=self.step_once).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Restart", command=self.restart).pack(side="left")

        self.status = tk.StringVar(value="Ready")
        ttk.Label(outer, textvariable=self.status, style="Muted.TLabel").pack(anchor="w", pady=(0, 8))

        cards = ttk.Frame(outer)
        cards.pack(fill="x")
        self.readouts: Dict[str, tk.StringVar] = {}
        fields = [
            ("When", "time"),
            ("Occupancy now", "occupancy"),
            ("Forecast +15 min", "forecast"),
            ("Indoor temperature", "indoor"),
            ("Setpoint", "setpoint"),
            ("Lights", "lights"),
            ("Plugs", "plugs"),
            ("Power", "power"),
            ("Energy so far", "energy"),
            ("Comfort violation", "comfort"),
        ]
        for index, (caption, key) in enumerate(fields):
            holder = tk.Frame(cards, bg="#fffdf8", highlightbackground="#e4ddd0", highlightthickness=1)
            holder.grid(row=index // 5, column=index % 5, sticky="nsew", padx=4, pady=4)
            cards.columnconfigure(index % 5, weight=1)
            tk.Label(holder, text=caption, bg="#fffdf8", fg="#5c564c", font=("Segoe UI", 9)).pack(
                anchor="w", padx=10, pady=(8, 0)
            )
            var = tk.StringVar(value="—")
            self.readouts[key] = var
            tk.Label(holder, textvariable=var, bg="#fffdf8", fg="#1c1915", font=("Segoe UI", 14, "bold")).pack(
                anchor="w", padx=10, pady=(0, 8)
            )

        ttk.Label(outer, text="Indoor temperature and HVAC setpoint, last 24 hours of the replay", style="Muted.TLabel").pack(
            anchor="w", pady=(12, 4)
        )
        self.canvas = tk.Canvas(outer, height=200, bg="#fffdf8", highlightthickness=1, highlightbackground="#e4ddd0")
        self.canvas.pack(fill="x")
        self.command = tk.StringVar(value="Command: —")
        ttk.Label(outer, textvariable=self.command, font=("Segoe UI", 12)).pack(anchor="w", pady=(10, 0))

        self.restart()

    def current_controller(self) -> BaseController:
        return self.controllers[self.label_to_key[self.controller_var.get()]]

    def restart(self) -> None:
        self.pause()
        room_test, warmup = self.slices[self.room_var.get()]
        self.session = RoomSession(self.current_controller(), room_test, warmup, self.config)
        self.status.set(f"Step 0 of {self.session.total}. Press Play or Step.")
        self.command.set("Command: —")
        for var in self.readouts.values():
            var.set("—")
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
        forecast_text = "—" if forecast is None else f"{float(forecast):.2f}"
        comfort = "in band" if snap["comfortable"] else "outside band"
        self.readouts["time"].set(pd.Timestamp(snap["timestamp"]).strftime("%Y-%m-%d %H:%M"))
        self.readouts["occupancy"].set(f"{float(snap['occupancy']):.0f}")
        self.readouts["forecast"].set(forecast_text)
        self.readouts["indoor"].set(f"{float(snap['t_indoor']):.2f} °C")
        self.readouts["setpoint"].set(f"{float(snap['t_set']):.2f} °C")
        self.readouts["lights"].set(f"{float(snap['d_light']):.0f}%")
        self.readouts["plugs"].set(f"{float(snap['m_plug']):.2f}")
        self.readouts["power"].set(f"{float(snap['p_kw']):.3f} kW")
        self.readouts["energy"].set(f"{float(snap['kwh']):.2f} kWh")
        self.readouts["comfort"].set(f"{float(snap['violation']):.2f} °C·h")
        self.status.set(f"Step {snap['step']} of {snap['total']} · comfort {comfort}")
        self.command.set(
            f"Command: HVAC {float(snap['t_set']):.2f} °C · lights {float(snap['d_light']):.0f}% · "
            f"plugs {float(snap['m_plug']):.2f}"
        )
        self._draw()

    def _draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 800)
        height = 200
        left, right, top, bottom = 48, 16, 16, 28
        plot_w = width - left - right
        plot_h = height - top - bottom
        t_min, t_max = 18.0, 30.0

        def y_of(temp: float) -> float:
            clipped = min(max(temp, t_min), t_max)
            return top + (t_max - clipped) / (t_max - t_min) * plot_h

        canvas.create_rectangle(left, y_of(25.5), left + plot_w, y_of(23.0), fill="#e5f2e4", outline="")
        canvas.create_line(left, top, left, top + plot_h, fill="#c8c0b4")
        canvas.create_line(left, top + plot_h, left + plot_w, top + plot_h, fill="#c8c0b4")
        for temp in (18, 22, 24, 28):
            y = y_of(temp)
            canvas.create_text(left - 8, y, text=str(temp), anchor="e", fill="#5c564c", font=("Segoe UI", 8))
            canvas.create_line(left, y, left + plot_w, y, fill="#eee8dc")

        if self.session is None or not self.session.trace:
            canvas.create_text(
                left + plot_w / 2,
                top + plot_h / 2,
                text="The trace appears after the first step.",
                fill="#5c564c",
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
                canvas.create_line(*points, fill=color, width=2)

        polyline(self.session.set_trace, "#4C78A8")
        polyline(self.session.trace, "#E45756")
        canvas.create_text(left + 8, top + 8, text="Indoor", anchor="nw", fill="#E45756", font=("Segoe UI", 9))
        canvas.create_text(left + 70, top + 8, text="Setpoint", anchor="nw", fill="#4C78A8", font=("Segoe UI", 9))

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
