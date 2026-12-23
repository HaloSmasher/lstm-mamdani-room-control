"""IoT apartment data loading, sequence preparation, and LSTM occupancy model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from config import Config, DEFAULT_CONFIG
from paths import app_dir, bundle_dir, occupancy_model_path, resolve_dataset_path
from replay_data import chronological_split

ArrayLike = Union[np.ndarray, torch.Tensor]

_bundle_dir = bundle_dir


# Column order and room order of data/apartment_iot_12m.csv.
_ROOMS: Tuple[str, ...] = ("Living_Room", "Bedroom_1", "Study_Room")
_COLUMNS: Tuple[str, ...] = (
    "timestamp",
    "room_id",
    "occupancy",
    "pir_motion",
    "co2_ppm",
    "t_indoor",
    "t_outdoor",
    "power_kw",
)
# (start_hour, end_hour, probability). Weekday tuple, then weekend tuple.
_OCC_BANDS: Dict[str, Tuple[Tuple[Tuple[float, float, float], ...], Tuple[Tuple[float, float, float], ...]]] = {
    "Living_Room": (
        ((7, 8, 0.45), (8, 9, 0.57), (9, 10, 0.25), (18, 19, 0.51), (19, 22, 0.81), (22, 23, 0.78), (23, 24, 0.29)),
        ((8, 9, 0.19), (9, 23, 0.73), (23, 24, 0.21)),
    ),
    "Bedroom_1": (
        ((0, 7, 0.92), (7, 8, 0.41), (22, 23, 0.25), (23, 24, 0.80)),
        ((0, 7, 0.90), (7, 8, 0.35), (13, 16, 0.31), (22, 23, 0.27), (23, 24, 0.81)),
    ),
    "Study_Room": (
        ((9, 12, 0.60), (12, 13, 0.45), (13, 14, 0.13), (14, 18, 0.65), (18, 19, 0.23), (20, 23, 0.60), (23, 24, 0.22)),
        ((9, 12, 0.56), (12, 13, 0.45), (13, 14, 0.12), (14, 18, 0.65), (18, 19, 0.24), (20, 23, 0.60), (23, 24, 0.20)),
    ),
}
_OCC_DEFAULT: Dict[str, Tuple[float, float]] = {
    "Living_Room": (0.10, 0.08),
    "Bedroom_1": (0.05, 0.05),
    "Study_Room": (0.06, 0.06),
}


def load_or_generate_data(
    csv_path: str = "data/apartment_iot_12m.csv",
    config: Optional[Config] = None,
) -> pd.DataFrame:
    """Load the apartment CSV if present; otherwise synthesize and save one.

    Generation uses the same steps as before: one random stream, a 15-minute
    calendar, then outdoor temperature, an occupancy schedule, and an indoor
    lag. The saved table matches the current file: 2025, three named rooms,
    and PIR, CO2, and power beside the original columns. An existing file is
    read and left unchanged.
    """
    config = config or DEFAULT_CONFIG
    path = resolve_dataset_path(csv_path)
    if path.is_file():
        return pd.read_csv(path, parse_dates=["timestamp"])

    rng = np.random.default_rng(config.seed)
    steps_per_year = 365 * 24 * (60 // config.sampling_interval_min)  # 35_040 @ 15 min
    timestamps = pd.date_range(
        start="2025-01-01 00:00:00",
        periods=steps_per_year,
        freq=f"{config.sampling_interval_min}min",
    )
    t_outdoor = _synthetic_outdoor(timestamps, rng)
    power = _synthetic_power(timestamps, rng)

    rows: List[Dict[str, Any]] = []
    for room_id in _ROOMS:
        occupancy = _synthetic_occupancy(timestamps, rng, room_id)
        t_indoor = _synthetic_indoor(t_outdoor, occupancy, rng)
        pir = _synthetic_pir(occupancy, rng)
        co2 = _synthetic_co2(occupancy, rng)
        room_power = _room_power(power, timestamps, rng, room_id)
        for ts, occ, motion, ppm, ti, to, kw in zip(
            timestamps, occupancy, pir, co2, t_indoor, t_outdoor, room_power
        ):
            rows.append(
                {
                    "timestamp": ts,
                    "room_id": room_id,
                    "occupancy": int(occ),
                    "pir_motion": int(motion),
                    "co2_ppm": float(ppm),
                    "t_indoor": float(ti),
                    "t_outdoor": float(to),
                    "power_kw": float(kw),
                }
            )

    df = pd.DataFrame(rows, columns=list(_COLUMNS))
    df = _with_gaps_and_duplicates(df, rng)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _synthetic_outdoor(timestamps: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Seasonal outdoor temperature plus a daily ripple. Shared by every room."""
    day_of_year = timestamps.dayofyear.to_numpy(dtype=float)
    hour = timestamps.hour.to_numpy(dtype=float) + timestamps.minute.to_numpy(dtype=float) / 60.0
    seasonal = 6.5 * np.sin(2 * math.pi * (day_of_year - 106) / 365.0) + 24.5
    diurnal = 3.5 * np.sin(2 * math.pi * (hour - 15) / 24.0)
    noise = rng.normal(0.0, 0.6, size=len(timestamps))
    return np.round(seasonal + diurnal + noise, 2)


def _occupancy_base(room_id: str, ts: pd.Timestamp) -> float:
    """Weekday and weekend routines. Hours outside a band use the room default."""
    weekend = ts.dayofweek >= 5
    bands = _OCC_BANDS[room_id][1 if weekend else 0]
    hour = ts.hour + ts.minute / 60.0
    for start, end, probability in bands:
        if start <= hour < end:
            return probability
    return _OCC_DEFAULT[room_id][1 if weekend else 0]


def _synthetic_occupancy(
    timestamps: pd.DatetimeIndex, rng: np.random.Generator, room_id: str
) -> np.ndarray:
    """Schedule probability, a small nudge, then a coin flip. Same as the old generator."""
    occ = np.zeros(len(timestamps), dtype=np.int8)
    for i, ts in enumerate(timestamps):
        base = _occupancy_base(room_id, ts)
        p = min(max(base + rng.normal(0, 0.05), 0.0), 1.0)
        occ[i] = 1 if rng.random() < p else 0
    return occ


def _synthetic_pir(occupancy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """PIR follows occupancy, with a false alarm on an empty step and a miss on an occupied one."""
    pir = occupancy.copy()
    for i, occ in enumerate(occupancy):
        if occ == 0 and rng.random() < 0.02:
            pir[i] = 1
        elif occ == 1 and rng.random() < 0.08:
            pir[i] = 0
    return pir


def _synthetic_co2(occupancy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same lag as indoor temperature: step toward 420 ppm empty or 730 ppm occupied."""
    co2 = np.empty(len(occupancy), dtype=float)
    co2[0] = 420.0
    for i in range(1, len(occupancy)):
        level = 730.0 if occupancy[i] else 420.0
        co2[i] = co2[i - 1] + 0.11 * (level - co2[i - 1])
        co2[i] += rng.normal(0.0, 5.0)
        co2[i] = min(max(co2[i], 400.0), 730.0)
    return np.round(co2, 1)


def _synthetic_indoor(
    t_outdoor: np.ndarray,
    occupancy: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """First-order lag toward outdoor temperature, and a pull to 24 °C when occupied."""
    target = 24.0
    t = np.empty(len(t_outdoor), dtype=float)
    t[0] = target + rng.normal(0, 0.3)
    for i in range(1, len(t_outdoor)):
        alpha = 0.024 if occupancy[i] else 0.012
        hvac_pull = 0.03 * (target - t[i - 1]) if occupancy[i] else 0.0
        t[i] = t[i - 1] + alpha * (t_outdoor[i] - t[i - 1]) + hvac_pull
        t[i] += rng.normal(0, 0.20)
    return np.round(t, 2)


def _synthetic_power(timestamps: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """One load series: low at night, and a high or standby level through the day."""
    power = np.empty(len(timestamps), dtype=float)
    high = False
    for i, ts in enumerate(timestamps):
        hour = ts.hour + ts.minute / 60.0
        if rng.random() < 0.15:
            if 7.0 <= hour < 23.0:
                p_high = 0.65 + 0.15 * math.sin(2 * math.pi * (hour - 8.0) / 24.0)
            else:
                p_high = 0.12 if hour >= 23.0 else 0.0
            high = rng.random() < p_high
        if hour < 7.0 or (hour >= 23.0 and not high):
            if rng.random() < 0.85:
                power[i] = rng.normal(0.07, 0.012)
            else:
                power[i] = rng.normal(0.22, 0.06)
        elif high:
            level = 1.76 + 0.08 * math.sin(2 * math.pi * (hour - 9.0) / 24.0)
            power[i] = level + rng.normal(0.0, 0.19)
        else:
            power[i] = rng.normal(0.39, 0.018)
    return power


def _room_power(
    shared: np.ndarray,
    timestamps: pd.DatetimeIndex,
    rng: np.random.Generator,
    room_id: str,
) -> np.ndarray:
    """Shared load plus a little room noise. The bedroom is higher overnight."""
    hour = timestamps.hour.to_numpy()
    power = shared + rng.normal(0.0, 0.026, size=len(shared))
    if room_id == "Bedroom_1":
        power[hour < 7] += 0.16
        power[hour >= 23] += 0.10
    return np.round(np.clip(power, 0.0, 2.25), 3)


def _with_gaps_and_duplicates(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Blank 525 indoor temperatures, then append 50 exact copies of rows that still have one."""
    out = df.copy()
    blank_at = rng.choice(len(out), size=525, replace=False)
    indoor_col = out.columns.get_loc("t_indoor")
    out.iloc[blank_at, indoor_col] = np.nan
    filled = np.flatnonzero(out["t_indoor"].notna().to_numpy())
    pick = rng.choice(filled, size=50, replace=False)
    return pd.concat([out, out.iloc[pick]], ignore_index=True)


def prepare_sequences(
    df: pd.DataFrame,
    config: Optional[Config] = None,
    build_windows: bool = True,
) -> Dict[str, Any]:
    """
    Clean data, split chronologically, fit scaler on train `t_indoor` only,
    and build sliding windows X (N, k, 2) and binary occupancy targets y at t+1.
    """
    config = config or DEFAULT_CONFIG
    k = config.lookback
    delta = config.horizon

    _work, train_df, val_df, test_df = chronological_split(df, config)

    scaler = MinMaxScaler()
    train_indoor = train_df[["t_indoor"]].to_numpy()
    scaler.fit(train_indoor)

    def _scale_split(split_df: pd.DataFrame) -> pd.DataFrame:
        out = split_df.copy()
        out["t_indoor_scaled"] = scaler.transform(out[["t_indoor"]].to_numpy())
        return out

    train_s = _scale_split(train_df)
    val_s = _scale_split(val_df)
    test_s = _scale_split(test_df)

    if build_windows:
        (X_train, y_train) = _windows_for_split(train_s, k, delta)
        (X_val, y_val) = _windows_for_split(val_s, k, delta)
        (X_test, y_test) = _windows_for_split(test_s, k, delta)
    else:
        empty_x = np.empty((0, k, 2), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.float32)
        X_train, y_train = empty_x, empty_y
        X_val, y_val = empty_x, empty_y
        X_test, y_test = empty_x, empty_y

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
        "scaler": scaler,
        "splits": {"train": train_s, "val": val_s, "test": test_s},
    }


def _windows_for_split(
    split_df: pd.DataFrame, lookback: int, horizon: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Build per-room sliding windows; features: [occupancy, t_indoor_scaled]."""
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for _, grp in split_df.groupby("room_id", sort=False):
        occ = grp["occupancy"].to_numpy(dtype=np.float32)
        temp = grp["t_indoor_scaled"].to_numpy(dtype=np.float32)
        n = len(grp)
        for t in range(lookback, n - horizon):
            window = np.stack([occ[t - lookback : t], temp[t - lookback : t]], axis=-1)
            xs.append(window)
            ys.append(int(occ[t + horizon]))
    if not xs:
        empty_x = np.empty((0, lookback, 2), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.float32)
        return empty_x, empty_y
    X = np.stack(xs, axis=0).astype(np.float32)
    y = np.array(ys, dtype=np.float32)
    return X, y


class LSTMOccupancyForecaster(nn.Module):
    """Two-layer LSTM occupancy classifier with dropout and sigmoid output."""

    def __init__(self, config: Optional[Config] = None) -> None:
        super().__init__()
        config = config or DEFAULT_CONFIG
        h1, h2 = config.lstm.hidden_sizes
        self.lstm1 = nn.LSTM(input_size=2, hidden_size=h1, batch_first=True)
        self.dropout = nn.Dropout(config.lstm.dropout)
        self.lstm2 = nn.LSTM(input_size=h1, hidden_size=h2, batch_first=True)
        self.head = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.dropout(out)
        out, _ = self.lstm2(out)
        last = out[:, -1, :]
        return torch.sigmoid(self.head(last)).squeeze(-1)


class TorchOccupancyPredictor:
    """Adapter so the controller can call ``predict_occupancy`` on a PyTorch net."""

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None) -> None:
        self.model = model
        self.device = device or next(model.parameters()).device
        self.model.to(self.device)
        self.model.eval()

    def predict_occupancy(self, feats: np.ndarray) -> float:
        window = np.asarray(feats, dtype=np.float32)[None, ...]
        x = torch.from_numpy(window).to(self.device)
        with torch.no_grad():
            pred = self.model(x).detach().cpu().numpy()
        return float(np.reshape(pred, -1)[0])


def train_lstm(
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Optional[Config] = None,
    test_loader: Optional[DataLoader] = None,
) -> Dict[str, float]:
    """
    Train with Adam and BCELoss; early-stop on validation loss; persist best weights.
    Returns test metrics: Accuracy, F1, RMSE, MAE on ``test_loader`` (falls back to val).
    """
    config = config or DEFAULT_CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMOccupancyForecaster(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lstm.lr)
    criterion = nn.BCELoss()

    save_path = app_dir() / "models" / "lstm_occupancy.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0

    for epoch in range(config.lstm.max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

        val_loss = _eval_loss(model, val_loader, criterion, device)
        print(f"Epoch {epoch + 1}: val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.lstm.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), save_path)

    eval_loader = test_loader if test_loader is not None else val_loader
    probs, y_true = _predict_loader(model, eval_loader, device)
    y_pred_bin = (probs >= 0.5).astype(np.int32)

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred_bin)),
        "F1": float(f1_score(y_true, y_pred_bin, zero_division=0)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, probs))),
        "MAE": float(mean_absolute_error(y_true, probs)),
    }


def _predict_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    prob_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            preds = model(xb.to(device)).cpu().numpy()
            prob_chunks.append(preds)
            y_chunks.append(yb.numpy())
    probs = np.concatenate(prob_chunks, axis=0)
    y_true = np.concatenate(y_chunks, axis=0).astype(np.int32)
    return probs, y_true


def _eval_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            total += loss.item() * xb.size(0)
            count += xb.size(0)
    return total / max(count, 1)


def make_dataloaders(
    seq_bundle: Dict[str, Any],
    config: Optional[Config] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Utility: build train/val/test DataLoaders from ``prepare_sequences`` output."""
    config = config or DEFAULT_CONFIG
    bs = config.lstm.batch_size

    def _loader(split: str, shuffle: bool) -> DataLoader:
        X, y = seq_bundle[split]
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=bs, shuffle=shuffle)

    return _loader("train", True), _loader("val", False), _loader("test", False)