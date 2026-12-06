"""IoT apartment data loading, sequence preparation, and LSTM occupancy model."""

from __future__ import annotations

import math
import sys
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

ArrayLike = Union[np.ndarray, torch.Tensor]


def app_dir() -> Path:
    """Folder that holds the script, or the executable when frozen."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _bundle_dir() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return app_dir()


def resolve_dataset_path(csv_path: str = "data/apartment_iot_12m.csv") -> Path:
    """Prefer a CSV next to the program, then one bundled inside the executable."""
    requested = Path(csv_path)
    if requested.is_file():
        return requested
    beside = app_dir() / csv_path
    if beside.is_file():
        return beside
    bundled = _bundle_dir() / csv_path
    if bundled.is_file():
        return bundled
    return beside


def occupancy_model_path() -> Path:
    """Load a checkpoint beside the program or from the bundle; save beside the program."""
    local = app_dir() / "models" / "lstm_occupancy.pt"
    if local.is_file():
        return local
    bundled = _bundle_dir() / "models" / "lstm_occupancy.pt"
    if bundled.is_file():
        return bundled
    return local


def load_or_generate_data(
    csv_path: str = "data/apartment_iot_12m.csv",
    config: Optional[Config] = None,
    num_rooms: int = 4,
) -> pd.DataFrame:
    """Load apartment IoT CSV if present; otherwise synthesize and persist a 12-month dataset."""
    config = config or DEFAULT_CONFIG
    path = resolve_dataset_path(csv_path)
    if path.is_file():
        return pd.read_csv(path, parse_dates=["timestamp"])

    rng = np.random.default_rng(config.seed)
    steps_per_year = 365 * 24 * (60 // config.sampling_interval_min)  # 35_040 @ 15 min
    start = pd.Timestamp("2024-01-01 00:00:00")
    timestamps = pd.date_range(
        start=start, periods=steps_per_year, freq=f"{config.sampling_interval_min}min"
    )

    rows: List[Dict[str, Any]] = []
    for room_id in range(1, num_rooms + 1):
        t_outdoor = _synthetic_outdoor(timestamps, rng, room_id)
        occupancy = _synthetic_occupancy(timestamps, rng, room_id)
        t_indoor = _synthetic_indoor(t_outdoor, occupancy, rng, room_id)
        for ts, occ, ti, to in zip(timestamps, occupancy, t_indoor, t_outdoor):
            rows.append(
                {
                    "timestamp": ts,
                    "room_id": room_id,
                    "occupancy": int(occ),
                    "t_indoor": float(ti),
                    "t_outdoor": float(to),
                }
            )

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _synthetic_outdoor(
    timestamps: pd.DatetimeIndex, rng: np.random.Generator, room_id: int
) -> np.ndarray:
    """Seasonal outdoor temperature with diurnal ripple and room-specific bias."""
    day_of_year = timestamps.dayofyear.to_numpy(dtype=float)
    hour = timestamps.hour.to_numpy(dtype=float) + timestamps.minute.to_numpy(dtype=float) / 60.0
    seasonal = 12.0 * np.sin(2 * math.pi * (day_of_year - 80) / 365.0) + 18.0
    diurnal = 4.0 * np.sin(2 * math.pi * (hour - 14) / 24.0)
    noise = rng.normal(0.0, 0.6, size=len(timestamps))
    return seasonal + diurnal + noise + 0.3 * room_id


def _synthetic_occupancy(
    timestamps: pd.DatetimeIndex, rng: np.random.Generator, room_id: int
) -> np.ndarray:
    """Weekday vs weekend occupancy routines with stochastic flip."""
    occ = np.zeros(len(timestamps), dtype=np.int8)
    for i, ts in enumerate(timestamps):
        is_weekend = ts.dayofweek >= 5
        hour = ts.hour + ts.minute / 60.0
        if is_weekend:
            base = 1.0 if 9.0 <= hour < 23.0 else 0.15
        else:
            if room_id % 2 == 0:
                base = 1.0 if (7.0 <= hour < 9.0) or (18.0 <= hour < 23.0) else 0.1
            else:
                base = 1.0 if 8.0 <= hour < 22.0 else 0.08
        p = min(max(base + rng.normal(0, 0.05), 0.0), 1.0)
        occ[i] = 1 if rng.random() < p else 0
    return occ


def _synthetic_indoor(
    t_outdoor: np.ndarray,
    occupancy: np.ndarray,
    rng: np.random.Generator,
    room_id: int,
) -> np.ndarray:
    """First-order thermal lag toward outdoor with HVAC pull when occupied."""
    target = 24.0
    t = np.empty_like(t_outdoor, dtype=float)
    t[0] = target + rng.normal(0, 0.3)
    for i in range(1, len(t_outdoor)):
        alpha = 0.04 if occupancy[i] else 0.08
        hvac_pull = 0.25 * (target - t[i - 1]) if occupancy[i] else 0.0
        t[i] = t[i - 1] + alpha * (t_outdoor[i] - t[i - 1]) + hvac_pull
        t[i] += rng.normal(0, 0.15)
    return t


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

    work = df.drop_duplicates(subset=["timestamp", "room_id"]).dropna()
    work = work.sort_values(["room_id", "timestamp"]).reset_index(drop=True)

    train_ratio, val_ratio, _test_ratio = config.split_ratios
    unique_ts = work["timestamp"].drop_duplicates().sort_values()
    n_ts = len(unique_ts)
    train_end = int(n_ts * train_ratio)
    val_end = int(n_ts * (train_ratio + val_ratio))

    train_ts = set(unique_ts.iloc[:train_end])
    val_ts = set(unique_ts.iloc[train_end:val_end])
    test_ts = set(unique_ts.iloc[val_end:])

    train_df = work[work["timestamp"].isin(train_ts)]
    val_df = work[work["timestamp"].isin(val_ts)]
    test_df = work[work["timestamp"].isin(test_ts)]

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