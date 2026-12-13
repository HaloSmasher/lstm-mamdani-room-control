"""Dataset split used by the controller. This module does not import PyTorch."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_CONFIG, Config
from onnx_forecast import NumpyMinMax
from paths import resolve_dataset_path, scaler_path


def load_apartment_csv(csv_path: str = "data/apartment_iot_12m.csv") -> pd.DataFrame:
    path = resolve_dataset_path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Apartment CSV was not found at {path}.")
    return pd.read_csv(path, parse_dates=["timestamp"])


def chronological_split(
    df: pd.DataFrame, config: Config | None = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean the table and cut it 70/15/15 in time order. Returns work, train, val, test."""
    config = config or DEFAULT_CONFIG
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
    return work, train_df, val_df, test_df


def load_saved_scaler() -> NumpyMinMax:
    path = scaler_path()
    if not path.is_file():
        raise FileNotFoundError(f"Indoor scaler was not found at {path}.")
    return NumpyMinMax.load(path)


def replay_bundle(config: Config | None = None) -> Dict[str, object]:
    config = config or DEFAULT_CONFIG
    df = load_apartment_csv()
    work, _train, _val, test_df = chronological_split(df, config)
    return {"frame": work, "test": test_df, "scaler": load_saved_scaler()}
