"""Locations for the dataset, checkpoints, and frozen-executable bundle."""

from __future__ import annotations

import sys
from pathlib import Path


def app_dir() -> Path:
    """Folder that holds the script, or the executable when frozen."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def bundle_dir() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return app_dir()


def _resolve(relative: str) -> Path:
    requested = Path(relative)
    if requested.is_file():
        return requested
    beside = app_dir() / relative
    if beside.is_file():
        return beside
    bundled = bundle_dir() / relative
    if bundled.is_file():
        return bundled
    return beside


def resolve_dataset_path(csv_path: str = "data/apartment_iot_12m.csv") -> Path:
    """Prefer a CSV next to the program, then one bundled inside the executable."""
    return _resolve(csv_path)


def occupancy_model_path() -> Path:
    """PyTorch checkpoint beside the program, or bundled, or the local save path."""
    return _resolve("models/lstm_occupancy.pt")


def onnx_model_path() -> Path:
    """ONNX occupancy network beside the program, or bundled."""
    return _resolve("models/lstm_occupancy.onnx")


def scaler_path() -> Path:
    """Train-split indoor-temperature scaler saved next to the ONNX file."""
    return _resolve("models/indoor_scaler.npz")
