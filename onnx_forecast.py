"""ONNX occupancy forecast and the numpy copy of the training scaler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort


class NumpyMinMax:
    """``MinMaxScaler.transform`` using saved ``scale_`` and ``min_``."""

    def __init__(self, scale: np.ndarray, minimum: np.ndarray) -> None:
        self.scale_ = np.asarray(scale, dtype=np.float64).reshape(-1)
        self.min_ = np.asarray(minimum, dtype=np.float64).reshape(-1)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.scale_ + self.min_

    @classmethod
    def load(cls, path: Path) -> "NumpyMinMax":
        saved = np.load(path)
        return cls(saved["scale"], saved["minimum"])


class OnnxOccupancyPredictor:
    """15-minute-ahead occupancy from a ``(lookback, 2)`` float32 window."""

    def __init__(self, path: Path) -> None:
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_occupancy(self, feats: np.ndarray) -> float:
        window = np.asarray(feats, dtype=np.float32)[None, ...]
        output = self.session.run(None, {self.input_name: window})[0]
        return float(np.reshape(output, -1)[0])
