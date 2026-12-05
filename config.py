"""Training, data, and control hyperparameters for room energy optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class LSTMConfig:
    lookback: int = 12  # steps (180 min at 15-min sampling)
    horizon: int = 1  # steps (15 min ahead)
    hidden_sizes: Tuple[int, int] = (64, 32)
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10


@dataclass(frozen=True)
class ControlConfig:
    t_target: float = 24.0  # °C
    comfort_band: Tuple[float, float] = (23.0, 25.5)  # °C
    hvac_bounds: Tuple[float, float] = (22.0, 28.0)  # °C
    w1: float = 1.0
    w2: float = 0.5


@dataclass(frozen=True)
class Config:
    seed: int = 42
    sampling_interval_min: int = 15
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    control: ControlConfig = field(default_factory=ControlConfig)

    @property
    def lookback(self) -> int:
        return self.lstm.lookback

    @property
    def horizon(self) -> int:
        return self.lstm.horizon


DEFAULT_CONFIG = Config()