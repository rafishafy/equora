"""Shared dataclasses and business-day date index helper for forecasting models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    """Standardized output contract for every forecasting model."""

    model_name: str
    dates: pd.DatetimeIndex
    predicted: np.ndarray
    lower_80: np.ndarray
    upper_80: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Date": self.dates,
                "Predicted": self.predicted,
                "Lower_80": self.lower_80,
                "Upper_80": self.upper_80,
            }
        )


@dataclass
class ModelMetrics:
    """Walk-forward evaluation metrics for one model."""

    model_name: str
    mape: float
    rmse: float
    mae: float
    directional_accuracy: float
    coverage_80: float
    skill_vs_baseline: float
    folds: int
    weight: float = 0.0


def make_future_bdate_index(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Generate next `horizon` business-day dates strictly after `last_date`."""
    start = pd.Timestamp(last_date).normalize() + pd.offsets.BDay(1)
    return pd.bdate_range(start=start, periods=int(horizon))


def enforce_monotonic_bounds(
    predicted: np.ndarray,
    lower_80: np.ndarray,
    upper_80: np.ndarray,
    min_price: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure strictly positive prices and lower_80 <= predicted <= upper_80."""
    pred = np.maximum(np.asarray(predicted, dtype=float), min_price)
    lo = np.maximum(np.asarray(lower_80, dtype=float), min_price)
    hi = np.maximum(np.asarray(upper_80, dtype=float), min_price)

    lo = np.minimum(lo, pred)
    hi = np.maximum(hi, pred)
    return pred, lo, hi
