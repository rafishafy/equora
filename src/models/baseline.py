"""Drift baseline benchmark model on log-returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import (
    ForecastResult,
    enforce_monotonic_bounds,
    make_future_bdate_index,
)

Z_80 = 1.2815515655446004


class DriftBaselineModel:
    """Simple random-walk with clipped trailing drift benchmark."""

    name = "Baseline (Drift)"

    def fit_predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        future_dates: pd.DatetimeIndex | None = None,
    ) -> ForecastResult:
        close = df["Close"].astype(float).dropna()
        last_price = float(close.iloc[-1])
        last_date = pd.Timestamp(close.index[-1])
        dates = future_dates if future_dates is not None else make_future_bdate_index(last_date, horizon)

        log_ret = np.log(close / close.shift(1)).dropna()
        recent_ret = log_ret.tail(min(len(log_ret), 126))
        drift = float(np.clip(recent_ret.mean(), -0.0025, 0.0025))
        hist_std = float(recent_ret.std()) if len(recent_ret) >= 5 else 0.015
        ewma_std = (
            float(log_ret.ewm(alpha=0.06, min_periods=5, adjust=False).std().iloc[-1])
            if len(log_ret) >= 5
            else hist_std
        )
        sigma = 0.40 * hist_std + 0.60 * (ewma_std if np.isfinite(ewma_std) else hist_std)
        if not np.isfinite(sigma) or sigma < 0.003:
            sigma = 0.015

        steps = np.arange(1, horizon + 1, dtype=float)
        log_pred = np.log(last_price) + drift * steps
        band = Z_80 * sigma * np.sqrt(steps)

        pred, lo, hi = enforce_monotonic_bounds(
            np.exp(log_pred),
            np.exp(log_pred - band),
            np.exp(log_pred + band),
        )
        return ForecastResult(
            model_name=self.name,
            dates=dates,
            predicted=pred,
            lower_80=lo,
            upper_80=hi,
            metadata={"drift_daily": drift, "sigma_daily": sigma},
        )
