"""Statistical trend (Holt-Winters damped ETS / ARIMA) and Seasonal Fourier Harmonic models."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.models.base import (
    ForecastResult,
    enforce_monotonic_bounds,
    make_future_bdate_index,
)

Z_80 = 1.2815515655446004


class StatisticalTrendModel:
    """Damped-trend Exponential Smoothing (ETS) on log-price with ARIMA fallback."""

    name = "Statistik (Damped ETS)"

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

        log_p = np.log(close.clip(lower=1e-6).to_numpy(dtype=float))
        log_ret = np.diff(log_p)
        hist_std = float(np.std(log_ret[-min(len(log_ret), 126) :])) if len(log_ret) >= 5 else 0.015
        ewma_std = (
            float(pd.Series(log_ret).ewm(alpha=0.06, min_periods=5, adjust=False).std().iloc[-1])
            if len(log_ret) >= 5
            else hist_std
        )
        sigma = 0.40 * hist_std + 0.60 * (ewma_std if np.isfinite(ewma_std) else hist_std)
        if not np.isfinite(sigma) or sigma < 0.003:
            sigma = 0.015

        method_used = "ETS"
        log_forecast: np.ndarray | None = None
        resid_std = sigma

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = ExponentialSmoothing(
                    log_p,
                    trend="add",
                    damped_trend=True,
                    seasonal=None,
                    initialization_method="estimated",
                )
                fit = model.fit(optimized=True, damping_trend=0.90)
                fc = np.asarray(fit.forecast(horizon), dtype=float)
                if np.all(np.isfinite(fc)):
                    log_forecast = fc
                    resid = np.asarray(fit.resid, dtype=float)
                    if len(resid) > 10 and np.isfinite(np.std(resid[1:])):
                        resid_std = max(sigma * 0.75, float(np.std(resid[1:])))
            except Exception:
                log_forecast = None

            if log_forecast is None:
                try:
                    arima = ARIMA(log_p, order=(1, 1, 1)).fit()
                    fc = np.asarray(arima.forecast(steps=horizon), dtype=float)
                    if np.all(np.isfinite(fc)):
                        log_forecast = fc
                        method_used = "ARIMA(1,1,1)"
                except Exception:
                    log_forecast = None

        if log_forecast is None:
            drift = float(np.clip(np.mean(log_ret[-60:]), -0.002, 0.002)) if len(log_ret) >= 5 else 0.0
            steps = np.arange(1, horizon + 1, dtype=float)
            log_forecast = np.log(last_price) + drift * steps
            method_used = "DriftFallback"
        else:
            # Anchor start seamlessly to last observed close to remove jump bias
            raw_shift = log_forecast - log_forecast[0]
            first_step_delta = float(np.clip(log_forecast[0] - np.log(last_price), -0.015, 0.015))
            log_forecast = np.log(last_price) + first_step_delta + raw_shift

        # Clamp cumulative horizon log-change to avoid explosive extrapolation
        steps = np.arange(1, horizon + 1, dtype=float)
        max_move = 3.0 * sigma * np.sqrt(steps)
        rel = np.clip(log_forecast - np.log(last_price), -max_move, max_move)
        log_pred = np.log(last_price) + rel

        band = Z_80 * resid_std * np.sqrt(steps)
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
            metadata={"method": method_used, "sigma_daily": resid_std},
        )


def _fourier_design_matrix(dates: pd.DatetimeIndex, t_idx: np.ndarray) -> np.ndarray:
    """Build annual, monthly, and weekly Fourier harmonics plus damped linear trend."""
    idx = pd.DatetimeIndex(dates)
    doy = idx.dayofyear.to_numpy(dtype=float)
    dom = idx.day.to_numpy(dtype=float)
    dow = idx.dayofweek.to_numpy(dtype=float)

    feats: list[np.ndarray] = [np.tanh(t_idx / 252.0)]
    # Annual harmonics (calendar year)
    for k in (1, 2, 3):
        feats.append(np.sin(2.0 * np.pi * k * doy / 365.25))
        feats.append(np.cos(2.0 * np.pi * k * doy / 365.25))
    # Monthly harmonics (calendar day-of-month)
    for k in (1, 2):
        feats.append(np.sin(2.0 * np.pi * k * dom / 30.4375))
        feats.append(np.cos(2.0 * np.pi * k * dom / 30.4375))
    # Weekly harmonic (trading days)
    feats.append(np.sin(2.0 * np.pi * dow / 5.0))
    feats.append(np.cos(2.0 * np.pi * dow / 5.0))

    return np.column_stack(feats)


class SeasonalHarmonicModel:
    """Ridge-regularized Fourier Harmonic + Damped Trend + AR(1) residual decay model."""

    name = "Seasonal (Fourier Harmonic)"

    def fit_predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        future_dates: pd.DatetimeIndex | None = None,
    ) -> ForecastResult:
        close = df["Close"].astype(float).dropna()
        idx = pd.DatetimeIndex(close.index)
        last_price = float(close.iloc[-1])
        last_date = pd.Timestamp(idx[-1])
        dates = future_dates if future_dates is not None else make_future_bdate_index(last_date, horizon)

        log_p = np.log(close.clip(lower=1e-6).to_numpy(dtype=float))
        n = len(log_p)
        t_hist = np.arange(n, dtype=float) - float(n - 1)
        t_fut = np.arange(1, horizon + 1, dtype=float)

        # Fit Ridge harmonic model on trailing window (up to 4 years) to capture relevant seasonal waves
        fit_len = min(n, 1008)
        log_fit = log_p[-fit_len:]
        idx_fit = idx[-fit_len:]
        t_fit = t_hist[-fit_len:]

        # Detrend linearly before fitting harmonics so seasonality is stationary
        slope_raw, intercept_raw = np.polyfit(t_fit, log_fit, 1)
        slope = float(np.clip(slope_raw, -0.0020, 0.0020))
        trend_fit = intercept_raw + slope * t_fit
        detrended = log_fit - trend_fit

        X_fit = _fourier_design_matrix(idx_fit, t_fit)[:, 1:]  # exclude tanh trend column
        ridge = Ridge(alpha=18.0)
        ridge.fit(X_fit, detrended)

        resid_hist = detrended - ridge.predict(X_fit)
        # Estimate damped AR(1) on residual to smoothly reconnect from last actual price
        if len(resid_hist) > 10:
            r_x = resid_hist[:-1]
            r_y = resid_hist[1:]
            denom = float(np.dot(r_x, r_x)) + 1e-12
            phi = float(np.clip(np.dot(r_x, r_y) / denom, 0.0, 0.96))
        else:
            phi = 0.85

        log_ret = np.diff(log_p)
        sigma = float(np.std(log_ret[-min(len(log_ret), 126) :])) if len(log_ret) >= 5 else 0.015
        if not np.isfinite(sigma) or sigma < 0.003:
            sigma = 0.015

        X_fut = _fourier_design_matrix(dates, t_fut)[:, 1:]
        seasonal_fut = ridge.predict(X_fut)
        seasonal_last = float(ridge.predict(X_fit[-1:])[0])
        seasonal_delta = seasonal_fut - seasonal_last

        # Damped linear drift + AR(1) mean-reversion component
        damping = 0.97 ** t_fut
        trend_delta = slope * t_fut * damping
        ar_reversion = float(resid_hist[-1]) * (phi**t_fut - 1.0) * 0.25

        rel = trend_delta + seasonal_delta + ar_reversion
        max_move = 2.8 * sigma * np.sqrt(t_fut)
        rel = np.clip(rel, -max_move, max_move)

        log_pred = np.log(last_price) + rel
        band = Z_80 * sigma * np.sqrt(t_fut) * 1.03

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
            metadata={"ar1_phi": round(phi, 3), "slope_daily": round(slope, 6)},
        )
