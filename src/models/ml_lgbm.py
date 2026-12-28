"""Horizon-conditioned LightGBM Quantile Regression on volatility-scaled targets + exogenous features."""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import (
    build_ml_feature_frame,
    calendar_fourier_features,
    compute_technical_indicators,
)
from src.models.base import (
    ForecastResult,
    enforce_monotonic_bounds,
    make_future_bdate_index,
)

Z_80 = 1.2815515655446004


class LightGBMQuantileModel:
    """Predict P10 / P50 / P90 volatility-standardized returns z_{t,h} = ln(P_{t+h}/P_t) / (sigma_t * sqrt(h))."""

    def __init__(self, use_seasonal_features: bool = False) -> None:
        self.use_seasonal_features = bool(use_seasonal_features)
        self.name = (
            "LightGBM Quantile (Seasonal)"
            if self.use_seasonal_features
            else "LightGBM Quantile"
        )

    def fit_predict(
        self,
        df: pd.DataFrame,
        horizon: int,
        future_dates: pd.DatetimeIndex | None = None,
        macro_df: pd.DataFrame | None = None,
        is_idx: bool = True,
    ) -> ForecastResult:
        feat_df = compute_technical_indicators(df)
        close = feat_df["Close"].astype(float)
        idx = pd.DatetimeIndex(feat_df.index)
        last_price = float(close.iloc[-1])
        last_date = pd.Timestamp(idx[-1])
        dates = future_dates if future_dates is not None else make_future_bdate_index(last_date, horizon)

        ml_X, base_cols = build_ml_feature_frame(feat_df, macro_df=macro_df, is_idx=is_idx)
        log_p = np.log(close.clip(lower=1e-6).to_numpy(dtype=float))
        sigma_arr = feat_df["ewma_vol_daily"].to_numpy(dtype=float)
        sigma_T = float(np.clip(sigma_arr[-1], 0.004, 0.12))
        n = len(ml_X)

        warmup = 25
        max_anchor = n - horizon - 1
        if max_anchor - warmup < 30:
            steps = np.arange(1, horizon + 1, dtype=float)
            band = Z_80 * sigma_T * np.sqrt(steps)
            pred, lo, hi = enforce_monotonic_bounds(
                np.full(horizon, last_price),
                np.exp(np.log(last_price) - band),
                np.exp(np.log(last_price) + band),
            )
            return ForecastResult(
                model_name=self.name,
                dates=dates,
                predicted=pred,
                lower_80=lo,
                upper_80=hi,
                metadata={"fallback": True},
            )

        # Sample up to ~160 anchor dates for fast, well-regularized multi-fold execution
        anchor_indices = np.arange(warmup, max_anchor + 1)
        stride = max(1, len(anchor_indices) // 160)
        anchor_indices = anchor_indices[::stride]

        if horizon <= 10:
            h_grid = np.arange(1, horizon + 1)
        else:
            h_set = sorted(set([1, 2, 3, 5, 7, 10, 14, 18, 22, 26, horizon]))
            h_grid = np.array([h for h in h_set if 1 <= h <= horizon], dtype=int)

        X_base_arr = ml_X[base_cols].to_numpy(dtype=float)
        cal_hist_df = calendar_fourier_features(idx) if self.use_seasonal_features else None
        cal_hist_arr = cal_hist_df.to_numpy(dtype=float) if cal_hist_df is not None else None
        cal_cols = list(cal_hist_df.columns) if cal_hist_df is not None else []

        rows_X: list[np.ndarray] = []
        rows_y: list[np.ndarray] = []

        for h in h_grid:
            t_idx = anchor_indices[(anchor_indices + h) < n]
            if len(t_idx) == 0:
                continue

            sqrt_h = float(np.sqrt(h))
            block_base = X_base_arr[t_idx]
            h_col = np.full((len(t_idx), 1), float(h), dtype=float)
            sqrt_h_col = np.full((len(t_idx), 1), sqrt_h, dtype=float)
            parts = [block_base, h_col, sqrt_h_col]
            if cal_hist_arr is not None:
                parts.append(cal_hist_arr[t_idx + h])
            rows_X.append(np.hstack(parts))

            # Volatility-normalized target gives equal weight across short (h=1) and long (h=30) horizons
            denom = np.maximum(sigma_arr[t_idx] * sqrt_h, 0.004)
            z_target = np.clip((log_p[t_idx + h] - log_p[t_idx]) / denom, -4.5, 4.5)
            rows_y.append(z_target)

        X_train = np.vstack(rows_X)
        y_train = np.concatenate(rows_y)

        # Prediction matrix at latest timestamp T for h = 1..horizon
        last_base = np.repeat(X_base_arr[-1:, :], horizon, axis=0)
        steps = np.arange(1, horizon + 1, dtype=float)
        sqrt_steps = np.sqrt(steps)
        pred_parts = [last_base, steps.reshape(-1, 1), sqrt_steps.reshape(-1, 1)]
        if self.use_seasonal_features:
            cal_fut_arr = calendar_fourier_features(dates).to_numpy(dtype=float)
            pred_parts.append(cal_fut_arr)
        X_pred = np.hstack(pred_parts)

        feature_names = base_cols + ["horizon", "sqrt_horizon"] + cal_cols
        X_train_df = pd.DataFrame(X_train, columns=feature_names)
        X_pred_df = pd.DataFrame(X_pred, columns=feature_names)

        preds_q: dict[float, np.ndarray] = {}
        top_features: list[tuple[str, float]] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for q in (0.10, 0.50, 0.90):
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=95,
                    learning_rate=0.045,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=25,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_alpha=0.25,
                    reg_lambda=1.2,
                    random_state=42,
                    verbose=-1,
                    n_jobs=1,
                    importance_type="gain",
                )
                model.fit(X_train_df, y_train)
                preds_q[q] = np.asarray(model.predict(X_pred_df), dtype=float)
                if q == 0.50:
                    imp = np.asarray(model.feature_importances_, dtype=float)
                    total_imp = float(np.sum(imp))
                    if total_imp > 0:
                        norm_imp = imp / total_imp * 100.0
                        paired = sorted(
                            zip(feature_names, norm_imp),
                            key=lambda kv: kv[1],
                            reverse=True,
                        )
                        top_features = [(k, round(float(v), 1)) for k, v in paired[:8] if v > 0.1]

        # Rescale standardized quantiles back to log-returns using current EWMA volatility
        scale = sigma_T * sqrt_steps
        z50 = np.clip(preds_q[0.50] * 0.85, -2.4, 2.4)
        q50 = z50 * scale
        min_half_band = Z_80 * scale * 0.65
        q10 = np.minimum(preds_q[0.10] * scale, q50 - min_half_band)
        q90 = np.maximum(preds_q[0.90] * scale, q50 + min_half_band)

        pred, lo, hi = enforce_monotonic_bounds(
            last_price * np.exp(q50),
            last_price * np.exp(q10),
            last_price * np.exp(q90),
        )
        return ForecastResult(
            model_name=self.name,
            dates=dates,
            predicted=pred,
            lower_80=lo,
            upper_80=hi,
            metadata={
                "use_seasonal_features": self.use_seasonal_features,
                "ewma_vol_daily": round(sigma_T, 4),
                "vol_scaled_target": True,
                "train_samples": int(len(X_train)),
                "top_features": top_features,
            },
        )
