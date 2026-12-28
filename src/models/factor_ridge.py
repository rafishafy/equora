"""Multi-Factor Ridge model capturing mean-reversion & cross-asset momentum on vol-scaled targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import build_ml_feature_frame, compute_technical_indicators
from src.models.base import (
    ForecastResult,
    enforce_monotonic_bounds,
    make_future_bdate_index,
)

Z_80 = 1.2815515655446004


class FactorRidgeModel:
    """L2-regularized multi-factor linear model balancing trend models with mean-reversion signals."""

    name = "Multi-Factor Ridge"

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

        warmup = 30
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

        anchor_indices = np.arange(warmup, max_anchor + 1)
        stride = max(1, len(anchor_indices) // 160)
        anchor_indices = anchor_indices[::stride]

        if horizon <= 10:
            h_grid = np.arange(1, horizon + 1)
        else:
            h_set = sorted(set([1, 2, 3, 5, 7, 10, 14, 18, 22, 26, horizon]))
            h_grid = np.array([h for h in h_set if 1 <= h <= horizon], dtype=int)

        X_base_arr = ml_X[base_cols].to_numpy(dtype=float)
        z_ema_col = base_cols.index("z_ema50")
        rsi_col = base_cols.index("rsi_14")

        rows_X: list[np.ndarray] = []
        rows_y: list[np.ndarray] = []
        for h in h_grid:
            valid = anchor_indices[(anchor_indices + h) < n]
            if len(valid) == 0:
                continue
            b = X_base_arr[valid]
            sqrt_h = float(np.sqrt(h))
            h_col = np.full((len(valid), 1), float(h) / max(horizon, 1), dtype=float)
            sh_col = np.full((len(valid), 1), sqrt_h, dtype=float)
            inter_z = (b[:, z_ema_col] * sqrt_h).reshape(-1, 1)
            inter_rsi = (b[:, rsi_col] * sqrt_h).reshape(-1, 1)
            rows_X.append(np.hstack([b, h_col, sh_col, inter_z, inter_rsi]))

            denom = np.maximum(sigma_arr[valid] * sqrt_h, 0.004)
            z_target = np.clip((log_p[valid + h] - log_p[valid]) / denom, -4.5, 4.5)
            rows_y.append(z_target)

        X_train = np.vstack(rows_X)
        y_train = np.concatenate(rows_y)

        pipe = make_pipeline(StandardScaler(), Ridge(alpha=65.0))
        pipe.fit(X_train, y_train)
        resid = y_train - pipe.predict(X_train)
        q10_res = float(np.percentile(resid, 10))
        q90_res = float(np.percentile(resid, 90))

        # Predict at latest timestamp T for h = 1..horizon
        last_b = np.repeat(X_base_arr[-1:, :], horizon, axis=0)
        steps = np.arange(1, horizon + 1, dtype=float)
        sqrt_steps = np.sqrt(steps)
        X_pred = np.hstack(
            [
                last_b,
                (steps / max(horizon, 1)).reshape(-1, 1),
                sqrt_steps.reshape(-1, 1),
                (last_b[:, z_ema_col] * sqrt_steps).reshape(-1, 1),
                (last_b[:, rsi_col] * sqrt_steps).reshape(-1, 1),
            ]
        )
        z_pred = np.clip(np.asarray(pipe.predict(X_pred), dtype=float) * 0.85, -2.2, 2.2)

        scale = sigma_T * sqrt_steps
        r_mid = z_pred * scale
        r_lo = np.minimum((z_pred + q10_res) * scale, r_mid - 0.70 * Z_80 * scale)
        r_hi = np.maximum((z_pred + q90_res) * scale, r_mid + 0.70 * Z_80 * scale)

        pred, lo, hi = enforce_monotonic_bounds(
            last_price * np.exp(r_mid),
            last_price * np.exp(r_lo),
            last_price * np.exp(r_hi),
        )
        return ForecastResult(
            model_name=self.name,
            dates=dates,
            predicted=pred,
            lower_80=lo,
            upper_80=hi,
            metadata={"ewma_vol_daily": round(sigma_T, 4), "train_samples": int(len(X_train))},
        )
