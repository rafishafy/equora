"""Auto-seasonality detection (STL + Kruskal-Wallis + Fourier R^2) & monthly win-rate matrix."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from statsmodels.tsa.seasonal import STL

MONTH_LABELS_ID = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}


def _stl_strength(series: pd.Series, period: int, seasonal: int | None = None) -> float:
    """Compute Hyndman-Khandakar STL seasonal strength in [0, 1]."""
    clean = series.dropna().astype(float)
    min_cycles = 3 if period == 12 else 4
    if len(clean) < max(period * min_cycles, 36):
        return 0.0
    try:
        kwargs: dict[str, Any] = {"period": period, "robust": True}
        if seasonal is not None:
            kwargs["seasonal"] = seasonal
        res = STL(clean.to_numpy(), **kwargs).fit()
        var_sr = float(np.var(res.seasonal + res.resid))
        if var_sr <= 1e-12:
            return 0.0
        var_r = float(np.var(res.resid))
        return float(np.clip(1.0 - var_r / var_sr, 0.0, 1.0))
    except Exception:
        return 0.0


def _harmonic_r2_on_returns(close: pd.Series) -> float:
    """Measure variance of detrended daily log-returns/prices explained by annual+monthly harmonics."""
    log_p = np.log(close.astype(float).clip(lower=1e-9))
    if len(log_p) < 120:
        return 0.0

    # Detrended log price around rolling 63-day moving average (captures recurring annual/monthly waves)
    ma = log_p.rolling(63, min_periods=20, center=False).mean().bfill()
    detrended = (log_p - ma).dropna()
    if len(detrended) < 100 or float(np.var(detrended)) < 1e-10:
        return 0.0

    doy = detrended.index.dayofyear.to_numpy(dtype=float)
    dom = detrended.index.day.to_numpy(dtype=float)
    cols = []
    for k in (1, 2, 3):
        cols.append(np.sin(2.0 * np.pi * k * doy / 365.25))
        cols.append(np.cos(2.0 * np.pi * k * doy / 365.25))
    cols.append(np.sin(2.0 * np.pi * dom / 30.4375))
    cols.append(np.cos(2.0 * np.pi * dom / 30.4375))

    X = np.column_stack(cols)
    y = detrended.to_numpy(dtype=float)
    model = Ridge(alpha=5.0)
    model.fit(X, y)
    r2 = float(model.score(X, y))
    return float(np.clip(r2, 0.0, 1.0))


def analyze_seasonality(df: pd.DataFrame) -> dict[str, Any]:
    """Detect monthly/annual/trading-cycle seasonality and compute monthly win-rate statistics."""
    close = df["Close"].astype(float).dropna()
    close.index = pd.to_datetime(close.index)

    # Monthly resampled returns
    monthly_close = close.resample("ME").last().dropna()
    monthly_ret = monthly_close.pct_change().dropna() * 100.0

    monthly_rows: list[dict[str, Any]] = []
    month_groups: list[np.ndarray] = []

    for m in range(1, 13):
        vals = monthly_ret[monthly_ret.index.month == m].to_numpy(dtype=float)
        if len(vals) >= 2:
            month_groups.append(vals)
        avg_r = float(np.mean(vals)) if len(vals) > 0 else 0.0
        med_r = float(np.median(vals)) if len(vals) > 0 else 0.0
        win_r = float(np.mean(vals > 0.0) * 100.0) if len(vals) > 0 else 0.0
        monthly_rows.append(
            {
                "month_num": m,
                "month": MONTH_LABELS_ID[m],
                "avg_return_pct": round(avg_r, 2),
                "median_return_pct": round(med_r, 2),
                "win_rate_pct": round(win_r, 1),
                "sample_years": int(len(vals)),
            }
        )
    monthly_stats_df = pd.DataFrame(monthly_rows)

    # Year x Month heatmap dataframe (long form for Altair)
    heatmap_rows: list[dict[str, Any]] = []
    for dt, val in monthly_ret.items():
        heatmap_rows.append(
            {
                "Year": str(dt.year),
                "Month": MONTH_LABELS_ID[int(dt.month)],
                "month_num": int(dt.month),
                "return_pct": round(float(val), 2),
            }
        )
    heatmap_df = pd.DataFrame(heatmap_rows)

    # 1. STL on monthly returns (period=12) only if >= 36 months (3 full annual cycles)
    # Use smooth seasonal window=13 to prevent overfitting short noise bursts
    has_3y_monthly = len(monthly_ret) >= 36
    stl_monthly = _stl_strength(monthly_ret, period=12, seasonal=13) if has_3y_monthly else 0.0

    # 2. STL on detrended daily log-prices (period=21 trading-day monthly cycle, 20+ cycles in 2Y)
    log_p = np.log(close.clip(lower=1e-9))
    daily_detrended = (log_p - log_p.rolling(21, min_periods=5).mean()).dropna()
    stl_daily_21 = _stl_strength(
        daily_detrended.tail(min(len(daily_detrended), 504)),
        period=21,
        seasonal=15,
    )

    # 3. Harmonic regression R^2
    harmonic_r2 = _harmonic_r2_on_returns(close)

    # 4. Kruskal-Wallis test across months
    kw_stat = 0.0
    kw_pvalue = 1.0
    if len(month_groups) >= 6:
        try:
            res = stats.kruskal(*month_groups)
            kw_stat = float(res.statistic) if np.isfinite(res.statistic) else 0.0
            kw_pvalue = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
        except Exception:
            kw_stat, kw_pvalue = 0.0, 1.0

    kw_score = float(np.clip(1.0 - kw_pvalue, 0.0, 1.0)) if kw_pvalue < 0.20 else 0.0

    # Composite seasonality strength score [0, 1] designed to reject pure random walks
    # Penalize harmonic R^2 alone when neither STL daily/monthly nor Kruskal-Wallis supports seasonality
    raw_score = (
        (0.28 * stl_monthly if has_3y_monthly else 0.0)
        + 0.42 * stl_daily_21
        + 0.25 * kw_score
        + 0.15 * min(1.0, harmonic_r2 * 1.4)
    )
    denom = 1.10 if has_3y_monthly else 0.82
    strength_score = float(np.clip(raw_score / denom, 0.0, 1.0))

    if strength_score >= 0.50 or (kw_pvalue < 0.05 and (stl_daily_21 >= 0.25 or harmonic_r2 >= 0.20)):
        label = "Kuat"
        is_seasonal = True
        badge_color = "violet"
    elif strength_score >= 0.34 or (kw_pvalue < 0.10 and (stl_daily_21 >= 0.20 or stl_monthly >= 0.40)):
        label = "Moderat"
        is_seasonal = True
        badge_color = "blue"
    else:
        label = "Lemah"
        is_seasonal = False
        badge_color = "gray"

    # Best & worst months (requiring >= 1 sample)
    valid_m = monthly_stats_df[monthly_stats_df["sample_years"] >= 1]
    if not valid_m.empty:
        best_months = valid_m.sort_values("avg_return_pct", ascending=False).head(2)["month"].tolist()
        worst_months = valid_m.sort_values("avg_return_pct", ascending=True).head(2)["month"].tolist()
    else:
        best_months, worst_months = [], []

    curr_month = int(close.index[-1].month)
    curr_row = monthly_stats_df[monthly_stats_df["month_num"] == curr_month].iloc[0].to_dict()

    if is_seasonal:
        summary = (
            f"Pola musiman terdeteksi **{label}** (skor {strength_score:.2f}). "
            "Sistem otomatis **mengaktifkan Model Seasonal Harmonic & fitur kalender Fourier pada LightGBM** "
            "untuk menangkap gelombang siklus bulanan/tahunan."
        )
    else:
        summary = (
            f"Pola musiman terdeteksi **{label}** (skor {strength_score:.2f}). "
            "Sistem otomatis **meredam bobot model musiman (0%)** dan memprioritaskan model **Tren & Momentum** "
            "agar tidak terjadi overfitting pada noise musiman palsu."
        )

    return {
        "strength_score": round(strength_score, 3),
        "stl_monthly": round(stl_monthly, 3),
        "stl_daily_21": round(stl_daily_21, 3),
        "harmonic_r2": round(harmonic_r2, 3),
        "kw_stat": round(kw_stat, 2),
        "kw_pvalue": round(kw_pvalue, 4),
        "label": label,
        "is_seasonal": is_seasonal,
        "badge_color": badge_color,
        "best_months": best_months,
        "worst_months": worst_months,
        "current_month_stats": curr_row,
        "monthly_stats": monthly_stats_df,
        "heatmap_df": heatmap_df,
        "summary": summary,
    }
