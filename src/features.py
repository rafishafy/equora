"""Causal technical indicators, support/resistance detection, money flow, and ML/Fourier features."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _compute_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).clip(0.0, 100.0)


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal technical, volatility, and volume/money-flow indicators."""
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    vol = out["Volume"].astype(float)

    out["log_return"] = np.log(close / close.shift(1))
    out["return_1d"] = close.pct_change(1)
    out["return_5d"] = close.pct_change(5)
    out["return_20d"] = close.pct_change(20)

    out["sma_20"] = close.rolling(20, min_periods=1).mean()
    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["ema_50"] = close.ewm(span=50, adjust=False).mean()
    out["ema_200"] = close.ewm(span=200, min_periods=20, adjust=False).mean()

    out["rsi_14"] = _compute_rsi_wilder(close, 14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema_12 - ema_26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    bb_std = close.rolling(20, min_periods=2).std().fillna(0.0)
    out["bb_mid"] = out["sma_20"]
    out["bb_upper"] = out["bb_mid"] + 2.0 * bb_std
    out["bb_lower"] = out["bb_mid"] - 2.0 * bb_std
    bb_range = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_width"] = (bb_range / out["bb_mid"].replace(0.0, np.nan)).fillna(0.0)
    out["bb_pct_b"] = ((close - out["bb_lower"]) / bb_range).fillna(0.5).clip(-0.5, 1.5)

    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean()
    out["atr_pct"] = (out["atr_14"] / close).fillna(0.02).clip(lower=0.001, upper=0.25)

    out["volatility_20d"] = (
        out["log_return"].rolling(20, min_periods=5).std() * np.sqrt(252.0)
    ).fillna(0.20)
    # Causal RiskMetrics EWMA daily volatility (lambda=0.94 -> alpha=0.06)
    out["ewma_vol_daily"] = (
        out["log_return"].ewm(alpha=0.06, min_periods=5, adjust=False).std()
        .bfill()
        .fillna(0.015)
        .clip(lower=0.003, upper=0.15)
    )

    # 52-week drawdown, range position, and ATR-normalized EMA-50 z-score
    roll_hi_252 = close.rolling(252, min_periods=20).max()
    roll_lo_252 = close.rolling(252, min_periods=20).min()
    out["dd_52w"] = ((close / roll_hi_252.replace(0.0, np.nan)) - 1.0).fillna(0.0).clip(-0.9, 0.0)
    rng_252 = (roll_hi_252 - roll_lo_252).replace(0.0, np.nan)
    out["pos_52w"] = ((close - roll_lo_252) / rng_252).fillna(0.5).clip(0.0, 1.0)
    out["z_ema50"] = (
        (close - out["ema_50"]) / (out["atr_14"] * 3.0).replace(0.0, np.nan)
    ).fillna(0.0).clip(-5.0, 5.0)

    # On-Balance Volume (OBV)
    direction = np.sign(close.diff().fillna(0.0))
    out["obv"] = (direction * vol).cumsum()

    # Chaikin Money Flow (CMF-20)
    hl_range = (high - low).replace(0.0, np.nan)
    mf_multiplier = (((close - low) - (high - close)) / hl_range).fillna(0.0)
    mf_volume = mf_multiplier * vol
    vol_sum_20 = vol.rolling(20, min_periods=1).sum().replace(0.0, np.nan)
    out["cmf_20"] = (mf_volume.rolling(20, min_periods=1).sum() / vol_sum_20).fillna(0.0).clip(-1.0, 1.0)

    out["vol_sma_20"] = vol.rolling(20, min_periods=1).mean()
    vol_std_20 = vol.rolling(20, min_periods=2).std().replace(0.0, np.nan)
    out["vol_zscore"] = ((vol - out["vol_sma_20"]) / vol_std_20).fillna(0.0).clip(-5.0, 8.0)

    return out


def _cluster_levels(levels: list[float], tolerance: float) -> list[float]:
    if not levels:
        return []
    sorted_vals = sorted(levels)
    clusters: list[list[float]] = [[sorted_vals[0]]]
    for val in sorted_vals[1:]:
        if abs(val - clusters[-1][-1]) <= tolerance:
            clusters[-1].append(val)
        else:
            clusters.append([val])
    # Rank by touch count, then average price
    weighted = [(len(c), float(np.mean(c))) for c in clusters]
    weighted.sort(key=lambda x: (-x[0], x[1]))
    return [p for _, p in weighted]


def detect_support_resistance(df: pd.DataFrame, lookback: int = 120) -> dict[str, Any]:
    """Detect clustered swing highs/lows and classic pivots, guaranteeing non-empty S/R levels."""
    feat = df if "atr_14" in df.columns else compute_technical_indicators(df)
    window = feat.tail(min(len(feat), max(30, lookback))).copy()

    current_price = float(window["Close"].iloc[-1])
    atr = float(window["atr_14"].iloc[-1])
    if np.isnan(atr) or atr <= 0:
        atr = current_price * 0.02
    tol = max(atr * 1.15, current_price * 0.012)

    highs = window["High"].to_numpy(dtype=float)
    lows = window["Low"].to_numpy(dtype=float)

    swing_highs: list[float] = []
    swing_lows: list[float] = []
    span = 2  # 5-bar fractal
    for i in range(span, len(window) - span):
        if highs[i] == np.max(highs[i - span : i + span + 1]):
            swing_highs.append(float(highs[i]))
        if lows[i] == np.min(lows[i - span : i + span + 1]):
            swing_lows.append(float(lows[i]))

    # Classic pivot from recent 20-day range
    recent_20 = window.tail(min(20, len(window)))
    p_h = float(recent_20["High"].max())
    p_l = float(recent_20["Low"].min())
    p_c = float(recent_20["Close"].iloc[-1])
    pivot = (p_h + p_l + p_c) / 3.0
    r1 = 2.0 * pivot - p_l
    r2 = pivot + (p_h - p_l)
    s1 = 2.0 * pivot - p_h
    s2 = pivot - (p_h - p_l)

    clustered_h = _cluster_levels(swing_highs + [p_h, r1, r2], tol)
    clustered_l = _cluster_levels(swing_lows + [p_l, s1, s2], tol)

    supports = sorted(
        [lvl for lvl in clustered_l if lvl < current_price * 0.995],
        reverse=True,
    )
    resistances = sorted(
        [lvl for lvl in clustered_h if lvl > current_price * 1.005]
    )

    # Fallback guarantees for ATH / ATL edge cases
    if len(supports) < 2:
        fallbacks = [
            float(window["ema_20"].iloc[-1]),
            float(window["ema_50"].iloc[-1]),
            current_price - 1.8 * atr,
            current_price - 3.5 * atr,
        ]
        for fb in sorted(fallbacks, reverse=True):
            if fb > 0 and fb < current_price * 0.995 and all(abs(fb - s) > tol * 0.5 for s in supports):
                supports.append(float(fb))
            if len(supports) >= 2:
                break

    if len(resistances) < 2:
        fallbacks = [
            float(window["bb_upper"].iloc[-1]),
            current_price + 1.8 * atr,
            current_price + 3.5 * atr,
        ]
        for fb in sorted(fallbacks):
            if fb > current_price * 1.005 and all(abs(fb - r) > tol * 0.5 for r in resistances):
                resistances.append(float(fb))
            if len(resistances) >= 2:
                break

    supports = sorted(supports[:2], reverse=True)
    resistances = sorted(resistances[:2])

    return {
        "current_price": current_price,
        "pivot": float(pivot),
        "atr_14": float(atr),
        "supports": [round(float(x), 4) for x in supports],
        "resistances": [round(float(x), 4) for x in resistances],
        "nearest_support": float(supports[0]) if supports else current_price * 0.95,
        "nearest_resistance": float(resistances[0]) if resistances else current_price * 1.05,
    }


def analyze_volume_and_flow(feat_df: pd.DataFrame) -> dict[str, Any]:
    """Detect accumulation/distribution, volume anomalies, and bearish false-breakout divergences."""
    df = feat_df if "cmf_20" in feat_df.columns else compute_technical_indicators(feat_df)
    recent = df.tail(min(20, len(df)))
    tail_10 = df.tail(min(10, len(df)))

    has_volume = float(recent["Volume"].sum()) > 0
    if not has_volume:
        return {
            "has_volume": False,
            "status": "Volume Tidak Tersedia",
            "badge_color": "gray",
            "cmf_20": 0.0,
            "obv_trend": "Netral",
            "up_down_vol_ratio": 1.0,
            "latest_vol_zscore": 0.0,
            "spike_dates": [],
            "divergence_flag": False,
            "explanation": "Data volume transaksi tidak tersedia untuk instrumen/indeks ini.",
        }

    cmf_20 = float(df["cmf_20"].iloc[-1])
    vol_z = float(df["vol_zscore"].iloc[-1])

    # OBV vs Price slope over last 20 days
    obv_vals = recent["obv"].to_numpy(dtype=float)
    px_vals = recent["Close"].to_numpy(dtype=float)
    x = np.arange(len(recent), dtype=float)
    obv_slope = float(np.polyfit(x, obv_vals, 1)[0]) if len(recent) >= 5 else 0.0
    px_slope = float(np.polyfit(x, px_vals, 1)[0]) if len(recent) >= 5 else 0.0
    px_ret_10d = float(tail_10["Close"].iloc[-1] / tail_10["Close"].iloc[0] - 1.0) if len(tail_10) >= 2 else 0.0

    obv_trend = "Naik (Akumulasi)" if obv_slope > 0 else ("Turun (Distribusi)" if obv_slope < 0 else "Datar")

    # Up-day vs down-day volume ratio
    ret_recent = recent["Close"].diff().fillna(0.0)
    up_vol = float(recent.loc[ret_recent > 0, "Volume"].sum())
    dn_vol = float(recent.loc[ret_recent < 0, "Volume"].sum())
    up_down_ratio = up_vol / dn_vol if dn_vol > 0 else (2.0 if up_vol > 0 else 1.0)

    # Anomaly spikes in last 30 days
    tail_30 = df.tail(min(30, len(df)))
    spikes = tail_30[tail_30["vol_zscore"] >= 1.8]
    spike_dates = [d.strftime("%Y-%m-%d") for d in spikes.index[-5:]]

    divergence_flag = bool(px_ret_10d > 0.02 and (cmf_20 < -0.05 or obv_slope < 0))
    bullish_div_flag = bool(px_ret_10d < -0.02 and cmf_20 > 0.08 and obv_slope > 0)

    if divergence_flag:
        status = "Divergensi Bearish (Rawan False Breakout)"
        badge_color = "orange"
        explanation = (
            f"Harga naik {px_ret_10d * 100:+.1f}% dalam 10 hari terakhir, tetapi arus uang "
            f"(CMF-20: {cmf_20:+.2f}) atau OBV justru melemah. Waspadai risiko false breakout / distribusi."
        )
    elif cmf_20 >= 0.10 and obv_slope > 0 and up_down_ratio >= 1.15:
        status = "Akumulasi Kuat"
        badge_color = "green"
        explanation = (
            f"Arus uang positif kuat (CMF-20: {cmf_20:+.2f}), OBV menanjak, dan volume hari naik "
            f"{up_down_ratio:.2f}x lebih besar dari hari turun. Mendukung kelanjutan tren."
        )
    elif cmf_20 >= 0.02 and (obv_slope >= 0 or up_down_ratio >= 1.0):
        status = "Akumulasi Moderat"
        badge_color = "blue"
        explanation = (
            f"Indikasi minat beli sehat (CMF-20: {cmf_20:+.2f}, rasio volume naik/turun {up_down_ratio:.2f}x)."
        )
    elif bullish_div_flag:
        status = "Divergensi Bullish (Potensi Akumulasi)"
        badge_color = "blue"
        explanation = (
            f"Harga terkoreksi {px_ret_10d * 100:+.1f}% tetapi CMF-20 ({cmf_20:+.2f}) dan OBV menunjukkan "
            "penampungan volume. Pantau konfirmasi pantulan di area support."
        )
    elif cmf_20 <= -0.08 or (obv_slope < 0 and up_down_ratio < 0.85):
        status = "Distribusi / Tekanan Jual"
        badge_color = "red"
        explanation = (
            f"Tekanan jual mendominasi (CMF-20: {cmf_20:+.2f}, rasio volume naik/turun {up_down_ratio:.2f}x). "
            "Sebaiknya tunggu pelemahan tekanan jual sebelum entry."
        )
    else:
        status = "Netral / Seimbang"
        badge_color = "gray"
        explanation = (
            f"Kekuatan beli dan jual relatif berimbang (CMF-20: {cmf_20:+.2f}, rasio volume {up_down_ratio:.2f}x)."
        )

    if vol_z >= 2.0:
        explanation += f" Terdeteksi lonjakan volume anomali hari terakhir (Z-Score: {vol_z:+.2f})."

    return {
        "has_volume": True,
        "status": status,
        "badge_color": badge_color,
        "cmf_20": round(cmf_20, 4),
        "obv_trend": obv_trend,
        "up_down_vol_ratio": round(up_down_ratio, 2),
        "latest_vol_zscore": round(vol_z, 2),
        "px_slope_positive": bool(px_slope >= 0),
        "spike_dates": spike_dates,
        "divergence_flag": divergence_flag,
        "explanation": explanation,
    }


def compute_hurst_regime(close: pd.Series) -> dict[str, Any]:
    """Estimate Hurst exponent via multi-lag diffusion slope + Lo-MacKinlay VR(10) regime."""
    clean = close.astype(float).dropna()
    tail = clean.tail(min(len(clean), 252))
    if len(tail) < 50:
        return {
            "hurst": 0.50,
            "variance_ratio_10": 1.00,
            "regime": "Campuran / Random-Walk",
            "badge_color": "blue",
            "summary": "Data terlalu singkat untuk estimasi Hurst; bobot tren & mean-reversion diseimbangkan.",
        }

    log_p = np.log(tail.clip(lower=1e-9).to_numpy(dtype=float))
    lags = [2, 4, 8, 16, 32]
    valid_lags: list[float] = []
    stds: list[float] = []
    for lag in lags:
        if lag < len(log_p) // 2:
            diffs = log_p[lag:] - log_p[:-lag]
            s = float(np.std(diffs))
            if np.isfinite(s) and s > 1e-10:
                valid_lags.append(float(lag))
                stds.append(s)

    if len(valid_lags) >= 3:
        slope, _ = np.polyfit(np.log(valid_lags), np.log(stds), 1)
        hurst = float(np.clip(slope, 0.15, 0.85))
    else:
        hurst = 0.50

    r1 = np.diff(log_p)
    r10 = log_p[10:] - log_p[:-10]
    var_1 = float(np.var(r1)) if len(r1) > 10 else 0.0
    var_10 = float(np.var(r10)) if len(r10) > 10 else 0.0
    vr10 = float(np.clip(var_10 / max(10.0 * var_1, 1e-12), 0.2, 2.5)) if var_1 > 1e-12 else 1.0

    hurst = round(hurst, 2)
    vr10 = round(vr10, 2)

    if hurst >= 0.54 and vr10 >= 1.04:
        regime = "Trending"
        badge_color = "green"
        summary = (
            f"Hurst {hurst:.2f} & VR(10) {vr10:.2f} mengindikasikan persistensi tren kuat. "
            "Ensemble memberi prioritas ekstra pada model trend/momentum (Damped ETS & LightGBM)."
        )
    elif hurst <= 0.46 or vr10 <= 0.92:
        regime = "Mean-Reverting"
        badge_color = "violet"
        summary = (
            f"Hurst {hurst:.2f} & VR(10) {vr10:.2f} mengindikasikan karakter ayunan/mean-reversion. "
            "Ensemble menaikkan bobot Multi-Factor Ridge & LightGBM serta meredam model tren linier."
        )
    else:
        regime = "Campuran / Random-Walk"
        badge_color = "blue"
        summary = (
            f"Hurst {hurst:.2f} & VR(10) {vr10:.2f} berada di zona seimbang antara tren dan mean-reversion."
        )

    return {
        "hurst": hurst,
        "variance_ratio_10": vr10,
        "regime": regime,
        "badge_color": badge_color,
        "summary": summary,
    }


def build_ml_feature_frame(
    feat_df: pd.DataFrame,
    macro_df: pd.DataFrame | None = None,
    is_idx: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Create strictly causal ML features at timestamp t (technical + exogenous cross-asset)."""
    df = feat_df if "ewma_vol_daily" in feat_df.columns else compute_technical_indicators(feat_df)
    close = df["Close"].astype(float)
    lr = df["log_return"].fillna(0.0)

    out = pd.DataFrame(index=df.index)
    for lag in (1, 2, 3, 5, 10, 20):
        out[f"ret_lag_{lag}"] = close.pct_change(lag).fillna(0.0).clip(-0.5, 0.5)

    out["lr_std_5"] = lr.rolling(5, min_periods=2).std().fillna(0.015)
    out["lr_std_20"] = lr.rolling(20, min_periods=5).std().fillna(0.015)
    out["ewma_vol_daily"] = df["ewma_vol_daily"].fillna(0.015)
    out["dist_ema20"] = ((close / df["ema_20"].replace(0.0, np.nan)) - 1.0).fillna(0.0).clip(-0.5, 0.5)
    out["dist_ema50"] = ((close / df["ema_50"].replace(0.0, np.nan)) - 1.0).fillna(0.0).clip(-0.6, 0.6)
    out["z_ema50"] = df["z_ema50"].fillna(0.0)
    out["dd_52w"] = df["dd_52w"].fillna(0.0)
    out["pos_52w"] = df["pos_52w"].fillna(0.5)
    out["rsi_14"] = (df["rsi_14"] - 50.0) / 50.0
    out["macd_hist_norm"] = (df["macd_hist"] / close.replace(0.0, np.nan)).fillna(0.0).clip(-0.1, 0.1)
    out["bb_pct_b"] = df["bb_pct_b"].fillna(0.5)
    out["bb_width"] = df["bb_width"].fillna(0.05)
    out["atr_pct"] = df["atr_pct"].fillna(0.02)
    out["volatility_20d"] = df["volatility_20d"].fillna(0.20)
    out["cmf_20"] = df["cmf_20"].fillna(0.0)
    out["vol_zscore"] = df["vol_zscore"].fillna(0.0)

    # Strictly causal exogenous benchmark & macro features (forward-filled only, never backfilled from future)
    bench_sym = "^JKSE" if is_idx else "^GSPC"
    exog_cols = [
        "bench_ret_5d",
        "bench_ret_20d",
        "rel_strength_5d",
        "rel_strength_20d",
        "bench_vol_ratio",
        "fx_ret_20d",
        "gold_ret_20d",
        "oil_ret_20d",
    ]
    for col in exog_cols:
        out[col] = 0.0

    if macro_df is not None and not macro_df.empty:
        aligned = macro_df.copy()
        aligned.index = pd.to_datetime(aligned.index).normalize()
        aligned = aligned[~aligned.index.duplicated(keep="last")].sort_index()
        aligned = aligned.reindex(df.index, method="ffill")

        if bench_sym in aligned.columns:
            b = aligned[bench_sym].astype(float)
            b_r5 = b.pct_change(5, fill_method=None).fillna(0.0).clip(-0.3, 0.3)
            b_r20 = b.pct_change(20, fill_method=None).fillna(0.0).clip(-0.4, 0.4)
            b_lr = np.log(b / b.shift(1)).replace([np.inf, -np.inf], np.nan)
            b_v20 = b_lr.rolling(20, min_periods=5).std()
            b_v120 = b_lr.rolling(120, min_periods=20).std().replace(0.0, np.nan)
            out["bench_ret_5d"] = b_r5
            out["bench_ret_20d"] = b_r20
            out["rel_strength_5d"] = (out["ret_lag_5"] - b_r5).clip(-0.4, 0.4)
            out["rel_strength_20d"] = (out["ret_lag_20"] - b_r20).clip(-0.5, 0.5)
            out["bench_vol_ratio"] = ((b_v20 / b_v120) - 1.0).fillna(0.0).clip(-1.0, 2.5)

        for sym, target_col in (("USDIDR=X", "fx_ret_20d"), ("GC=F", "gold_ret_20d"), ("CL=F", "oil_ret_20d")):
            if sym in aligned.columns:
                s = aligned[sym].astype(float)
                out[target_col] = s.pct_change(20, fill_method=None).fillna(0.0).clip(-0.4, 0.4)

    cols = list(out.columns)
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0), cols


def calendar_fourier_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic calendar & Fourier harmonic seasonal features for given dates."""
    idx = pd.DatetimeIndex(dates)
    dow = idx.dayofweek.to_numpy(dtype=float)
    dom = idx.day.to_numpy(dtype=float)
    doy = idx.dayofyear.to_numpy(dtype=float)

    data: dict[str, np.ndarray] = {
        "dow_sin1": np.sin(2.0 * np.pi * dow / 5.0),
        "dow_cos1": np.cos(2.0 * np.pi * dow / 5.0),
        "dom_sin1": np.sin(2.0 * np.pi * dom / 30.4375),
        "dom_cos1": np.cos(2.0 * np.pi * dom / 30.4375),
    }
    for k in (1, 2, 3):
        data[f"doy_sin{k}"] = np.sin(2.0 * np.pi * k * doy / 365.25)
        data[f"doy_cos{k}"] = np.cos(2.0 * np.pi * k * doy / 365.25)

    return pd.DataFrame(data, index=idx)
