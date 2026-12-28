"""Adaptive seasonal + Hurst regime weighted ensemble, conformal CI calibration, & news overlay."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models.base import ForecastResult, ModelMetrics, enforce_monotonic_bounds


def compute_adaptive_weights(
    metrics_list: list[ModelMetrics],
    is_seasonal: bool,
    seasonality_label: str = "Lemah",
    hurst_regime: str = "Campuran / Random-Walk",
    baseline_mape: float | None = None,
) -> dict[str, float]:
    """Compute inverse-squared-MAPE weights with seasonal routing, Hurst affinity, & weak-model pruning."""
    if baseline_mape is None:
        for m in metrics_list:
            if "Baseline" in m.model_name:
                baseline_mape = float(m.mape)
                break

    raw_weights: dict[str, float] = {}
    for m in metrics_list:
        name = m.model_name
        if name.startswith("Adaptive Ensemble") or name.startswith("Ensemble"):
            continue
        if "Seasonal (Fourier" in name and not is_seasonal:
            # Automatically mute pure seasonal model when stock shows weak seasonality
            raw_weights[name] = 0.0
            continue

        denom = (max(float(m.mape), 0.1) ** 2.5) + 0.20
        w = 1.0 / denom

        # Evidence-first convex directional accuracy reward (rewards models consistently > 50%)
        dir_ratio = np.clip(float(m.directional_accuracy), 0.0, 100.0) / 100.0
        dir_bonus = 0.65 + 0.70 * (dir_ratio ** 1.4)
        w *= dir_bonus

        # Weak-model pruning: sharply penalize non-baseline models that lose to baseline AND miss direction
        if (
            "Baseline" not in name
            and baseline_mape is not None
            and baseline_mape > 0
            and float(m.mape) > baseline_mape * 1.20
            and float(m.directional_accuracy) < 46.0
        ):
            w *= 0.15

        # Seasonal routing affinity (gentle)
        if "Seasonal" in name and is_seasonal:
            w *= 1.12 if seasonality_label == "Kuat" else 1.04

        # Hurst regime affinity as gentle tie-breaker (never overrides strong out-of-sample evidence)
        if hurst_regime == "Mean-Reverting":
            if "Factor Ridge" in name:
                w *= 1.12
            elif "LightGBM" in name:
                w *= 1.06
            elif "Damped ETS" in name or "Baseline" in name:
                w *= 0.88
        elif hurst_regime == "Trending":
            if "Damped ETS" in name or "LightGBM" in name:
                w *= 1.08

        # Keep baseline as stabilizing anchor only
        if "Baseline" in name:
            w *= 0.45

        raw_weights[name] = float(w)

    total = sum(raw_weights.values())
    if total <= 1e-12:
        active = [k for k in raw_weights if not ("Seasonal (Fourier" in k and not is_seasonal)]
        if not active:
            return {k: 1.0 / max(1, len(raw_weights)) for k in raw_weights}
        return {k: (1.0 / len(active) if k in active else 0.0) for k in raw_weights}

    return {k: float(v / total) for k, v in raw_weights.items()}


def build_adaptive_ensemble(
    model_results: dict[str, ForecastResult],
    weights: dict[str, float],
    last_price: float,
) -> ForecastResult:
    """Blend active forecasting models in log-return space using normalized weights."""
    active_items = [
        (name, res, weights.get(name, 0.0))
        for name, res in model_results.items()
        if weights.get(name, 0.0) > 0
    ]
    if not active_items:
        first = next(iter(model_results.values()))
        return ForecastResult(
            model_name="Adaptive Ensemble (Quant)",
            dates=first.dates,
            predicted=first.predicted.copy(),
            lower_80=first.lower_80.copy(),
            upper_80=first.upper_80.copy(),
            metadata={"weights": weights},
        )

    w_sum = sum(w for _, _, w in active_items)
    dates = active_items[0][1].dates
    horizon = len(dates)

    log_base = np.log(max(last_price, 1e-6))
    blend_pred = np.zeros(horizon, dtype=float)
    blend_lo = np.zeros(horizon, dtype=float)
    blend_hi = np.zeros(horizon, dtype=float)

    for _, res, w in active_items:
        wn = w / w_sum
        blend_pred += wn * (np.log(np.maximum(res.predicted, 1e-6)) - log_base)
        blend_lo += wn * (np.log(np.maximum(res.lower_80, 1e-6)) - log_base)
        blend_hi += wn * (np.log(np.maximum(res.upper_80, 1e-6)) - log_base)

    # Capture cross-model disagreement variance into interval width
    model_spread = np.zeros(horizon, dtype=float)
    for _, res, w in active_items:
        wn = w / w_sum
        diff = (np.log(np.maximum(res.predicted, 1e-6)) - log_base) - blend_pred
        model_spread += wn * (diff**2)
    spread_adj = 0.65 * np.sqrt(model_spread)

    pred, lo, hi = enforce_monotonic_bounds(
        np.exp(log_base + blend_pred),
        np.exp(log_base + blend_lo - spread_adj),
        np.exp(log_base + blend_hi + spread_adj),
    )
    return ForecastResult(
        model_name="Adaptive Ensemble (Quant)",
        dates=dates,
        predicted=pred,
        lower_80=lo,
        upper_80=hi,
        metadata={"weights": {k: round(v, 4) for k, v in weights.items()}},
    )


def compute_conformal_scale(
    actuals: np.ndarray | list[float],
    predicted: np.ndarray | list[float],
    lower_80: np.ndarray | list[float],
    upper_80: np.ndarray | list[float],
    target_coverage: float = 0.80,
) -> float:
    """Compute finite-sample conformal scale factor q_hat from out-of-sample non-conformity scores."""
    y = np.asarray(actuals, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    lo = np.asarray(lower_80, dtype=float)
    hi = np.asarray(upper_80, dtype=float)
    if len(y) < 5:
        return 1.0

    # Relative asymmetric non-conformity score in log-price space
    log_y = np.log(np.maximum(y, 1e-6))
    log_p = np.log(np.maximum(yhat, 1e-6))
    half_lo = np.maximum(log_p - np.log(np.maximum(lo, 1e-6)), 1e-4)
    half_hi = np.maximum(np.log(np.maximum(hi, 1e-6)) - log_p, 1e-4)

    scores = np.maximum(
        np.maximum((log_p - log_y) / half_lo, (log_y - log_p) / half_hi),
        0.0,
    )
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n < 5:
        return 1.0

    q_level = min(0.95, float(np.ceil((n + 1) * target_coverage) / n))
    q_hat = float(np.quantile(scores, q_level))
    if not np.isfinite(q_hat) or q_hat <= 0:
        return 1.0
    return round(float(np.clip(q_hat, 0.72, 1.85)), 3)


def apply_conformal_calibration(
    result: ForecastResult,
    conformal_scale: float,
) -> ForecastResult:
    """Scale lower/upper 80% log-price half-widths by conformal calibration factor."""
    scale = float(np.clip(conformal_scale, 0.72, 1.85))
    log_p = np.log(np.maximum(result.predicted, 1e-6))
    half_lo = np.maximum(log_p - np.log(np.maximum(result.lower_80, 1e-6)), 1e-4)
    half_hi = np.maximum(np.log(np.maximum(result.upper_80, 1e-6)) - log_p, 1e-4)

    pred, lo, hi = enforce_monotonic_bounds(
        result.predicted,
        np.exp(log_p - half_lo * scale),
        np.exp(log_p + half_hi * scale),
    )
    meta = dict(result.metadata)
    meta["conformal_scale"] = round(scale, 3)
    return ForecastResult(
        model_name=result.model_name,
        dates=result.dates,
        predicted=pred,
        lower_80=lo,
        upper_80=hi,
        metadata=meta,
    )


def apply_news_sentiment_overlay(
    ensemble_result: ForecastResult,
    sentiment_summary: dict[str, Any],
    atr_pct: float,
) -> ForecastResult:
    """Apply exponentially decaying short-term sentiment tilt bounded by stock volatility (ATR%)."""
    score = float(np.clip(sentiment_summary.get("aggregate_score", 0.0), -1.0, 1.0))
    confidence = float(np.clip(sentiment_summary.get("confidence", 0.0), 0.0, 1.0))
    n_articles = int(sentiment_summary.get("article_count", 0))

    dates = ensemble_result.dates
    horizon = len(dates)
    steps = np.arange(1, horizon + 1, dtype=float)

    if n_articles == 0 or abs(score) < 0.03:
        return ForecastResult(
            model_name="Ensemble + Sentimen Berita",
            dates=dates,
            predicted=ensemble_result.predicted.copy(),
            lower_80=ensemble_result.lower_80.copy(),
            upper_80=ensemble_result.upper_80.copy(),
            metadata={
                "sentiment_score": score,
                "max_tilt_pct": 0.0,
                "applied": False,
            },
        )

    atr = float(np.clip(atr_pct, 0.008, 0.08))
    daily_effect = score * confidence * atr * 0.28
    cumulative_tilt = np.cumsum(daily_effect * np.exp(-(steps - 1.0) / 6.5))

    max_cap = 1.45 * atr * np.sqrt(np.minimum(steps, 10.0))
    cumulative_tilt = np.clip(cumulative_tilt, -max_cap, max_cap)

    factor = np.exp(cumulative_tilt)
    pred, lo, hi = enforce_monotonic_bounds(
        ensemble_result.predicted * factor,
        ensemble_result.lower_80 * factor,
        ensemble_result.upper_80 * factor,
    )
    return ForecastResult(
        model_name="Ensemble + Sentimen Berita",
        dates=dates,
        predicted=pred,
        lower_80=lo,
        upper_80=hi,
        metadata={
            "sentiment_score": round(score, 3),
            "confidence": round(confidence, 3),
            "max_tilt_pct": round(float((factor[-1] - 1.0) * 100.0), 2),
            "applied": True,
        },
    )
