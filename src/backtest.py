"""Strict chronological multi-regime walk-forward backtest with causal conformal calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.base import ForecastResult, ModelMetrics
from src.models.baseline import DriftBaselineModel
from src.models.ensemble import (
    apply_conformal_calibration,
    build_adaptive_ensemble,
    compute_adaptive_weights,
    compute_conformal_scale,
)
from src.models.factor_ridge import FactorRidgeModel
from src.models.ml_lgbm import LightGBMQuantileModel
from src.models.statistical import SeasonalHarmonicModel, StatisticalTrendModel


def _score_predictions(
    actual_prices: np.ndarray,
    pred_prices: np.ndarray,
    lo_prices: np.ndarray,
    hi_prices: np.ndarray,
    anchor_prices: np.ndarray,
) -> dict[str, float]:
    actual = np.asarray(actual_prices, dtype=float)
    pred = np.asarray(pred_prices, dtype=float)
    lo = np.asarray(lo_prices, dtype=float)
    hi = np.asarray(hi_prices, dtype=float)
    anchor = np.asarray(anchor_prices, dtype=float)

    err = pred - actual
    mape = float(np.mean(np.abs(err) / np.maximum(actual, 1e-6)) * 100.0)
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))

    actual_dir = np.sign(actual - anchor)
    pred_dir = np.sign(pred - anchor)
    dir_hits = np.where(actual_dir == 0, 0.5, (actual_dir == pred_dir).astype(float))
    dir_acc = float(np.mean(dir_hits) * 100.0)

    inside = (actual >= lo) & (actual <= hi)
    cov_80 = float(np.mean(inside) * 100.0)
    return {
        "mape": mape,
        "rmse": rmse,
        "mae": mae,
        "directional_accuracy": dir_acc,
        "coverage_80": cov_80,
    }


def _build_fold_cutoffs(n_rows: int, horizon: int, n_folds: int | None = None) -> list[int]:
    """Build 6-7 chronological cutoffs spanning diverse market regimes across the evaluation window."""
    target_folds = n_folds if n_folds is not None else (7 if n_rows >= 600 else 6)
    min_train = max(90, min(160, n_rows // 3))
    max_cutoff = n_rows - horizon
    if max_cutoff <= min_train:
        return [max(45, n_rows - horizon)] if n_rows > horizon + 45 else []

    available_span = max_cutoff - min_train
    ideal_step = available_span // max(1, target_folds - 1) if target_folds > 1 else horizon
    # Aim for non-overlapping or wide-spaced folds capped at 65 trading days (~3 months apart)
    step = max(7, min(max(horizon, ideal_step), 65))

    cutoffs: list[int] = []
    c = max_cutoff
    while c >= min_train and len(cutoffs) < target_folds:
        cutoffs.append(int(c))
        c -= step

    # If step was too large to yield at least 4 folds, tighten step evenly across available_span
    if len(cutoffs) < min(4, target_folds) and available_span >= 24:
        n_actual = min(target_folds, max(2, available_span // max(6, horizon // 2)))
        cutoffs = [int(round(x)) for x in np.linspace(min_train, max_cutoff, n_actual)]
        cutoffs = sorted(set(cutoffs))
    else:
        cutoffs.sort()
    return cutoffs


def run_walk_forward_backtest(
    df: pd.DataFrame,
    horizon: int,
    is_seasonal: bool,
    seasonality_label: str = "Lemah",
    hurst_regime: str = "Campuran / Random-Walk",
    macro_df: pd.DataFrame | None = None,
    is_idx: bool = True,
    n_folds: int | None = None,
) -> dict[str, Any]:
    """Run multi-regime walk-forward backtest across 5 models + causal conformal calibrated ensemble."""
    clean = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).sort_index()
    n_rows = len(clean)
    cutoffs = _build_fold_cutoffs(n_rows, horizon, n_folds=n_folds)

    base_model = DriftBaselineModel()
    stat_model = StatisticalTrendModel()
    seasonal_model = SeasonalHarmonicModel()
    ridge_model = FactorRidgeModel()
    lgbm_model = LightGBMQuantileModel(use_seasonal_features=is_seasonal)

    models = [base_model, stat_model, seasonal_model, ridge_model, lgbm_model]
    model_names = [m.name for m in models]

    per_model_actuals: dict[str, list[float]] = {name: [] for name in model_names}
    per_model_preds: dict[str, list[float]] = {name: [] for name in model_names}
    per_model_lo: dict[str, list[float]] = {name: [] for name in model_names}
    per_model_hi: dict[str, list[float]] = {name: [] for name in model_names}
    per_model_anchors: dict[str, list[float]] = {name: [] for name in model_names}

    ens_name = "Adaptive Ensemble (Quant)"
    per_model_actuals[ens_name] = []
    per_model_preds[ens_name] = []
    per_model_lo[ens_name] = []
    per_model_hi[ens_name] = []
    per_model_anchors[ens_name] = []

    # Raw (pre-conformal) ensemble history for strictly causal conformal quantile calculation
    raw_ens_actuals: list[float] = []
    raw_ens_preds: list[float] = []
    raw_ens_lo: list[float] = []
    raw_ens_hi: list[float] = []

    fold_trajectories: list[dict[str, Any]] = []
    fold_dir_accuracies: list[float] = []
    fold_mapes: list[float] = []
    running_mape: dict[str, list[float]] = {name: [] for name in model_names}
    running_dir: dict[str, list[float]] = {name: [] for name in model_names}

    for fold_idx, cutoff in enumerate(cutoffs, start=1):
        train_df = clean.iloc[:cutoff]
        test_df = clean.iloc[cutoff : cutoff + horizon]
        actual_dates = pd.DatetimeIndex(test_df.index)
        actual_close = test_df["Close"].to_numpy(dtype=float)
        anchor_price = float(train_df["Close"].iloc[-1])
        anchors = np.full(len(actual_close), anchor_price, dtype=float)

        # Slice macro_df strictly <= last train date to guarantee zero exogenous lookahead leakage
        train_macro = None
        if macro_df is not None and not macro_df.empty:
            train_macro = macro_df.loc[: train_df.index[-1]]

        fold_results: dict[str, ForecastResult] = {}
        for model in models:
            if isinstance(model, (LightGBMQuantileModel, FactorRidgeModel)):
                res = model.fit_predict(
                    train_df,
                    horizon=len(test_df),
                    future_dates=actual_dates,
                    macro_df=train_macro,
                    is_idx=is_idx,
                )
            else:
                res = model.fit_predict(train_df, horizon=len(test_df), future_dates=actual_dates)
            fold_results[model.name] = res
            per_model_actuals[model.name].extend(actual_close.tolist())
            per_model_preds[model.name].extend(res.predicted.tolist())
            per_model_lo[model.name].extend(res.lower_80.tolist())
            per_model_hi[model.name].extend(res.upper_80.tolist())
            per_model_anchors[model.name].extend(anchors.tolist())

        # Ensemble weights use ONLY prior folds (leak-free)
        if fold_idx == 1:
            prior_weights = {
                name: (0.0 if ("Seasonal (Fourier" in name and not is_seasonal) else 1.0)
                for name in model_names
            }
            p_sum = sum(prior_weights.values()) or 1.0
            prior_weights = {k: v / p_sum for k, v in prior_weights.items()}
        else:
            prior_metrics = [
                ModelMetrics(
                    model_name=name,
                    mape=float(np.mean(running_mape[name])),
                    rmse=0.0,
                    mae=0.0,
                    directional_accuracy=float(np.mean(running_dir[name])),
                    coverage_80=0.0,
                    skill_vs_baseline=0.0,
                    folds=fold_idx - 1,
                )
                for name in model_names
            ]
            prior_base_mape = float(np.mean(running_mape[base_model.name]))
            prior_weights = compute_adaptive_weights(
                prior_metrics,
                is_seasonal=is_seasonal,
                seasonality_label=seasonality_label,
                hurst_regime=hurst_regime,
                baseline_mape=prior_base_mape,
            )

        raw_ens_res = build_adaptive_ensemble(fold_results, prior_weights, last_price=anchor_price)
        # Apply causal conformal scale learned from strictly earlier folds
        causal_q = (
            compute_conformal_scale(raw_ens_actuals, raw_ens_preds, raw_ens_lo, raw_ens_hi)
            if len(raw_ens_actuals) >= 10
            else 1.0
        )
        ens_res = apply_conformal_calibration(raw_ens_res, causal_q)

        # Record raw ensemble errors AFTER making this fold's prediction
        raw_ens_actuals.extend(actual_close.tolist())
        raw_ens_preds.extend(raw_ens_res.predicted.tolist())
        raw_ens_lo.extend(raw_ens_res.lower_80.tolist())
        raw_ens_hi.extend(raw_ens_res.upper_80.tolist())

        per_model_actuals[ens_name].extend(actual_close.tolist())
        per_model_preds[ens_name].extend(ens_res.predicted.tolist())
        per_model_lo[ens_name].extend(ens_res.lower_80.tolist())
        per_model_hi[ens_name].extend(ens_res.upper_80.tolist())
        per_model_anchors[ens_name].extend(anchors.tolist())

        fold_ens_sc = _score_predictions(
            actual_close, ens_res.predicted, ens_res.lower_80, ens_res.upper_80, anchors
        )
        fold_dir_accuracies.append(round(fold_ens_sc["directional_accuracy"], 1))
        fold_mapes.append(round(fold_ens_sc["mape"], 2))

        for name in model_names:
            sc = _score_predictions(
                actual_close,
                fold_results[name].predicted,
                fold_results[name].lower_80,
                fold_results[name].upper_80,
                anchors,
            )
            running_mape[name].append(sc["mape"])
            running_dir[name].append(sc["directional_accuracy"])

        fold_trajectories.append(
            {
                "fold": fold_idx,
                "cutoff_date": train_df.index[-1],
                "dates": actual_dates,
                "actual": actual_close,
                "ensemble_pred": ens_res.predicted,
                "ensemble_lo": ens_res.lower_80,
                "ensemble_hi": ens_res.upper_80,
                "lgbm_pred": fold_results[lgbm_model.name].predicted,
                "ridge_pred": fold_results[ridge_model.name].predicted,
                "stat_pred": fold_results[stat_model.name].predicted,
                "seasonal_pred": fold_results[seasonal_model.name].predicted,
            }
        )

    # Aggregate final metrics across all folds
    raw_metrics: dict[str, dict[str, float]] = {}
    for name in model_names + [ens_name]:
        if per_model_actuals[name]:
            raw_metrics[name] = _score_predictions(
                np.array(per_model_actuals[name]),
                np.array(per_model_preds[name]),
                np.array(per_model_lo[name]),
                np.array(per_model_hi[name]),
                np.array(per_model_anchors[name]),
            )

    baseline_mape = raw_metrics.get(base_model.name, {}).get("mape", 1.0)
    if baseline_mape <= 1e-6:
        baseline_mape = 1.0

    individual_metrics: list[ModelMetrics] = []
    for name in model_names:
        sc = raw_metrics[name]
        skill = float((1.0 - sc["mape"] / baseline_mape) * 100.0)
        individual_metrics.append(
            ModelMetrics(
                model_name=name,
                mape=round(sc["mape"], 2),
                rmse=round(sc["rmse"], 2),
                mae=round(sc["mae"], 2),
                directional_accuracy=round(sc["directional_accuracy"], 1),
                coverage_80=round(sc["coverage_80"], 1),
                skill_vs_baseline=round(skill, 1),
                folds=len(cutoffs),
            )
        )

    final_weights = compute_adaptive_weights(
        individual_metrics,
        is_seasonal=is_seasonal,
        seasonality_label=seasonality_label,
        hurst_regime=hurst_regime,
        baseline_mape=baseline_mape,
    )
    for m in individual_metrics:
        m.weight = round(final_weights.get(m.model_name, 0.0) * 100.0, 1)

    final_conformal_scale = compute_conformal_scale(
        raw_ens_actuals, raw_ens_preds, raw_ens_lo, raw_ens_hi
    )

    ens_sc = raw_metrics[ens_name]
    ens_skill = float((1.0 - ens_sc["mape"] / baseline_mape) * 100.0)
    ens_metric = ModelMetrics(
        model_name=ens_name,
        mape=round(ens_sc["mape"], 2),
        rmse=round(ens_sc["rmse"], 2),
        mae=round(ens_sc["mae"], 2),
        directional_accuracy=round(ens_sc["directional_accuracy"], 1),
        coverage_80=round(ens_sc["coverage_80"], 1),
        skill_vs_baseline=round(ens_skill, 1),
        folds=len(cutoffs),
        weight=100.0,
    )

    all_metrics = [ens_metric] + sorted(individual_metrics, key=lambda x: x.mape)
    best_individual = min(individual_metrics, key=lambda x: x.mape)

    leaderboard_df = pd.DataFrame(
        [
            {
                "Model": m.model_name,
                "MAPE (%)": m.mape,
                "RMSE": m.rmse,
                "MAE": m.mae,
                "Akurasi Arah (%)": m.directional_accuracy,
                "Coverage 80% (%)": m.coverage_80,
                "Skill vs Baseline (%)": m.skill_vs_baseline,
                "Bobot Ensemble (%)": m.weight,
                "Folds": m.folds,
            }
            for m in all_metrics
        ]
    )

    return {
        "metrics": all_metrics,
        "ensemble_metrics": ens_metric,
        "best_individual": best_individual,
        "weights": final_weights,
        "conformal_scale": final_conformal_scale,
        "fold_dir_accuracies": fold_dir_accuracies,
        "fold_mapes": fold_mapes,
        "leaderboard": leaderboard_df,
        "fold_trajectories": fold_trajectories,
        "n_folds": len(cutoffs),
    }
