"""Cached end-to-end analysis pipeline shared across all Streamlit pages."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.backtest import run_walk_forward_backtest
from src.data_loader import (
    fetch_company_fundamentals,
    fetch_price_history,
    is_idx_ticker,
    normalize_ticker,
)
from src.decision_engine import generate_decision_and_scenarios
from src.features import (
    analyze_volume_and_flow,
    compute_hurst_regime,
    compute_technical_indicators,
    detect_support_resistance,
)
from src.macro_analysis import analyze_macro_and_correlations, get_macro_closes
from src.models.baseline import DriftBaselineModel
from src.models.ensemble import (
    apply_conformal_calibration,
    apply_news_sentiment_overlay,
    build_adaptive_ensemble,
)
from src.models.factor_ridge import FactorRidgeModel
from src.models.ml_lgbm import LightGBMQuantileModel
from src.models.statistical import SeasonalHarmonicModel, StatisticalTrendModel
from src.news_sentiment import fetch_and_score_news
from src.seasonality import analyze_seasonality


@st.cache_data(ttl="15m", max_entries=24, show_spinner=False)
def run_full_analysis(
    raw_ticker: str,
    market_mode: str = "Auto",
    period: str = "2y",
    horizon: int = 30,
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """Run full data, Hurst regime, seasonality, 5-model backtest, conformal CI, news & decision pipeline."""
    normalized = normalize_ticker(raw_ticker, market_mode=market_mode)
    ticker, price_df = fetch_price_history(normalized, period=period)
    is_idx = is_idx_ticker(ticker)

    feat_df = compute_technical_indicators(price_df)
    sr_info = detect_support_resistance(feat_df)
    flow_info = analyze_volume_and_flow(feat_df)
    seasonality = analyze_seasonality(price_df)
    hurst_info = compute_hurst_regime(price_df["Close"])

    macro_closes = get_macro_closes()
    macro_info = analyze_macro_and_correlations(ticker, price_df, macro_df_override=macro_closes)

    usdidr_rate = 16200.0
    if not macro_closes.empty and "USDIDR=X" in macro_closes.columns:
        fx_series = macro_closes["USDIDR=X"].dropna()
        if not fx_series.empty:
            val_fx = float(fx_series.iloc[-1])
            if 10000.0 <= val_fx <= 25000.0:
                usdidr_rate = val_fx

    # Walk-forward backtest across 6-7 multi-regime folds with exogenous features & conformal calibration
    backtest_info = run_walk_forward_backtest(
        price_df,
        horizon=horizon,
        is_seasonal=bool(seasonality["is_seasonal"]),
        seasonality_label=str(seasonality["label"]),
        hurst_regime=str(hurst_info["regime"]),
        macro_df=macro_closes,
        is_idx=is_idx,
    )

    # Fit final 5 models on full history
    base_m = DriftBaselineModel()
    stat_m = StatisticalTrendModel()
    seas_m = SeasonalHarmonicModel()
    ridge_m = FactorRidgeModel()
    lgbm_m = LightGBMQuantileModel(use_seasonal_features=bool(seasonality["is_seasonal"]))

    model_results = {
        base_m.name: base_m.fit_predict(price_df, horizon=horizon),
        stat_m.name: stat_m.fit_predict(price_df, horizon=horizon),
        seas_m.name: seas_m.fit_predict(price_df, horizon=horizon),
        ridge_m.name: ridge_m.fit_predict(price_df, horizon=horizon, macro_df=macro_closes, is_idx=is_idx),
        lgbm_m.name: lgbm_m.fit_predict(price_df, horizon=horizon, macro_df=macro_closes, is_idx=is_idx),
    }
    last_price = float(price_df["Close"].iloc[-1])

    raw_ensemble_fc = build_adaptive_ensemble(
        model_results=model_results,
        weights=backtest_info["weights"],
        last_price=last_price,
    )
    ensemble_fc = apply_conformal_calibration(
        raw_ensemble_fc,
        conformal_scale=float(backtest_info.get("conformal_scale", 1.0)),
    )

    fundamentals = fetch_company_fundamentals(ticker)
    sentiment_info = fetch_and_score_news(
        ticker=ticker,
        company_name=fundamentals["company_name"],
        gemini_api_key=gemini_api_key,
    )

    atr_pct_last = float(feat_df["atr_pct"].iloc[-1])
    sentiment_fc = apply_news_sentiment_overlay(ensemble_fc, sentiment_info, atr_pct=atr_pct_last)

    target_fc = sentiment_fc if sentiment_fc.metadata.get("applied") else ensemble_fc
    decision = generate_decision_and_scenarios(
        feat_df=feat_df,
        sr_info=sr_info,
        flow_info=flow_info,
        seasonality=seasonality,
        backtest_info=backtest_info,
        target_forecast=target_fc,
        sentiment_info=sentiment_info,
        fundamentals=fundamentals,
        macro_info=macro_info,
    )

    return {
        "ticker": ticker,
        "period": period,
        "horizon": horizon,
        "last_price": last_price,
        "last_date": pd.Timestamp(price_df.index[-1]),
        "price_df": price_df,
        "feat_df": feat_df,
        "sr_info": sr_info,
        "flow_info": flow_info,
        "seasonality": seasonality,
        "hurst_info": hurst_info,
        "backtest_info": backtest_info,
        "model_results": model_results,
        "ensemble_fc": ensemble_fc,
        "sentiment_fc": sentiment_fc,
        "target_fc": target_fc,
        "fundamentals": fundamentals,
        "sentiment_info": sentiment_info,
        "macro_info": macro_info,
        "usdidr_rate": usdidr_rate,
        "decision": decision,
    }


def get_active_analysis() -> dict[str, Any]:
    """Load active ticker analysis using sidebar selections stored in session_state."""
    raw_ticker = st.session_state.get("selected_ticker", "BBCA.JK")
    market_mode = st.session_state.get("market_mode", "Auto")
    period = st.session_state.get("hist_period", "2y")
    horizon = int(st.session_state.get("forecast_horizon", 30))
    gemini_key = st.session_state.get("gemini_api_key", "")

    with st.spinner(f"Menganalisis {raw_ticker} (5 model, rezim Hurst, conformal CI, berita & makro)..."):
        try:
            return run_full_analysis(
                raw_ticker=raw_ticker,
                market_mode=market_mode,
                period=period,
                horizon=horizon,
                gemini_api_key=gemini_key,
            )
        except Exception as exc:
            st.error(
                f"Gagal memuat analisis untuk **{raw_ticker}**: {exc}",
                icon=":material/error:",
            )
            st.stop()
            raise


def run_quick_scan_ticker(ticker: str, horizon: int = 20) -> dict[str, Any] | None:
    """Fast scan summary for one ticker in the Watchlist Scanner page."""
    try:
        resolved, price_df = fetch_price_history(ticker, period="2y")
        is_idx = is_idx_ticker(resolved)
        feat_df = compute_technical_indicators(price_df)
        flow_info = analyze_volume_and_flow(feat_df)
        seasonality = analyze_seasonality(price_df)
        macro_closes = get_macro_closes()
        last_price = float(price_df["Close"].iloc[-1])

        lgbm = LightGBMQuantileModel(use_seasonal_features=bool(seasonality["is_seasonal"])).fit_predict(
            price_df, horizon=horizon, macro_df=macro_closes, is_idx=is_idx
        )
        ridge = FactorRidgeModel().fit_predict(
            price_df, horizon=horizon, macro_df=macro_closes, is_idx=is_idx
        )
        stat_fc = StatisticalTrendModel().fit_predict(price_df, horizon=horizon)
        if seasonality["is_seasonal"]:
            seas_fc = SeasonalHarmonicModel().fit_predict(price_df, horizon=horizon)
            target_end = float(
                0.35 * lgbm.predicted[-1]
                + 0.25 * ridge.predicted[-1]
                + 0.20 * stat_fc.predicted[-1]
                + 0.20 * seas_fc.predicted[-1]
            )
        else:
            target_end = float(
                0.40 * lgbm.predicted[-1]
                + 0.35 * ridge.predicted[-1]
                + 0.25 * stat_fc.predicted[-1]
            )

        upside_pct = (target_end / max(last_price, 1e-6) - 1.0) * 100.0
        vol_ann = float(feat_df["volatility_20d"].iloc[-1]) * 100.0
        rsi = float(feat_df["rsi_14"].iloc[-1])
        atr_pct = float(feat_df["atr_pct"].iloc[-1]) * 100.0

        risk_est = min(96.0, max(8.0, vol_ann * 0.95 + atr_pct * 5.2 + 12.0))
        risk_label = "Aman" if risk_est < 38 else ("Moderat" if risk_est < 64 else "Tinggi")

        fundamentals = fetch_company_fundamentals(resolved)
        fm = fundamentals.get("metrics", {})

        if upside_pct >= 3.0 and not flow_info.get("divergence_flag") and rsi < 70:
            verdict = "Layak Swing Buy"
        elif upside_pct >= 1.0 and rsi < 74:
            verdict = "Accumulate"
        elif upside_pct <= -2.0 or flow_info.get("status", "").startswith("Distribusi"):
            verdict = "Rawan Koreksi"
        else:
            verdict = "Wait & See"

        return {
            "Ticker": resolved,
            "Nama": fundamentals["company_name"][:24],
            "Harga": round(last_price, 2),
            "Mata Uang": fundamentals["currency"],
            f"Target {horizon}H": round(target_end, 2),
            "Potensi (%)": round(upside_pct, 2),
            "Risiko": risk_label,
            "RSI-14": round(rsi, 1),
            "Musiman": seasonality["label"],
            "Arus Uang": flow_info["status"].split(" (")[0],
            "P/E": round(fm["trailing_pe"], 1) if fm.get("trailing_pe") else None,
            "PBV": round(fm["pbv"], 2) if fm.get("pbv") else None,
            "Keputusan": verdict,
        }
    except Exception:
        return None
