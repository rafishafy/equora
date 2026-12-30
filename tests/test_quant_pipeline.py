"""Unit tests for Equora backend quantitative, seasonality, decision & equity research modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_walk_forward_backtest
from src.charts import (
    build_candlestick_forecast_option,
    build_feature_importance_chart,
    build_football_field_chart,
    build_ownership_donut_option,
    build_scanner_upside_chart,
)
from src.data_loader import format_currency, normalize_ticker
from src.decision_engine import calculate_position_sizing, generate_decision_and_scenarios
from src.equity_research import (
    build_investment_thesis,
    compute_capm_wacc,
    compute_dupont_analysis,
    extract_financial_trends,
    resolve_reporting_fx_multiplier,
    run_intrinsic_valuation,
)
from src.features import (
    analyze_volume_and_flow,
    build_ml_feature_frame,
    compute_hurst_regime,
    compute_technical_indicators,
    detect_support_resistance,
)
from src.models.baseline import DriftBaselineModel
from src.models.ensemble import (
    apply_conformal_calibration,
    apply_news_sentiment_overlay,
    build_adaptive_ensemble,
    compute_adaptive_weights,
    compute_conformal_scale,
)
from src.models.factor_ridge import FactorRidgeModel
from src.models.ml_lgbm import LightGBMQuantileModel
from src.models.statistical import SeasonalHarmonicModel, StatisticalTrendModel
from src.news_sentiment import score_headline_bilingual
from src.seasonality import analyze_seasonality


def _make_synthetic_ohlcv(
    n_days: int = 560,
    seasonal_amp: float = 0.0,
    seed: int = 42,
    drift: float = 0.0004,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    t = np.arange(n_days, dtype=float)
    doy = dates.dayofyear.to_numpy(dtype=float)

    noise = rng.normal(drift, 0.011 if seasonal_amp == 0 else 0.004, size=n_days)
    log_price = np.log(5000.0) + np.cumsum(noise)
    if seasonal_amp > 0:
        log_price += seasonal_amp * np.sin(2.0 * np.pi * doy / 365.25)
        log_price += (seasonal_amp * 0.45) * np.sin(2.0 * np.pi * t / 21.0)

    close = np.exp(log_price)
    open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n_days))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n_days)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n_days)))
    vol = rng.integers(5_000_000, 25_000_000, size=n_days).astype(float)

    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


def test_normalize_and_format():
    assert normalize_ticker("bbca", "IDX (Indonesia)") == "BBCA.JK"
    assert normalize_ticker("bbca", "Auto") == "BBCA.JK"
    assert normalize_ticker("ihsg", "Auto") == "^JKSE"
    assert normalize_ticker("nvda", "Auto") == "NVDA"
    assert normalize_ticker("sp500", "US / Global") == "^GSPC"
    assert "Rp" in format_currency(10250, "IDR")
    assert "T" in format_currency(1_250_000_000_000_000, "IDR", compact=True)
    assert "$" in format_currency(142.5, "USD")


def test_features_sr_and_flow_no_nan():
    df = _make_synthetic_ohlcv(260)
    feat = compute_technical_indicators(df)
    assert feat["rsi_14"].between(0.0, 100.0).all()
    assert np.isfinite(feat["cmf_20"]).all()

    sr = detect_support_resistance(feat)
    assert len(sr["supports"]) >= 1
    assert len(sr["resistances"]) >= 1
    assert sr["nearest_support"] < sr["current_price"]
    assert sr["nearest_resistance"] > sr["current_price"]

    # ATH edge case: monotonically rising price must still produce valid S/R levels
    ath_df = df.copy()
    ath_df["Close"] = np.linspace(1000.0, 2000.0, len(ath_df))
    ath_df["Open"] = ath_df["Close"] - 1.0
    ath_df["High"] = ath_df["Close"] + 2.0
    ath_df["Low"] = ath_df["Close"] - 2.0
    sr_ath = detect_support_resistance(ath_df)
    assert len(sr_ath["resistances"]) >= 1
    assert sr_ath["nearest_resistance"] > sr_ath["current_price"]

    flow = analyze_volume_and_flow(feat)
    assert flow["has_volume"] is True
    assert isinstance(flow["status"], str)

    ml_x, cols = build_ml_feature_frame(feat)
    assert len(cols) >= 12
    assert np.isfinite(ml_x.to_numpy()).all()


def test_seasonality_detector_and_model_routing():
    seasonal_df = _make_synthetic_ohlcv(n_days=780, seasonal_amp=0.14, seed=7)
    random_df = _make_synthetic_ohlcv(n_days=780, seasonal_amp=0.0, seed=19)

    seas_strong = analyze_seasonality(seasonal_df)
    seas_weak = analyze_seasonality(random_df)

    assert seas_strong["strength_score"] > seas_weak["strength_score"]
    assert seas_strong["is_seasonal"] is True
    assert seas_weak["is_seasonal"] is False

    # Check adaptive weight routing
    bt_weak = run_walk_forward_backtest(random_df, horizon=10, is_seasonal=False, n_folds=3)
    seasonal_key = [k for k in bt_weak["weights"] if "Seasonal (Fourier" in k][0]
    assert bt_weak["weights"][seasonal_key] == 0.0

    bt_strong = run_walk_forward_backtest(
        seasonal_df, horizon=10, is_seasonal=True, seasonality_label="Kuat", n_folds=3
    )
    assert bt_strong["weights"][seasonal_key] > 0.0


def test_all_models_and_ensemble_contracts():
    df = _make_synthetic_ohlcv(340, seasonal_amp=0.04, seed=3)
    horizon = 20
    last_px = float(df["Close"].iloc[-1])

    models = [
        DriftBaselineModel(),
        StatisticalTrendModel(),
        SeasonalHarmonicModel(),
        FactorRidgeModel(),
        LightGBMQuantileModel(use_seasonal_features=True),
    ]
    results = {}
    for m in models:
        res = m.fit_predict(df, horizon=horizon)
        assert len(res.predicted) == horizon
        assert np.all(np.isfinite(res.predicted))
        assert np.all(res.predicted > 0)
        assert np.all(res.lower_80 <= res.predicted + 1e-9)
        assert np.all(res.predicted <= res.upper_80 + 1e-9)
        results[m.name] = res

    weights = {k: 0.20 for k in results}
    ens = build_adaptive_ensemble(results, weights, last_price=last_px)
    assert len(ens.predicted) == horizon
    assert np.all(ens.lower_80 <= ens.predicted + 1e-9)

    # Conformal calibration: under-covered actuals -> scale > 1.0, over-covered -> scale < 1.0
    q_wide = compute_conformal_scale(
        actuals=[100, 120, 80, 125, 75, 130, 70, 118, 82, 122],
        predicted=[100] * 10,
        lower_80=[95] * 10,
        upper_80=[105] * 10,
    )
    q_narrow = compute_conformal_scale(
        actuals=[100.5, 99.6, 100.2, 99.8, 100.1, 99.9, 100.4, 99.7, 100.3, 99.5],
        predicted=[100] * 10,
        lower_80=[85] * 10,
        upper_80=[115] * 10,
    )
    assert q_wide > 1.0
    assert q_narrow < 1.0
    cal_ens = apply_conformal_calibration(ens, q_wide)
    assert float(cal_ens.upper_80[-1] - cal_ens.lower_80[-1]) > float(ens.upper_80[-1] - ens.lower_80[-1])

    sent_bull = {"aggregate_score": 0.65, "confidence": 0.85, "article_count": 8}
    ens_news = apply_news_sentiment_overlay(ens, sent_bull, atr_pct=0.02)
    assert ens_news.metadata["applied"] is True
    assert float(ens_news.predicted[-1]) > float(ens.predicted[-1])

    # Verify ECharts candlestick & volume series contain ZERO None entries (prevents ECharts null.value crash)
    feat = compute_technical_indicators(df)
    sr = detect_support_resistance(feat)
    option = build_candlestick_forecast_option(feat, ens, ens_news, results, sr)
    for s in option["series"]:
        if s["type"] in ("candlestick", "bar"):
            assert all(item is not None for item in s["data"]), f"Found None in {s['name']}"
            if s["type"] == "candlestick":
                assert all(isinstance(item, list) and len(item) == 4 for item in s["data"])


def test_bilingual_sentiment_scoring():
    pos_score, pos_label, _ = score_headline_bilingual("BBCA cetak rekor laba melonjak dan bagi dividen jumbo")
    neg_score, neg_label, _ = score_headline_bilingual("Emiten tertekan rugi dan saham anjlok tajam")
    assert pos_label == "Bullish" and pos_score > 0.2
    assert neg_label == "Bearish" and neg_score < -0.2


def test_decision_engine_and_lot_sizing():
    df = _make_synthetic_ohlcv(320, seed=11)
    feat = compute_technical_indicators(df)
    sr = detect_support_resistance(feat)
    flow = analyze_volume_and_flow(feat)
    seas = analyze_seasonality(df)
    bt = run_walk_forward_backtest(df, horizon=15, is_seasonal=seas["is_seasonal"], n_folds=3)
    fc = DriftBaselineModel().fit_predict(df, horizon=15)
    sentiment = {"aggregate_score": 0.2, "confidence": 0.6, "article_count": 5, "bullish_count": 3, "bearish_count": 1}
    fundamentals = {
        "is_idx": True,
        "metrics": {"trailing_pe": 14.5, "pbv": 2.4, "roe_pct": 18.2, "beta": 0.95},
    }
    decision = generate_decision_and_scenarios(
        feat, sr, flow, seas, bt, fc, sentiment, fundamentals
    )
    assert abs((decision["prob_up_pct"] + decision["prob_down_pct"]) - 100.0) < 0.5
    assert len(decision["reasons"]) == 5
    assert len(decision["scenarios"]) == 3
    assert len(decision["stress_test"]) == 4

    # IDX lot sizing must return exact multiples of 100 shares within budget & max risk
    sizing = calculate_position_sizing(
        capital=10_000_000.0,
        max_risk_pct=2.0,
        entry_price=9500.0,
        stop_loss_price=9000.0,
        target_price=10500.0,
        is_idx=True,
    )
    assert sizing["shares"] == sizing["lots"] * 100
    assert sizing["position_value"] <= 10_000_000.0
    assert sizing["actual_risk_amount"] <= 200_000.0 + 1e-6


def test_equity_research_bank_and_corporate_valuation():
    # Bank profile (BBCA-like) -> Two-Stage Residual Income model + Blended 12M Target + Rating
    bank_fund = {
        "ticker": "BBCA.JK",
        "currency": "IDR",
        "financial_currency": "IDR",
        "is_idx": True,
        "sector": "Financial Services",
        "industry": "Banks - Regional",
        "insights": ["CASA tertinggi di industri."],
        "metrics": {
            "eps": 440.0,
            "book_value": 2150.0,
            "roe_pct": 21.0,
            "trailing_pe": 22.0,
            "pbv": 4.55,
            "free_cashflow": -1e12,
            "shares_outstanding": 123e9,
            "high_52w": 10900.0,
            "low_52w": 8700.0,
            "beta": 0.90,
        },
        "income_stmt": {
            "2023": {"Total Revenue": 100e12, "Net Income": 48e12},
            "2024": {"Total Revenue": 112e12, "Net Income": 54e12},
        },
        "balance_sheet": {
            "2023": {"Total Assets": 1400e12, "Stockholders Equity": 240e12},
            "2024": {"Total Assets": 1480e12, "Stockholders Equity": 265e12},
        },
        "cashflow": {},
    }
    capm_bank = compute_capm_wacc(bank_fund, empirical_beta=0.90)
    assert 8.0 <= capm_bank["raw_discount_rate_pct"] <= 16.0
    assert capm_bank["kd_after_tax_pct"] is None

    val_bank = run_intrinsic_valuation(bank_fund, 9800.0, 9400.0, 10600.0, 11.5, 9.0, 4.5, 22.0, 4.2)
    assert "Residual Income" in val_bank["method_used"]
    assert val_bank["fair_value"] > 0 and np.isfinite(val_bank["fair_value"])
    assert val_bank["blended_target"] > 0
    assert val_bank["rating"] in ("BUY", "HOLD", "SELL")
    assert len(val_bank["football_df"]) == 5
    assert len(val_bank["sensitivity_df"]) == 5

    dupont = compute_dupont_analysis(bank_fund)
    assert dupont["available"] is True
    assert len(dupont["df"]) == 2

    fin_df, unit_lbl, growth_sum = extract_financial_trends(bank_fund)
    assert len(fin_df) == 2
    assert "Triliun" in unit_lbl
    assert growth_sum["rev_cagr_pct"] is not None

    thesis = build_investment_thesis(
        bank_fund,
        val_bank,
        {"peer_pe": 14.0},
        dupont,
        {"risk_score": 32.0, "vol_ann_pct": 18.0, "beta": 0.9, "prob_drawdown_5pct": 15.0},
        growth_sum,
        {"aggregate_score": 0.35},
    )
    assert len(thesis["bull_catalysts"]) >= 1
    assert len(thesis["key_risks"]) >= 1

    # Dual-currency IDX commodity corporate (USD financials on IDR stock)
    dual_fx_fund = {
        "ticker": "ADRO.JK",
        "currency": "IDR",
        "financial_currency": "USD",
        "is_idx": True,
        "sector": "Energy",
        "industry": "Thermal Coal",
        "metrics": {
            "eps": 0.03,
            "book_value": 0.20,
            "trailing_pe": 6.0,
            "pbv": 0.9,
            "free_cashflow": 600e6,
            "shares_outstanding": 30e9,
            "total_cash": 1.2e9,
            "total_debt": 0.3e9,
            "market_cap": 90e12,
            "high_52w": 4000.0,
            "low_52w": 2000.0,
            "beta": 1.15,
        },
        "income_stmt": {},
        "balance_sheet": {},
        "cashflow": {},
    }
    fx_mult, fx_note = resolve_reporting_fx_multiplier(dual_fx_fund, usdidr_rate=16000.0)
    assert fx_mult == 16000.0 and "USD" in fx_note
    val_dual = run_intrinsic_valuation(
        dual_fx_fund, 3000.0, 2700.0, 3400.0, 12.0, 6.0, 4.0, 8.0, 1.2, usdidr_rate=16000.0
    )
    assert "FCF DCF" in val_dual["method_used"]
    assert val_dual["fair_value"] > 500.0  # properly converted to IDR, not ~0.3 USD!

    # Non-financial US corporate with positive FCF -> Two-Stage FCF DCF
    corp_fund = {
        "currency": "USD",
        "financial_currency": "USD",
        "is_idx": False,
        "sector": "Technology",
        "industry": "Semiconductors",
        "metrics": {
            "eps": 3.0,
            "book_value": 12.0,
            "free_cashflow": 60e9,
            "shares_outstanding": 24e9,
            "market_cap": 3100e9,
            "total_cash": 35e9,
            "total_debt": 10e9,
            "high_52w": 152.0,
            "low_52w": 85.0,
            "beta": 1.4,
        },
        "income_stmt": {},
        "balance_sheet": {},
        "cashflow": {},
    }
    capm_corp = compute_capm_wacc(corp_fund, empirical_beta=1.4)
    assert 6.5 <= capm_corp["raw_discount_rate_pct"] <= 16.0
    val_corp = run_intrinsic_valuation(corp_fund, 130.0, 120.0, 150.0, 9.5, 14.0, 3.5, 35.0, 10.0)
    assert "FCF DCF" in val_corp["method_used"]
    assert val_corp["fair_value"] > 0 and np.isfinite(val_corp["fair_value"])


def test_evidence_first_ensemble_weights_and_feature_importance():
    from src.models.base import ModelMetrics

    m_ets = ModelMetrics("Statistik (Damped ETS)", mape=3.9, rmse=10, mae=8, directional_accuracy=70.0, coverage_80=90.0, skill_vs_baseline=10.0, folds=7)
    m_lgb = ModelMetrics("LightGBM Quantile", mape=4.15, rmse=11, mae=9, directional_accuracy=45.0, coverage_80=72.0, skill_vs_baseline=5.0, folds=7)
    m_base = ModelMetrics("Baseline (Drift)", mape=4.4, rmse=12, mae=10, directional_accuracy=55.0, coverage_80=85.0, skill_vs_baseline=0.0, folds=7)

    w = compute_adaptive_weights([m_ets, m_lgb, m_base], is_seasonal=False, hurst_regime="Mean-Reverting")
    assert w["Statistik (Damped ETS)"] > w["LightGBM Quantile"]

    df = _make_synthetic_ohlcv(260, seed=5)
    lgb_res = LightGBMQuantileModel(use_seasonal_features=False).fit_predict(df, horizon=10)
    assert isinstance(lgb_res.metadata.get("top_features"), list)
    assert len(lgb_res.metadata["top_features"]) >= 1

    # Verify Vega/Altair chart specs use valid d3-format (never Python printf "%+.2f")
    import json

    fi_spec = json.dumps(build_feature_importance_chart(lgb_res.metadata["top_features"]).to_dict())
    scan_df = pd.DataFrame(
        {"Ticker": ["BBNI.JK", "BBCA.JK"], "Potensi (%)": [1.42, -2.04], "Keputusan": ["Accumulate", "Rawan Koreksi"]}
    )
    scan_spec = json.dumps(build_scanner_upside_chart(scan_df).to_dict())
    assert '"%+' not in scan_spec and '"%.' not in scan_spec
    assert '"%+' not in fi_spec and '"%.' not in fi_spec


def test_hurst_regime_and_verdict_coherence():
    # Persistent trending series vs alternating mean-reverting series
    dates = pd.bdate_range("2024-01-02", periods=260)
    t = np.arange(260, dtype=float)
    trend_close = pd.Series(1000.0 * np.exp(0.0025 * t + 0.004 * np.sin(t / 15.0)), index=dates)
    mr_shocks = np.array([0.025 if i % 2 == 0 else -0.025 for i in range(260)])
    mr_close = pd.Series(1000.0 * np.exp(mr_shocks), index=dates)

    h_trend = compute_hurst_regime(trend_close)
    h_mr = compute_hurst_regime(mr_close)
    assert h_trend["hurst"] > h_mr["hurst"]
    assert h_mr["regime"] == "Mean-Reverting"

    # Verdict coherence: positive forecast + prob_up > 52% must NOT trigger "Rawan Koreksi / Hindari"
    df = _make_synthetic_ohlcv(260, drift=0.0012, seed=21)
    feat = compute_technical_indicators(df)
    sr = detect_support_resistance(feat)
    flow = {"status": "Divergensi Bearish (Rawan False Breakout)", "divergence_flag": True}
    seas = {"label": "Lemah", "current_month_stats": {"month": "Des", "avg_return_pct": -2.0, "win_rate_pct": 35.0}}
    bt = run_walk_forward_backtest(df, horizon=10, is_seasonal=False, n_folds=4)
    assert len(bt["fold_dir_accuracies"]) == bt["n_folds"]
    last_px = float(df["Close"].iloc[-1])
    from src.models.base import ForecastResult, make_future_bdate_index

    pos_fc = ForecastResult(
        model_name="Test",
        dates=make_future_bdate_index(df.index[-1], 10),
        predicted=np.linspace(last_px * 1.005, last_px * 1.025, 10),
        lower_80=np.linspace(last_px * 0.98, last_px * 0.96, 10),
        upper_80=np.linspace(last_px * 1.03, last_px * 1.08, 10),
    )
    dec = generate_decision_and_scenarios(
        feat,
        sr,
        flow,
        seas,
        bt,
        pos_fc,
        {"aggregate_score": 0.0, "article_count": 3},
        {"is_idx": False, "metrics": {"trailing_pe": 42.0, "pbv": 15.0, "roe_pct": 40.0, "beta": 1.1}},
    )
    if dec["prob_up_pct"] >= 52.0:
        assert dec["verdict"] != "Rawan Koreksi / Hindari"


def test_light_mode_chart_contrast_safety():
    """Ensure all chart builders use crisp high-contrast Light Mode colors (no invisible white-on-white)."""
    import json

    df = _make_synthetic_ohlcv(260, seed=17)
    feat = compute_technical_indicators(df)
    sr = detect_support_resistance(feat)
    fc = DriftBaselineModel().fit_predict(df, horizon=10)

    candle_opt = build_candlestick_forecast_option(feat, fc, fc, {"Drift": fc}, sr)
    candle_json = json.dumps(candle_opt)
    assert "#0F172A" not in candle_json
    assert candle_opt["tooltip"]["backgroundColor"] == "#FFFFFF"
    assert candle_opt["tooltip"]["textStyle"]["color"] == "#101828"
    assert candle_opt["legend"]["textStyle"]["color"] == "#232629"

    donut_opt = build_ownership_donut_option(
        {"controller_insider_pct": 55.0, "institutional_pct": 20.0, "public_float_pct": 25.0}
    )
    donut_json = json.dumps(donut_opt)
    assert "#0B1120" not in donut_json
    assert "#F1F5F9" not in donut_json
    assert donut_opt["series"][0]["itemStyle"]["borderColor"] == "#FFFFFF"
    assert donut_opt["series"][0]["label"]["color"] == "#232629"

    ff_df = pd.DataFrame(
        [
            {"Method": "Residual Income", "Low": 9000.0, "Mid": 10000.0, "High": 11000.0},
            {"Method": "Peer P/E", "Low": 8800.0, "Mid": 9600.0, "High": 10400.0},
        ]
    )
    ff_spec = json.dumps(build_football_field_chart(ff_df, current_price=9500.0, blended_target=10100.0).to_dict())
    assert "#F8FAFC" not in ff_spec
    assert "#CBD5E1" not in ff_spec
    assert "#101828" in ff_spec
    assert '"background": "transparent"' in ff_spec


def test_zero_em_dashes_and_seamless_white_theme_config():
    """Ensure zero em-dash characters exist in app code and config.toml uses #FFFFFF base for clean charts."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    py_files = [root / "streamlit_app.py"] + list((root / "src").rglob("*.py")) + list((root / "app_pages").rglob("*.py"))
    offenders = [
        f"{p.relative_to(root)}:{i}"
        for p in py_files
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if "\u2014" in line
    ]
    assert not offenders, f"Found em-dash characters in: {offenders}"

    cfg = (root / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'backgroundColor = "#FFFFFF"' in cfg
    assert "Jersey 10" in cfg
    assert "Manrope" in cfg

    from src.ui_components import (
        _PIXEL_ICON_GRIDS,
        PIXEL_ICON_KEYS,
        escape_md_inline,
        format_insight_html,
        hl,
        pixel_icon_uri,
    )

    assert len(PIXEL_ICON_KEYS) >= 7
    for key in PIXEL_ICON_KEYS:
        grid = _PIXEL_ICON_GRIDS[key]
        assert grid[0][0] == "." and grid[0][-1] == "."  # frameless silhouette, zero square border box
        uri = pixel_icon_uri(key)
        assert uri.startswith("data:image/png;base64,") and len(uri) > 120

    assert "equora-hl-green" in hl("Layak Beli", "green")
    assert "&amp;" in hl("A & B", "blue")
    formatted = format_insight_html("Pola **Lemah** dan **Tren & Momentum**")
    assert "**" not in formatted and '<span class="equora-hl-ink">Lemah</span>' in formatted
    escaped_md = escape_md_inline("Model **Tren & Momentum** (<0.1)")
    assert "**" not in escaped_md and "&amp;" in escaped_md and "&lt;0.1" in escaped_md
    assert "Equora Research" in (root / "streamlit_app.py").read_text(encoding="utf-8")
    assert "Equora Research" in (root / "src" / "ui_components.py").read_text(encoding="utf-8")
