"""Explainable swing-trading decision engine, probabilities, scenarios, stress test, and lot sizing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.base import ForecastResult


def _simulate_mc_paths(
    feat_df: pd.DataFrame,
    target_forecast: ForecastResult,
    last_price: float,
    n_sims: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """Vectorized bootstrap Monte Carlo centered around forecast drift with historical fat tails."""
    rng = np.random.default_rng(seed)
    horizon = len(target_forecast.predicted)

    log_ret = feat_df["log_return"].dropna().to_numpy(dtype=float)
    hist_pool = log_ret[-min(len(log_ret), 252) :] if len(log_ret) >= 20 else np.array([0.0, 0.01, -0.01])
    hist_centered = hist_pool - float(np.mean(hist_pool))
    hist_std = float(np.std(hist_centered))
    if not np.isfinite(hist_std) or hist_std < 0.004:
        hist_std = 0.015
        hist_centered = rng.normal(0.0, hist_std, size=100)

    # Extract step-by-step implied log drift from forecast trajectory
    log_path = np.log(np.maximum(target_forecast.predicted, 1e-6))
    log_prev = np.concatenate(([np.log(max(last_price, 1e-6))], log_path[:-1]))
    step_drift = log_path - log_prev

    # Scale residual dispersion slightly toward model's 80% cone width
    lo_end = float(np.log(max(target_forecast.lower_80[-1], 1e-6)))
    hi_end = float(np.log(max(target_forecast.upper_80[-1], 1e-6)))
    implied_end_std = max((hi_end - lo_end) / (2.0 * 1.2816), 1e-4)
    hist_end_std = hist_std * np.sqrt(max(horizon, 1))
    vol_scale = float(np.clip(implied_end_std / max(hist_end_std, 1e-4), 0.70, 1.35))

    shocks = rng.choice(hist_centered, size=(n_sims, horizon), replace=True) * vol_scale
    sim_log_returns = step_drift.reshape(1, -1) + shocks
    cum_log = np.cumsum(sim_log_returns, axis=1)
    return max(last_price, 1e-6) * np.exp(cum_log)


def generate_decision_and_scenarios(
    feat_df: pd.DataFrame,
    sr_info: dict[str, Any],
    flow_info: dict[str, Any],
    seasonality: dict[str, Any],
    backtest_info: dict[str, Any],
    target_forecast: ForecastResult,
    sentiment_info: dict[str, Any],
    fundamentals: dict[str, Any],
    macro_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize actionable swing verdict, risk category, probabilities, scenarios, and 5-pillar reasons."""
    last_price = float(feat_df["Close"].iloc[-1])
    horizon = len(target_forecast.predicted)
    pred_end = float(target_forecast.predicted[-1])
    expected_return_pct = (pred_end / max(last_price, 1e-6) - 1.0) * 100.0

    # Technical snapshot
    ema_20 = float(feat_df["ema_20"].iloc[-1])
    ema_50 = float(feat_df["ema_50"].iloc[-1])
    rsi_14 = float(feat_df["rsi_14"].iloc[-1])
    macd_hist = float(feat_df["macd_hist"].iloc[-1])
    atr_14 = float(sr_info.get("atr_14", last_price * 0.02))
    atr_pct = float(feat_df["atr_pct"].iloc[-1]) * 100.0
    vol_ann_pct = float(feat_df["volatility_20d"].iloc[-1]) * 100.0

    beta_val = None
    if macro_info and macro_info.get("beta") is not None:
        beta_val = float(macro_info["beta"])
    elif fundamentals.get("metrics", {}).get("beta") is not None:
        beta_val = float(fundamentals["metrics"]["beta"])
    beta = float(np.clip(beta_val if beta_val is not None else 1.0, 0.2, 2.5))

    # Monte Carlo probabilities
    sim_paths = _simulate_mc_paths(feat_df, target_forecast, last_price, n_sims=2000)
    end_prices = sim_paths[:, -1]
    end_returns = (end_prices / max(last_price, 1e-6) - 1.0) * 100.0
    min_prices = np.min(sim_paths, axis=1)
    max_drawdowns = (min_prices / max(last_price, 1e-6) - 1.0) * 100.0

    prob_up_pct = float(np.mean(end_prices > last_price) * 100.0)
    prob_down_pct = float(100.0 - prob_up_pct)
    prob_dd_5pct = float(np.mean(max_drawdowns <= -5.0) * 100.0)
    var_95_pct = float(np.percentile(end_returns, 5.0))

    # Risk score (0..100, higher = riskier)
    cone_width_pct = (
        (float(target_forecast.upper_80[-1]) - float(target_forecast.lower_80[-1]))
        / max(last_price, 1e-6)
        * 100.0
    )
    risk_score = (
        min(40.0, vol_ann_pct * 0.95)
        + min(25.0, atr_pct * 5.2)
        + min(20.0, max(0.0, (beta - 0.5) * 14.0))
        + min(15.0, cone_width_pct * 0.40)
    )
    risk_score = float(np.clip(risk_score, 8.0, 96.0))
    if risk_score < 38.0:
        risk_level = "Aman (Risiko Rendah)"
        risk_color = "green"
    elif risk_score < 64.0:
        risk_level = "Moderat (Risiko Menengah)"
        risk_color = "orange"
    else:
        risk_level = "Tinggi (Agresif)"
        risk_color = "red"

    # Composite pillar scoring (-10..+10 scale)
    ens_metrics = backtest_info.get("ensemble_metrics")
    dir_acc = float(ens_metrics.directional_accuracy) if ens_metrics else 50.0
    mape_val = float(ens_metrics.mape) if ens_metrics else 5.0

    # 1. Forecast & Backtest
    if expected_return_pct >= 3.0 and dir_acc >= 52.0:
        p1_score, p1_status, p1_color = 2.5, "Positif", "green"
    elif expected_return_pct >= 1.0:
        p1_score, p1_status, p1_color = 1.2, "Cenderung Naik", "blue"
    elif expected_return_pct <= -2.5:
        p1_score, p1_status, p1_color = -2.2, "Negatif", "red"
    else:
        p1_score, p1_status, p1_color = 0.0, "Netral", "gray"
    p1_detail = (
        f"Ensemble memproyeksikan {expected_return_pct:+.2f}% dalam {horizon} hari bursa "
        f"(MAPE backtest {mape_val:.2f}%, akurasi arah {dir_acc:.1f}%)."
    )

    # 2. Teknikal & S/R + Money Flow
    trend_up = last_price >= ema_20 and ema_20 >= ema_50 * 0.99
    if trend_up and 40 <= rsi_14 <= 68 and not flow_info.get("divergence_flag"):
        p2_score, p2_status, p2_color = 2.0, "Bullish Sehat", "green"
    elif rsi_14 > 74:
        p2_score, p2_status, p2_color = -0.8, "Overbought", "orange"
    elif flow_info.get("divergence_flag"):
        p2_score, p2_status, p2_color = -1.2, "Waspada Divergensi", "orange"
    elif rsi_14 < 34 and macd_hist >= 0:
        p2_score, p2_status, p2_color = 1.0, "Rebound Oversold", "blue"
    elif last_price < ema_50 and macd_hist < 0:
        p2_score, p2_status, p2_color = -1.6, "Downtrend", "red"
    else:
        p2_score, p2_status, p2_color = 0.3, "Konsolidasi", "gray"
    p2_detail = (
        f"RSI-14 di {rsi_14:.1f}, harga {'di atas' if last_price >= ema_20 else 'di bawah'} EMA-20 "
        f"& {'di atas' if last_price >= ema_50 else 'di bawah'} EMA-50. "
        f"Arus uang: {flow_info.get('status', 'Netral')}."
    )

    # 3. Musiman (Seasonality)
    cm = seasonality.get("current_month_stats", {})
    cm_name = cm.get("month", "-")
    cm_avg = float(cm.get("avg_return_pct", 0.0))
    cm_win = float(cm.get("win_rate_pct", 50.0))
    if cm_avg >= 1.5 and cm_win >= 55.0:
        p3_score, p3_status, p3_color = 1.2, "Mendukung", "green"
    elif cm_avg <= -1.5 and cm_win <= 45.0:
        p3_score, p3_status, p3_color = -1.2, "Historis Lemah", "red"
    else:
        p3_score, p3_status, p3_color = 0.0, "Netral", "gray"
    p3_detail = (
        f"Bulan {cm_name} secara historis mencatat rata-rata return {cm_avg:+.2f}% "
        f"dengan win-rate hijau {cm_win:.0f}% (Sifat musiman emiten: {seasonality.get('label', 'Lemah')})."
    )

    # 4. Sentimen Berita
    sent_score = float(sentiment_info.get("aggregate_score", 0.0))
    n_news = int(sentiment_info.get("article_count", 0))
    if n_news == 0:
        p4_score, p4_status, p4_color = 0.0, "Tanpa Data", "gray"
        p4_detail = "Belum ditemukan berita terkini untuk emiten ini."
    elif sent_score >= 0.14:
        p4_score, p4_status, p4_color = 1.3, "Positif", "green"
        p4_detail = (
            f"Dari {n_news} berita terbaru, sentimen agregat {sent_score:+.2f} "
            f"({sentiment_info.get('bullish_count', 0)} Bullish vs {sentiment_info.get('bearish_count', 0)} Bearish)."
        )
    elif sent_score <= -0.14:
        p4_score, p4_status, p4_color = -1.3, "Negatif", "red"
        p4_detail = (
            f"Dari {n_news} berita terbaru, sentimen agregat {sent_score:+.2f} "
            f"({sentiment_info.get('bearish_count', 0)} Bearish vs {sentiment_info.get('bullish_count', 0)} Bullish)."
        )
    else:
        p4_score, p4_status, p4_color = 0.0, "Netral", "gray"
        p4_detail = f"Dari {n_news} berita terbaru, sentimen relatif netral/campuran ({sent_score:+.2f})."

    # 5. Valuasi & Fundamental
    fm = fundamentals.get("metrics", {})
    pe = fm.get("trailing_pe")
    roe = fm.get("roe_pct")
    if pe is not None and pe > 0 and pe <= 16.0 and (roe is None or roe >= 10.0):
        p5_score, p5_status, p5_color = 1.2, "Valuasi Menarik", "green"
    elif pe is not None and pe > 38.0:
        p5_score, p5_status, p5_color = -0.8, "Valuasi Premium", "orange"
    elif roe is not None and roe >= 15.0:
        p5_score, p5_status, p5_color = 0.8, "Kualitas Kuat", "blue"
    else:
        p5_score, p5_status, p5_color = 0.0, "Wajar / N/A", "gray"
    pe_txt = f"{pe:.1f}x" if pe is not None else "N/A"
    pbv_txt = f"{fm['pbv']:.2f}x" if fm.get("pbv") is not None else "N/A"
    roe_txt = f"{roe:.1f}%" if roe is not None else "N/A"
    p5_detail = f"P/E: {pe_txt}, PBV: {pbv_txt}, ROE: {roe_txt}. Cek tab Equity Research Lab untuk valuasi wajar DCF/Multiple."

    total_signal = p1_score + p2_score + p3_score + p4_score + p5_score
    if total_signal >= 3.2 and prob_up_pct >= 54.0 and risk_score < 78.0:
        verdict = "Layak Swing Buy"
        verdict_color = "green"
    elif total_signal >= 1.2 and prob_up_pct >= 47.0:
        verdict = "Accumulate on Weakness"
        verdict_color = "blue"
    elif prob_down_pct >= 55.0 or (total_signal <= -1.8 and expected_return_pct < 0.0):
        verdict = "Rawan Koreksi / Hindari"
        verdict_color = "red"
    elif total_signal <= -1.5 and expected_return_pct >= 0.0 and prob_up_pct >= 52.0:
        verdict = "Wait & See (Waspada Pullback)"
        verdict_color = "orange"
    else:
        verdict = "Wait & See (Netral)"
        verdict_color = "orange"

    # Swing trade plan
    nearest_sup = float(sr_info.get("nearest_support", last_price * 0.95))
    nearest_res = float(sr_info.get("nearest_resistance", last_price * 1.06))
    entry_low = max(nearest_sup, last_price - 0.8 * atr_14)
    entry_high = last_price + 0.15 * atr_14
    entry_price = (entry_low + last_price) / 2.0
    stop_loss_price = max(1e-4, min(nearest_sup - 0.5 * atr_14, entry_price - 1.7 * atr_14))

    bull_end = float(np.percentile(end_prices, 85))
    base_end = float(np.percentile(end_prices, 50))
    bear_end = float(np.percentile(end_prices, 15))

    tp1_price = max(entry_price * 1.03, min(nearest_res, max(base_end, entry_price * 1.05)))
    tp2_price = max(tp1_price * 1.02, bull_end)
    risk_unit = max(entry_price - stop_loss_price, last_price * 0.01)
    reward_unit = max(tp1_price - entry_price, 0.0)
    rr_ratio = round(reward_unit / risk_unit, 2)

    scenarios = [
        {
            "Skenario": "Bull Case (Optimis)",
            "Probabilitas": "25%",
            "Target Harga": round(bull_end, 2),
            "Potensi Return (%)": round((bull_end / max(last_price, 1e-6) - 1.0) * 100.0, 2),
            "Asumsi Utama": "Breakout resistance, katalis berita positif, dan arus modal asing/institusi masuk.",
        },
        {
            "Skenario": "Base Case (Normal)",
            "Probabilitas": "50%",
            "Target Harga": round(base_end, 2),
            "Potensi Return (%)": round((base_end / max(last_price, 1e-6) - 1.0) * 100.0, 2),
            "Asumsi Utama": "Pergerakan mengikuti konsensus model Ensemble, volatilitas normal, & tren makro stabil.",
        },
        {
            "Skenario": "Bear Case (Pesimis)",
            "Probabilitas": "25%",
            "Target Harga": round(bear_end, 2),
            "Potensi Return (%)": round((bear_end / max(last_price, 1e-6) - 1.0) * 100.0, 2),
            "Asumsi Utama": "Tekanan jual makro/indeks, gagal bertahan di support terdekat, atau sentimen negatif.",
        },
    ]

    bench_label = "IHSG" if fundamentals.get("is_idx") else "S&P 500"
    stress_test = [
        {
            "Skenario Shock": f"{bench_label} turun -3%",
            "Estimasi Dampak (%)": round(-3.0 * beta, 2),
            "Estimasi Harga": round(last_price * (1.0 - 0.03 * beta), 2),
            "Dasar Kalkulasi": f"Sensitivitas Beta historis {beta:.2f}x",
        },
        {
            "Skenario Shock": f"{bench_label} turun -5%",
            "Estimasi Dampak (%)": round(-5.0 * beta, 2),
            "Estimasi Harga": round(last_price * (1.0 - 0.05 * beta), 2),
            "Dasar Kalkulasi": f"Sensitivitas Beta historis {beta:.2f}x",
        },
        {
            "Skenario Shock": f"{bench_label} koreksi tajam -10%",
            "Estimasi Dampak (%)": round(-10.0 * beta, 2),
            "Estimasi Harga": round(last_price * (1.0 - 0.10 * beta), 2),
            "Dasar Kalkulasi": f"Sensitivitas Beta historis {beta:.2f}x",
        },
        {
            "Skenario Shock": "Lonjakan volatilitas +50%",
            "Estimasi Dampak (%)": round(var_95_pct * 1.35, 2),
            "Estimasi Harga": round(last_price * (1.0 + var_95_pct * 1.35 / 100.0), 2),
            "Dasar Kalkulasi": "Perluasan tail-risk VaR 95%",
        },
    ]

    reasons = [
        {"pillar": "Model Forecast & Backtest", "status": p1_status, "badge_color": p1_color, "detail": p1_detail},
        {"pillar": "Teknikal, S/R & Arus Uang", "status": p2_status, "badge_color": p2_color, "detail": p2_detail},
        {"pillar": "Pola Musiman (Seasonality)", "status": p3_status, "badge_color": p3_color, "detail": p3_detail},
        {"pillar": "Sentimen Berita Terkini", "status": p4_status, "badge_color": p4_color, "detail": p4_detail},
        {"pillar": "Valuasi & Fundamental", "status": p5_status, "badge_color": p5_color, "detail": p5_detail},
    ]

    return {
        "verdict": verdict,
        "verdict_color": verdict_color,
        "signal_score": round(total_signal, 2),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_score": round(risk_score, 1),
        "vol_ann_pct": round(vol_ann_pct, 1),
        "atr_pct": round(atr_pct, 2),
        "beta": round(beta, 2),
        "expected_return_pct": round(expected_return_pct, 2),
        "prob_up_pct": round(prob_up_pct, 1),
        "prob_down_pct": round(prob_down_pct, 1),
        "prob_drawdown_5pct": round(prob_dd_5pct, 1),
        "var_95_pct": round(var_95_pct, 2),
        "trade_plan": {
            "entry_low": round(entry_low, 2),
            "entry_high": round(entry_high, 2),
            "entry_price": round(entry_price, 2),
            "tp1_price": round(tp1_price, 2),
            "tp2_price": round(tp2_price, 2),
            "stop_loss_price": round(stop_loss_price, 2),
            "rr_ratio": rr_ratio,
        },
        "scenarios": scenarios,
        "stress_test": stress_test,
        "reasons": reasons,
    }


def calculate_position_sizing(
    capital: float,
    max_risk_pct: float,
    entry_price: float,
    stop_loss_price: float,
    target_price: float,
    is_idx: bool = True,
) -> dict[str, Any]:
    """Compute safe position size in exact IDX lots (100 shares/lot) or US shares."""
    cap = max(0.0, float(capital))
    risk_pct = float(np.clip(max_risk_pct, 0.1, 20.0))
    entry = max(1e-4, float(entry_price))
    sl = max(1e-4, float(stop_loss_price))
    tp = max(1e-4, float(target_price))

    risk_budget = cap * (risk_pct / 100.0)
    risk_per_share = max(entry - sl, entry * 0.005)
    reward_per_share = max(tp - entry, 0.0)

    max_shares_by_risk = risk_budget / risk_per_share
    max_shares_by_cap = cap / entry
    raw_shares = max(0.0, min(max_shares_by_risk, max_shares_by_cap))

    if is_idx:
        lots = int(np.floor(raw_shares / 100.0))
        shares = lots * 100
    else:
        lots = 0
        shares = int(np.floor(raw_shares))

    position_value = shares * entry
    actual_risk = shares * risk_per_share
    potential_profit = shares * reward_per_share
    rr_ratio = reward_per_share / risk_per_share if risk_per_share > 0 else 0.0
    capital_used_pct = (position_value / cap * 100.0) if cap > 0 else 0.0

    return {
        "is_idx": is_idx,
        "lots": lots,
        "shares": shares,
        "position_value": round(position_value, 2),
        "capital_used_pct": round(capital_used_pct, 1),
        "risk_budget": round(risk_budget, 2),
        "actual_risk_amount": round(actual_risk, 2),
        "actual_risk_pct": round((actual_risk / cap * 100.0) if cap > 0 else 0.0, 2),
        "potential_profit": round(potential_profit, 2),
        "rr_ratio": round(rr_ratio, 2),
    }
