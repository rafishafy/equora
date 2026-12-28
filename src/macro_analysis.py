"""Macro market regime detection (IHSG / S&P 500) and cross-asset correlation analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from src.data_loader import is_idx_ticker

MACRO_ASSETS = {
    "^JKSE": "IHSG (IDX)",
    "^GSPC": "S&P 500 (US)",
    "USDIDR=X": "Kurs USD/IDR",
    "GC=F": "Emas (Gold)",
    "CL=F": "Minyak WTI",
}


def _interpret_corr(asset_name: str, corr: float) -> str:
    if abs(corr) < 0.15:
        return "Hubungan sangat lemah / relatif independen."
    direction = "searah" if corr > 0 else "berlawanan arah"
    strength = "kuat" if abs(corr) >= 0.50 else ("moderat" if abs(corr) >= 0.30 else "lemah")
    if "USD/IDR" in asset_name:
        if corr < -0.25:
            return "Cenderung tertekan saat Rupiah melemah (USD naik)."
        if corr > 0.25:
            return "Cenderung diuntungkan saat USD menguat (eksportir/komoditas)."
    return f"Bergerak {direction} secara {strength} terhadap {asset_name}."


@st.cache_data(ttl="30m", max_entries=16, show_spinner=False)
def _fetch_macro_closes(period: str = "5y") -> pd.DataFrame:
    symbols = list(MACRO_ASSETS.keys())
    try:
        raw = yf.download(
            tickers=symbols,
            period=period,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        idx = pd.to_datetime(close.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        close.index = idx.normalize()
        close = close[~close.index.duplicated(keep="last")].sort_index()
        return close
    except Exception:  # pragma: no cover - network dependent
        return pd.DataFrame()


def get_macro_closes() -> pd.DataFrame:
    """Return cached 5Y daily macro asset closes for exogenous ML features and macro correlation."""
    return _fetch_macro_closes("5y")


def analyze_macro_and_correlations(
    ticker: str,
    stock_df: pd.DataFrame,
    macro_df_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Detect benchmark Risk-On/Risk-Off regime, stock Beta, and 90-day macro correlations."""
    is_idx = is_idx_ticker(ticker)
    bench_symbol = "^JKSE" if is_idx else "^GSPC"
    bench_label = MACRO_ASSETS[bench_symbol]

    full_macro = macro_df_override if macro_df_override is not None else get_macro_closes()
    macro_df = full_macro.tail(260) if not full_macro.empty else pd.DataFrame()
    if macro_df.empty:
        return {
            "available": False,
            "benchmark_symbol": bench_symbol,
            "benchmark_label": bench_label,
            "regime": "Data Makro Belum Tersedia",
            "regime_color": "gray",
            "regime_detail": "Gagal memuat data indeks & komoditas saat ini (mode offline atau batas akses).",
            "beta": None,
            "benchmark_return_30d": None,
            "correlations": pd.DataFrame(),
        }

    # Market regime on primary benchmark
    regime = "Sideways / Konsolidasi"
    regime_color = "orange"
    regime_detail = "Indeks acuan bergerak di sekitar rata-rata 50 hari."
    bench_ret_30d: float | None = None

    if bench_symbol in macro_df.columns:
        b_close = macro_df[bench_symbol].dropna().astype(float)
        if len(b_close) >= 55:
            ema50 = b_close.ewm(span=50, adjust=False).mean().iloc[-1]
            last_b = float(b_close.iloc[-1])
            b_lr = np.log(b_close / b_close.shift(1)).dropna()
            vol_20 = float(b_lr.tail(20).std() * np.sqrt(252) * 100.0)
            vol_120 = float(b_lr.tail(120).std() * np.sqrt(252) * 100.0)
            bench_ret_30d = round(float((last_b / float(b_close.iloc[-22]) - 1.0) * 100.0), 2)

            if last_b > ema50 * 1.005 and vol_20 <= vol_120 * 1.35:
                regime = "Bullish / Risk-On"
                regime_color = "green"
                regime_detail = (
                    f"{bench_label} berada di atas EMA-50 ({bench_ret_30d:+.2f}% 1 bulan terakhir) "
                    f"dengan volatilitas terkendali ({vol_20:.1f}% tahunan)."
                )
            elif last_b < ema50 * 0.995 or vol_20 > vol_120 * 1.45:
                regime = "Bearish / Risk-Off"
                regime_color = "red"
                regime_detail = (
                    f"{bench_label} di bawah EMA-50 atau volatilitas meningkat ({vol_20:.1f}% tahunan). "
                    "Waspadai tekanan risiko sistemik."
                )
            else:
                regime_detail = (
                    f"{bench_label} bergerak mendatar di dekat EMA-50 ({bench_ret_30d:+.2f}% 1 bulan terakhir)."
                )

    # Compute stock log returns & align with macro returns
    s_close = stock_df["Close"].astype(float).copy()
    s_close.index = pd.to_datetime(s_close.index).normalize()
    s_ret = s_close.pct_change().dropna()
    m_ret = macro_df.pct_change(fill_method=None).dropna(how="all")

    beta: float | None = None
    corr_rows: list[dict[str, Any]] = []

    for sym, label in MACRO_ASSETS.items():
        if sym not in m_ret.columns or sym == ticker:
            continue
        aligned = pd.concat([s_ret.rename("stock"), m_ret[sym].rename("macro")], axis=1).dropna()
        if len(aligned) < 25:
            continue
        recent = aligned.tail(min(len(aligned), 90))
        corr_90 = float(recent["stock"].corr(recent["macro"]))
        if not np.isfinite(corr_90):
            corr_90 = 0.0

        # Compute Beta against primary benchmark over up to 180 overlapping days
        if sym == bench_symbol:
            b_align = aligned.tail(min(len(aligned), 180))
            var_m = float(np.var(b_align["macro"]))
            if var_m > 1e-10:
                cov = float(np.cov(b_align["stock"], b_align["macro"])[0, 1])
                beta = round(float(np.clip(cov / var_m, -0.5, 3.0)), 2)

        m_series = macro_df[sym].dropna()
        ret_30d = float((m_series.iloc[-1] / m_series.iloc[-min(22, len(m_series))] - 1.0) * 100.0) if len(m_series) >= 2 else 0.0

        corr_rows.append(
            {
                "Aset Makro": label,
                "Simbol": sym,
                "Korelasi 90H": round(corr_90, 2),
                "Perubahan 1B (%)": round(ret_30d, 2),
                "Interpretasi": _interpret_corr(label, corr_90),
            }
        )

    return {
        "available": True,
        "benchmark_symbol": bench_symbol,
        "benchmark_label": bench_label,
        "regime": regime,
        "regime_color": regime_color,
        "regime_detail": regime_detail,
        "beta": beta,
        "benchmark_return_30d": bench_ret_30d,
        "correlations": pd.DataFrame(corr_rows),
    }
