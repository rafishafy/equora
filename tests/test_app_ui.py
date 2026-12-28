"""Headless Streamlit AppTest verifying all 6 pages load cleanly with mocked network calls."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent


def _mock_price_history(ticker: str, period: str = "2y"):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=320)
    log_p = np.log(9500.0) + np.cumsum(rng.normal(0.0005, 0.011, size=320))
    close = np.exp(log_p)
    open_p = close * (1.0 + rng.normal(0.0, 0.003, size=320))
    high = np.maximum(open_p, close) * 1.007
    low = np.minimum(open_p, close) * 0.993
    vol = rng.integers(10_000_000, 40_000_000, size=320).astype(float)
    df = pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )
    return "BBCA.JK", df


def _mock_fundamentals(ticker: str):
    return {
        "ticker": "BBCA.JK",
        "company_name": "PT Bank Central Asia Tbk",
        "currency": "IDR",
        "financial_currency": "IDR",
        "is_idx": True,
        "is_index": False,
        "sector": "Financial Services",
        "industry": "Banks - Regional",
        "country": "Indonesia",
        "website": "https://www.bca.co.id",
        "summary": "Bank swasta terbesar di Indonesia.",
        "owner_group": "Grup Djarum (Hartono Bersaudara)",
        "controller": "PT Dwimuria Investama Andalan (~54.9%)",
        "ownership": {
            "controller_insider_pct": 54.9,
            "institutional_pct": 21.5,
            "public_float_pct": 23.6,
            "source_note": "Referensi Mock",
        },
        "institutional_holders": [{"Holder": "Vanguard Group", "pctHeld": 0.025}],
        "major_holders": [],
        "insights": ["CASA tertinggi di industri (>80%).", "Kualitas aset (NPL) konservatif."],
        "metrics": {
            "current_price": 9850.0,
            "market_cap": 1_210e12,
            "shares_outstanding": 123e9,
            "trailing_pe": 22.1,
            "forward_pe": 20.3,
            "pbv": 4.55,
            "ev_ebitda": None,
            "eps": 445.0,
            "book_value": 2165.0,
            "roe_pct": 21.0,
            "roa_pct": 3.8,
            "net_margin_pct": 48.2,
            "op_margin_pct": 60.1,
            "gross_margin_pct": None,
            "revenue_growth_pct": 9.8,
            "earnings_growth_pct": 11.2,
            "der": 0.05,
            "current_ratio": 1.2,
            "dividend_yield_pct": 3.1,
            "dividend_rate": 300.0,
            "beta": 0.88,
            "high_52w": 10950.0,
            "low_52w": 8775.0,
            "free_cashflow": -5e12,
            "total_cash": 100e12,
            "total_debt": 5e12,
            "target_mean_price": 11400.0,
        },
        "income_stmt": {
            "2023": {"Total Revenue": 99e12, "Operating Income": 60e12, "Net Income": 48.6e12},
            "2024": {"Total Revenue": 108e12, "Operating Income": 67e12, "Net Income": 54.8e12},
        },
        "balance_sheet": {
            "2023": {"Total Assets": 1408e12, "Stockholders Equity": 242e12},
            "2024": {"Total Assets": 1449e12, "Stockholders Equity": 262e12},
        },
        "cashflow": {
            "2023": {"Operating Cash Flow": 52e12, "Capital Expenditure": -4e12},
            "2024": {"Operating Cash Flow": 58e12, "Capital Expenditure": -5e12},
        },
    }


def _mock_news(ticker: str, company_name: str, gemini_api_key: str = ""):
    return {
        "article_count": 3,
        "aggregate_score": 0.42,
        "confidence": 0.72,
        "overall_label": "Bullish (Positif)",
        "badge_color": "green",
        "bullish_count": 2,
        "neutral_count": 1,
        "bearish_count": 0,
        "engine_used": "Bilingual Financial Lexicon (ID + EN)",
        "ai_summary": "",
        "articles": [
            {
                "title": "BBCA cetak rekor laba bersih dan dividen meningkat",
                "source": "CNBC Indonesia",
                "origin": "Google News RSS",
                "link": "https://example.com/1",
                "date_str": "2026-12-27 10:00",
                "age_days": 0.8,
                "recency_weight": 0.86,
                "score": 0.78,
                "label": "Bullish",
                "keywords": "rekor laba, dividen",
            }
        ],
    }


def _mock_macro(ticker: str, stock_df: pd.DataFrame):
    return {
        "available": True,
        "benchmark_symbol": "^JKSE",
        "benchmark_label": "IHSG (IDX)",
        "regime": "Bullish / Risk-On",
        "regime_color": "green",
        "regime_detail": "IHSG berada di atas EMA-50.",
        "beta": 0.91,
        "benchmark_return_30d": 2.4,
        "correlations": pd.DataFrame(
            [
                {"Aset Makro": "IHSG (IDX)", "Simbol": "^JKSE", "Korelasi 90H": 0.72, "Perubahan 1B (%)": 2.4, "Interpretasi": "Bergerak searah secara kuat."},
                {"Aset Makro": "Kurs USD/IDR", "Simbol": "USDIDR=X", "Korelasi 90H": -0.41, "Perubahan 1B (%)": -0.6, "Interpretasi": "Cenderung tertekan saat Rupiah melemah."},
            ]
        ),
    }


def _mock_peers(ticker: str, peer_tickers: tuple[str, ...], usdidr_rate: float = 16200.0):
    return pd.DataFrame(
        [
            {"Ticker": "BBCA.JK", "Nama": "Bank Central Asia", "Harga": 9850.0, "Market Cap": "Rp 1.210 T", "P/E (x)": 22.1, "PBV (x)": 4.55, "ROE (%)": 21.0, "Net Margin (%)": 48.2, "DER (x)": 0.05, "Div Yield (%)": 3.1, "Return 1T (%)": 8.2},
            {"Ticker": "BBRI.JK", "Nama": "Bank Rakyat Indonesia", "Harga": 4850.0, "Market Cap": "Rp 735 T", "P/E (x)": 12.1, "PBV (x)": 2.3, "ROE (%)": 19.5, "Net Margin (%)": 35.1, "DER (x)": 0.25, "Div Yield (%)": 6.4, "Return 1T (%)": -4.2},
            {"Ticker": "MEDIAN PEERS", "Nama": "Benchmark Sektor", "Harga": None, "Market Cap": "-", "P/E (x)": 12.1, "PBV (x)": 2.3, "ROE (%)": 19.5, "Net Margin (%)": 35.1, "DER (x)": 0.25, "Div Yield (%)": 6.4, "Return 1T (%)": -4.2},
        ]
    )


def test_all_six_pages_render_without_exception():
    pages = [
        "app_pages/overview_forecast.py",
        "app_pages/backtest_seasonality.py",
        "app_pages/technical_flow.py",
        "app_pages/profile_news.py",
        "app_pages/equity_research.py",
        "app_pages/watchlist_scanner.py",
    ]

    with (
        patch("mimetypes.MimeTypes.read_windows_registry", return_value=None),
        patch("src.pipeline.fetch_price_history", side_effect=_mock_price_history),
        patch("src.pipeline.get_macro_closes", return_value=pd.DataFrame()),
        patch("src.pipeline.fetch_company_fundamentals", side_effect=_mock_fundamentals),
        patch("src.pipeline.fetch_and_score_news", side_effect=_mock_news),
        patch("src.pipeline.analyze_macro_and_correlations", side_effect=_mock_macro),
        patch("src.equity_research.fetch_peer_comparison", side_effect=_mock_peers),
    ):
        at = AppTest.from_file(ROOT_DIR / "streamlit_app.py", default_timeout=45).run()
        assert not at.exception, f"Default page raised: {at.exception}"

        for page_path in pages:
            at.switch_page(page_path).run()
            assert not at.exception, f"Page {page_path} raised: {at.exception}"
