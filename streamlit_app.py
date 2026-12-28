"""Equora — Forecast Saham, Swing Decision & Equity Research Suite (Entrypoint)."""

from __future__ import annotations

import streamlit as st

from src.constants import IDX_PRESETS, US_PRESETS

st.set_page_config(
    page_title="Equora — Forecast & Equity Research",
    page_icon=":material/candlestick_chart:",
    layout="wide",
)

# Initialize shared session state once
if "market_mode" not in st.session_state:
    st.session_state.market_mode = "Auto"
if "selected_ticker" not in st.session_state:
    st.session_state.selected_ticker = "BBCA.JK"
if "ticker_input_box" not in st.session_state:
    st.session_state.ticker_input_box = st.session_state.selected_ticker
if "hist_period" not in st.session_state:
    st.session_state.hist_period = "2y"
if "forecast_horizon" not in st.session_state:
    st.session_state.forecast_horizon = 30
if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = ""
if "show_ema_lines" not in st.session_state:
    st.session_state.show_ema_lines = True
if "show_bb_lines" not in st.session_state:
    st.session_state.show_bb_lines = False
if "show_individual_models" not in st.session_state:
    st.session_state.show_individual_models = False

# Handle pending ticker switch from Watchlist Scanner
if "pending_ticker_switch" in st.session_state:
    st.session_state.selected_ticker = st.session_state.pop("pending_ticker_switch")
    st.session_state.ticker_input_box = st.session_state.selected_ticker


def _apply_preset_callback() -> None:
    choice = st.session_state.get("preset_picker")
    if choice and choice != "(Pilih preset...)":
        st.session_state.selected_ticker = choice
        st.session_state.ticker_input_box = choice


def _apply_text_callback() -> None:
    val = (st.session_state.get("ticker_input_box") or "").strip().upper()
    if val:
        st.session_state.selected_ticker = val


with st.sidebar:
    st.markdown("### :material/candlestick_chart: Equora")
    st.caption("Forecast multi-model, keputusan swing, & equity research.")

    st.segmented_control(
        "Pasar saham",
        options=["Auto", "IDX (Indonesia)", "US / Global"],
        format_func=lambda x: {"Auto": "Auto", "IDX (Indonesia)": "IDX", "US / Global": "US"}[x],
        key="market_mode",
        width="stretch",
        help="Auto: deteksi otomatis • IDX: Bursa Efek Indonesia (.JK) • US: Bursa Amerika",
    )

    if st.session_state.market_mode == "IDX (Indonesia)":
        preset_opts = ["(Pilih preset...)"] + IDX_PRESETS
    elif st.session_state.market_mode == "US / Global":
        preset_opts = ["(Pilih preset...)"] + US_PRESETS
    else:
        preset_opts = ["(Pilih preset...)"] + IDX_PRESETS + US_PRESETS

    st.selectbox(
        "Preset emiten populer",
        options=preset_opts,
        index=0,
        key="preset_picker",
        on_change=_apply_preset_callback,
    )

    st.text_input(
        "Cari kode saham (otomatis)",
        key="ticker_input_box",
        placeholder="BBCA, BBRI.JK, NVDA, AAPL",
        help="Ketik kode saham langsung dari Yahoo Finance. Untuk saham Indonesia cukup 4 huruf seperti BBCA.",
        on_change=_apply_text_callback,
    )
    if (st.session_state.get("ticker_input_box") or "").strip().upper():
        st.session_state.selected_ticker = st.session_state["ticker_input_box"].strip().upper()

    st.selectbox(
        "Periode data historis",
        options=["1y", "2y", "5y"],
        format_func=lambda x: {"1y": "1 tahun", "2y": "2 tahun (Disarankan)", "5y": "5 tahun"}[x],
        key="hist_period",
    )

    st.segmented_control(
        "Horizon forecast",
        options=[5, 10, 20, 30],
        format_func=lambda x: f"{x}H",
        key="forecast_horizon",
        width="stretch",
        help="Jumlah hari bursa ke depan untuk prediksi dan simulasi risiko.",
    )

    with st.expander("Pengaturan lanjutan & AI", icon=":material/tune:"):
        st.toggle("Tampilkan EMA 20 & EMA 50", key="show_ema_lines")
        st.toggle("Tampilkan Bollinger Bands (20, 2)", key="show_bb_lines")
        st.toggle("Tampilkan garis model individual", key="show_individual_models")
        st.text_input(
            "Gemini API key (opsional)",
            type="password",
            key="gemini_api_key",
            help="Jika diisi, ringkasan sentimen berita diperkuat Gemini 2.5 Flash. Jika kosong, memakai kamus finansial ID+EN gratis.",
        )
        if st.button("Muat ulang data terbaru", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    st.caption(
        ":material/info: Data otomatis dari Yahoo Finance & Google News RSS. "
        "Alat bantu riset & edukasi — bukan saran investasi berlisensi."
    )

# Multi-page navigation across 6 concise tabs so all stay visible in top bar
page = st.navigation(
    [
        st.Page(
            "app_pages/overview_forecast.py",
            title="Forecast",
            icon=":material/candlestick_chart:",
            url_path="overview",
            default=True,
            help="Keputusan swing, risiko, probabilitas naik/turun, chart candlestick + forecast, kalkulator lot, & skenario.",
        ),
        st.Page(
            "app_pages/backtest_seasonality.py",
            title="Backtest & Musiman",
            icon=":material/query_stats:",
            url_path="backtest-seasonality",
            help="Evaluasi akurasi walk-forward backtesting tiap model dan deteksi pola musiman bulanan (heatmap & win-rate).",
        ),
        st.Page(
            "app_pages/technical_flow.py",
            title="Teknikal & Makro",
            icon=":material/monitoring:",
            url_path="technical-macro",
            help="Indikator RSI, MACD, Support/Resistance, deteksi akumulasi/distribusi volume, serta korelasi makro.",
        ),
        st.Page(
            "app_pages/profile_news.py",
            title="Profil & Berita",
            icon=":material/newspaper:",
            url_path="profile-news",
            help="Informasi pemilik/konglomerasi emiten, pembagian kepemilikan saham, insight bisnis, dan sentimen berita terkini.",
        ),
        st.Page(
            "app_pages/equity_research.py",
            title="Equity Research",
            icon=":material/account_balance:",
            url_path="equity-research",
            help="Laporan keuangan multi-tahun, DuPont ROE, perbandingan kompetitor, valuasi DCF/Earnings, Football Field chart, & ekspor laporan lomba.",
        ),
        st.Page(
            "app_pages/watchlist_scanner.py",
            title="Scanner",
            icon=":material/radar:",
            url_path="watchlist-scanner",
            help="Pindai beberapa saham sekaligus untuk membandingkan potensi upside, tingkat risiko, arus uang, & rekomendasi swing.",
        ),
    ],
    position="top",
)

page.run()
