"""Equora Research: Panduan Prediksi Saham, Keputusan Swing & Equity Research (Entrypoint)."""

from __future__ import annotations

import streamlit as st

from src.constants import IDX_PRESETS, US_PRESETS
from src.ui_components import inject_obscura_theme, render_sidebar_brand

st.set_page_config(
    page_title="Equora Research | Prediksi Saham & Valuasi",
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

inject_obscura_theme()


def _apply_preset_callback() -> None:
    choice = st.session_state.get("preset_picker")
    if choice and choice != "(Pilih contoh saham...)":
        st.session_state.selected_ticker = choice
        st.session_state.ticker_input_box = choice


def _apply_text_callback() -> None:
    val = (st.session_state.get("ticker_input_box") or "").strip().upper()
    if val:
        st.session_state.selected_ticker = val


with st.sidebar:
    render_sidebar_brand()
    st.caption("Prediksi saham, panduan beli/jual, & valuasi wajar dalam bahasa yang mudah dipahami siapa saja.")

    st.segmented_control(
        "Pilih bursa saham",
        options=["Auto", "IDX (Indonesia)", "US / Global"],
        format_func=lambda x: {"Auto": "Otomatis", "IDX (Indonesia)": "IDX", "US / Global": "US"}[x],
        key="market_mode",
        width="stretch",
        help="Otomatis: deteksi otomatis • IDX: Bursa Efek Indonesia (.JK) • US: Bursa Amerika",
    )

    if st.session_state.market_mode == "IDX (Indonesia)":
        preset_opts = ["(Pilih contoh saham...)"] + IDX_PRESETS
    elif st.session_state.market_mode == "US / Global":
        preset_opts = ["(Pilih contoh saham...)"] + US_PRESETS
    else:
        preset_opts = ["(Pilih contoh saham...)"] + IDX_PRESETS + US_PRESETS

    st.selectbox(
        "Contoh saham populer",
        options=preset_opts,
        index=0,
        key="preset_picker",
        on_change=_apply_preset_callback,
        help="Pilih cepat dari daftar saham populer Indonesia dan Amerika.",
    )

    st.text_input(
        "Ketik kode saham",
        key="ticker_input_box",
        placeholder="Contoh: BBCA, TLKM, NVDA, AAPL",
        help="Data ditarik otomatis dari Yahoo Finance. Untuk saham Indonesia cukup ketik 4 huruf seperti BBCA atau BBRI.",
        on_change=_apply_text_callback,
    )
    if (st.session_state.get("ticker_input_box") or "").strip().upper():
        st.session_state.selected_ticker = st.session_state["ticker_input_box"].strip().upper()

    st.selectbox(
        "Data riwayat yang dipelajari",
        options=["1y", "2y", "5y"],
        format_func=lambda x: {"1y": "1 tahun terakhir", "2y": "2 tahun (Disarankan)", "5y": "5 tahun terakhir"}[x],
        key="hist_period",
        help="Makin panjang riwayat data, makin banyak pola naik-turun masa lalu yang dipelajari model.",
    )

    st.segmented_control(
        "Prediksi berapa hari kerja?",
        options=[5, 10, 20, 30],
        format_func=lambda x: f"{x}H",
        key="forecast_horizon",
        width="stretch",
        help="Jumlah hari bursa (hari kerja Senin–Jumat) ke depan untuk prediksi harga dan simulasi risiko.",
    )

    with st.expander("Pengaturan garis grafik & AI", icon=":material/tune:"):
        st.toggle("Tampilkan garis rata-rata EMA 20 & 50", key="show_ema_lines")
        st.toggle("Tampilkan pita harga Bollinger (20, 2)", key="show_bb_lines")
        st.toggle("Tampilkan garis tiap model terpisah", key="show_individual_models")
        st.text_input(
            "Gemini API key (opsional)",
            type="password",
            key="gemini_api_key",
            help="Opsional: jika diisi, ringkasan berita diperkuat Gemini 2.5 Flash. Tanpa kunci ini tetap berjalan gratis.",
        )
        if st.button("Ambil data terbaru sekarang", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    st.caption(
        ":material/info: Data otomatis dari Yahoo Finance & Google News RSS. "
        "Alat bantu belajar & riset, bukan saran investasi berlisensi."
    )

# Multi-page navigation across 6 intuitive tabs
page = st.navigation(
    [
        st.Page(
            "app_pages/overview_forecast.py",
            title="Ringkasan & Prediksi",
            icon=":material/candlestick_chart:",
            url_path="overview",
            default=True,
            help="Kesimpulan cepat bahasa awam, peluang naik/turun, grafik prediksi, panduan titik beli/jual, & simulasi modal.",
        ),
        st.Page(
            "app_pages/backtest_seasonality.py",
            title="Akurasi & Pola Bulan",
            icon=":material/query_stats:",
            url_path="backtest-seasonality",
            help="Seberapa tepat tebakan model di masa lalu, kebiasaan saham per bulan (Jan–Des), & detail metodologi kuantitatif.",
        ),
        st.Page(
            "app_pages/technical_flow.py",
            title="Tren & Arus Uang",
            icon=":material/monitoring:",
            url_path="technical-macro",
            help="Cek suhu harga (RSI), arah tren, belanja/jualan investor besar, lantai/atap harga, serta pengaruh ekonomi global.",
        ),
        st.Page(
            "app_pages/profile_news.py",
            title="Profil & Berita",
            icon=":material/newspaper:",
            url_path="profile-news",
            help="Siapa pemilik saham ini, pembagian kepemilikan, keunggulan bisnis, dan suasana berita terbaru.",
        ),
        st.Page(
            "app_pages/equity_research.py",
            title="Valuasi & Lomba",
            icon=":material/account_balance:",
            url_path="equity-research",
            help="Apakah harga saham murah atau mahal, rapor keuangan, perbandingan pesaing, lab valuasi CAPM/DCF, & ekspor laporan lomba.",
        ),
        st.Page(
            "app_pages/watchlist_scanner.py",
            title="Pencari Saham",
            icon=":material/radar:",
            url_path="watchlist-scanner",
            help="Bandingkan beberapa saham sekaligus untuk melihat mana yang paling berpotensi dan aman.",
        ),
    ],
    position="top",
)

page.run()
