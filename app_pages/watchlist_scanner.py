"""Page 6: Pencari Saham (Multi-Stock Watchlist Scanner) dengan Ranking Visual & Lompat Cepat."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_scanner_upside_chart
from src.constants import SCANNER_WATCHLISTS
from src.data_loader import normalize_ticker
from src.pipeline import run_quick_scan_ticker
from src.ui_components import (
    hl,
    inject_obscura_theme,
    render_card_header,
    render_insight_paragraph,
    render_obscura_footer,
    render_section_intro,
)

inject_obscura_theme()

render_section_intro(
    "PENCARI SAHAM OTOMATIS",
    "Bandingkan Banyak Saham",
    "Sekaligus",
    "Pilih daftar saham populer atau ketik kode saham incaran Anda. Equora Research langsung meranking potensi naik, risiko, dan rekomendasinya.",
)

with st.container(border=True, key="card_sc_ctrl"):
    render_card_header("Pengaturan pemindaian daftar saham", "radar")
    c1, c2 = st.columns([1.4, 1.0])
    group_name = c1.selectbox(
        "Pilih daftar saham untuk dipindai",
        options=list(SCANNER_WATCHLISTS.keys()) + ["Kustom (ketik sendiri)"],
        key="scanner_group",
    )
    scan_horizon = c2.segmented_control(
        "Prediksi berapa hari kerja?",
        options=[10, 20, 30],
        format_func=lambda x: f"{x}H",
        default=20,
        key="scanner_horizon",
        width="stretch",
    )

    if group_name == "Kustom (ketik sendiri)":
        raw_list = st.text_input(
            "Masukkan kode saham dipisahkan koma",
            value="BBCA, BBRI, TLKM, ASII, NVDA",
            key="scanner_custom_input",
        )
        tickers_to_scan = [
            normalize_ticker(t, market_mode="Auto")
            for t in raw_list.split(",")
            if t.strip()
        ]
    else:
        tickers_to_scan = list(SCANNER_WATCHLISTS[group_name])
        st.caption(f"Daftar emiten ({len(tickers_to_scan)}): {', '.join(tickers_to_scan)}")

    scan_btn = st.button(
        "Mulai pindai daftar saham",
        type="primary",
        width="content",
    )

if scan_btn and tickers_to_scan:
    results: list[dict] = []
    progress = st.progress(0.0, text="Memulai pemindaian daftar saham...")
    h_val = int(scan_horizon or 20)
    for idx, sym in enumerate(tickers_to_scan, start=1):
        progress.progress(idx / len(tickers_to_scan), text=f"Memeriksa {sym} ({idx}/{len(tickers_to_scan)})...")
        row = run_quick_scan_ticker(sym, horizon=h_val)
        if row is not None:
            results.append(row)
    progress.empty()
    st.session_state["scanner_results"] = results
    st.session_state["scanner_last_horizon"] = h_val
    st.session_state["scanner_last_group"] = group_name

saved_results = st.session_state.get("scanner_results", [])
if saved_results:
    last_h = int(st.session_state.get("scanner_last_horizon", 20))
    last_grp = str(st.session_state.get("scanner_last_group", group_name))
    h_col = f"Target {last_h}H"
    scan_df = pd.DataFrame(saved_results).sort_values("Potensi (%)", ascending=False).reset_index(drop=True)

    if last_grp != group_name or last_h != int(scan_horizon or 20):
        st.caption(
            f"Menampilkan hasil terakhir (**{last_grp}**, {last_h}H). "
            "Klik **Mulai pindai daftar saham** untuk memperbarui sesuai pilihan baru."
        )

    # Highlighted quick takeaway + 4-card Paper-White Summary Row
    top_row = scan_df.iloc[0]
    top_ret = float(top_row["Potensi (%)"])
    top_tone = "green" if top_ret >= 0 else "red"
    avg_upside = float(scan_df["Potensi (%)"].mean())
    buy_cnt = int((scan_df["Keputusan"].isin(["Layak Swing Buy", "Accumulate", "Accumulate on Weakness"])).sum())

    with st.container(border=True, key="card_sc_summary"):
        render_card_header(
            "Sorotan hasil pemindaian:",
            highlight=f"{top_row['Ticker']} ({top_ret:+.2f}%)",
            highlight_tone=top_tone,
        )
        render_insight_paragraph(
            f"Dari {hl(f'{len(scan_df)} saham', 'ink')} yang diperiksa untuk {hl(f'{last_h} hari kerja', 'blue')}, "
            f"potensi tertinggi saat ini dipegang {hl(str(top_row['Ticker']), top_tone)} "
            f"({hl(f'{top_ret:+.2f}%', top_tone)}) dengan {hl(f'{buy_cnt} kandidat layak pantau', 'green')}."
        )

    s1, s2, s3, s4 = st.columns(4)
    with s1.container(border=True, height="stretch", key="card_sc_kpi_1"):
        st.metric("Saham diperiksa", str(len(scan_df)), border=False)
    with s2.container(border=True, height="stretch", key="card_sc_kpi_2"):
        st.metric(
            "Potensi tertinggi",
            str(top_row["Ticker"]),
            delta=f"{float(top_row['Potensi (%)']):+.2f}%",
            border=False,
        )
    with s3.container(border=True, height="stretch", key="card_sc_kpi_3"):
        st.metric(
            "Rata-rata potensi",
            f"{avg_upside:+.2f}%",
            border=False,
        )
    with s4.container(border=True, height="stretch", key="card_sc_kpi_4"):
        st.metric(
            "Kandidat layak pantau",
            f"{buy_cnt} / {len(scan_df)}",
            border=False,
        )

    with st.container(border=True, key="card_sc_chart"):
        render_card_header(
            f"Perbandingan perkiraan potensi ({last_grp} • {last_h}H)",
            subtitle="Batang hijau ke kanan = diperkirakan berpeluang naik • Batang merah ke kiri = diperkirakan berisiko turun.",
        )
        st.altair_chart(
            build_scanner_upside_chart(scan_df),
            alt="Grafik perbandingan potensi return forecast antar saham dalam watchlist",
        )

    with st.container(border=True, key="card_sc_tbl"):
        render_card_header(f"Peringkat hasil pemindaian ({len(scan_df)} saham)")
        st.dataframe(
            scan_df,
            hide_index=True,
            column_config={
                "Harga": st.column_config.NumberColumn(format="%,.2f"),
                h_col: st.column_config.NumberColumn(format="%,.2f"),
                "Potensi (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "RSI-14": st.column_config.NumberColumn(format="%.1f"),
                "P/E": st.column_config.NumberColumn(format="%.1f"),
                "PBV": st.column_config.NumberColumn(format="%.2f"),
            },
            alt="Tabel ranking hasil pemindaian watchlist saham",
        )

        # Quick jump to load scanned ticker into full dashboard
        col_pick, col_go = st.columns([2, 1], vertical_alignment="bottom")
        chosen_sym = col_pick.selectbox(
            "Pilih saham untuk dibuka analisis lengkapnya",
            options=scan_df["Ticker"].tolist(),
            key="scanner_open_sym",
        )
        if col_go.button("Buka analisis lengkap saham ini", width="stretch"):
            st.session_state["pending_ticker_switch"] = chosen_sym
            st.rerun()
else:
    with st.container(border=True, key="card_sc_empty"):
        st.info(
            "Pilih kelompok saham di atas lalu klik **Mulai pindai daftar saham** untuk melihat perbandingan cepat seluruh emiten."
        )

render_obscura_footer()
