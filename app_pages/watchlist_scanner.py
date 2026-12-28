"""Page 6: Multi-Stock Watchlist Scanner with visual ranking chart & quick jump."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_scanner_upside_chart
from src.constants import SCANNER_WATCHLISTS
from src.data_loader import normalize_ticker
from src.pipeline import run_quick_scan_ticker

st.title("Watchlist scanner", icon=":material/radar:")
st.caption("Pindai beberapa saham sekaligus untuk meranking potensi kenaikan, risiko, sifat musiman, arus uang, & rekomendasi swing.")

with st.container(border=True):
    c1, c2 = st.columns([1.4, 1.0])
    group_name = c1.selectbox(
        "Pilih daftar watchlist",
        options=list(SCANNER_WATCHLISTS.keys()) + ["Kustom (ketik sendiri)"],
        key="scanner_group",
    )
    scan_horizon = c2.segmented_control(
        "Horizon pemindaian",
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
        "Jalankan pemindaian watchlist",
        type="primary",
        icon=":material/play_arrow:",
        width="content",
    )

if scan_btn and tickers_to_scan:
    results: list[dict] = []
    progress = st.progress(0.0, text="Memulai pemindaian watchlist...")
    h_val = int(scan_horizon or 20)
    for idx, sym in enumerate(tickers_to_scan, start=1):
        progress.progress(idx / len(tickers_to_scan), text=f"Memindai {sym} ({idx}/{len(tickers_to_scan)})...")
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
            f":material/info: Menampilkan hasil terakhir (**{last_grp}**, {last_h}H). "
            "Klik **Jalankan pemindaian watchlist** untuk memperbarui sesuai pilihan baru."
        )

    # 4-card Scanner Summary Row
    top_row = scan_df.iloc[0]
    avg_upside = float(scan_df["Potensi (%)"].mean())
    buy_cnt = int((scan_df["Keputusan"].isin(["Layak Swing Buy", "Accumulate"])).sum())
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Emiten dipindai", str(len(scan_df)), border=True, height="stretch")
    s2.metric(
        "Top pick potensi",
        str(top_row["Ticker"]),
        delta=f"{float(top_row['Potensi (%)']):+.2f}%",
        border=True,
        height="stretch",
    )
    s3.metric(
        "Rata-rata potensi",
        f"{avg_upside:+.2f}%",
        border=True,
        height="stretch",
    )
    s4.metric(
        "Kandidat beli / accum.",
        f"{buy_cnt} / {len(scan_df)}",
        border=True,
        height="stretch",
    )

    with st.container(border=True):
        st.subheader(
            f"Perbandingan potensi return ({last_grp} • {last_h}H)",
            icon=":material/bar_chart:",
        )
        st.altair_chart(
            build_scanner_upside_chart(scan_df),
            alt="Grafik perbandingan potensi return forecast antar saham dalam watchlist",
        )

    with st.container(border=True):
        st.subheader(f"Hasil ranking watchlist ({len(scan_df)} emiten)", icon=":material/sort:")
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
            "Buka analisis lengkap untuk emiten",
            options=scan_df["Ticker"].tolist(),
            key="scanner_open_sym",
        )
        if col_go.button("Muat di sidebar", icon=":material/open_in_new:", width="stretch"):
            st.session_state["pending_ticker_switch"] = chosen_sym
            st.rerun()
else:
    st.info(
        "Pilih watchlist di atas lalu klik **Jalankan pemindaian watchlist** untuk melihat perbandingan cepat seluruh saham.",
        icon=":material/radar:",
    )
