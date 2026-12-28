"""Page 4: Company Profile, Ownership Breakdown ('Punya Siapa?') & Live News Sentiment Feed."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_ownership_donut_option
from src.data_loader import format_currency
from src.pipeline import get_active_analysis
from src.ui_components import render_stock_header

res = get_active_analysis()
ticker = res["ticker"]
fund = res["fundamentals"]
curr = fund["currency"]
fm = fund["metrics"]
own = fund["ownership"]
sentiment = res["sentiment_info"]

render_stock_header(res, "Profil emiten, struktur kepemilikan saham, & sentimen berita", ":material/newspaper:")

# Numeric KPI Row — crisp values that never truncate
m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Kapitalisasi pasar",
    format_currency(fm.get("market_cap"), curr, compact=True),
    icon=":material/account_balance_wallet:",
    border=True,
    height="stretch",
)
m2.metric(
    "Porsi pengendali / insider",
    f"{own['controller_insider_pct']:.1f}%",
    icon=":material/shield_person:",
    border=True,
    height="stretch",
)
m3.metric(
    "Publik / free float",
    f"{own['public_float_pct']:.1f}%",
    icon=":material/groups:",
    border=True,
    height="stretch",
)
m4.metric(
    "Dividend yield",
    f"{fm['dividend_yield_pct']:.2f}%" if fm.get("dividend_yield_pct") is not None else "-",
    icon=":material/payments:",
    border=True,
    height="stretch",
)

# Wrapping Company Identity & Highlights Card (never clipped like narrow metrics)
with st.container(border=True):
    st.subheader("Identitas emiten & pemilik utama", icon=":material/apartment:")
    id_table = {
        "Nama Perusahaan": fund["company_name"],
        "Grup / Pemilik Utama": fund["owner_group"],
        "Pemegang Saham Pengendali": fund["controller"],
        "Sektor & Industri": f"{fund['sector']} — {fund['industry']}",
        "Negara": fund["country"],
    }
    if fund.get("website"):
        id_table["Situs Resmi"] = f"[{fund['website']}]({fund['website']})"
    st.table(id_table, border="horizontal", alt=f"Identitas dan pemilik utama {ticker}")

    st.markdown("**Insight kunci perusahaan:**")
    for insight in fund.get("insights", []):
        st.markdown(f"- :material/check_circle: {insight}")

    if fund.get("summary"):
        with st.expander("Deskripsi lengkap bisnis perusahaan", icon=":material/description:"):
            st.write(fund["summary"])

# Ownership Breakdown ("Saham ini punya siapa?")
col_own_chart, col_own_tbl = st.columns([1.0, 1.35])
with col_own_chart:
    with st.container(border=True, height="stretch"):
        st.subheader("Pembagian kepemilikan saham", icon=":material/pie_chart:")
        st.echarts_chart(
            build_ownership_donut_option(own),
            height=300,
            alt=f"Diagram pembagian kepemilikan saham {ticker}",
        )
        st.caption(f"Sumber: {own['source_note']}. Angka referensi mengikuti keterbukaan informasi terbaru.")

with col_own_tbl:
    with st.container(border=True, height="stretch"):
        st.subheader("Pemegang saham institusi terbesar", icon=":material/groups:")
        if fund.get("institutional_holders"):
            ih_df = pd.DataFrame(fund["institutional_holders"]).copy()
            col_cfg = {}
            if "pctHeld" in ih_df.columns:
                ih_df["pctHeld"] = pd.to_numeric(ih_df["pctHeld"], errors="coerce") * 100.0
                col_cfg["pctHeld"] = st.column_config.NumberColumn("Porsi (%)", format="%.2f%%")
            if "pctChange" in ih_df.columns:
                ih_df["pctChange"] = pd.to_numeric(ih_df["pctChange"], errors="coerce") * 100.0
                col_cfg["pctChange"] = st.column_config.NumberColumn("Perubahan (%)", format="%+.2f%%")
            if "Shares" in ih_df.columns:
                col_cfg["Shares"] = st.column_config.NumberColumn("Saham", format="compact")
            if "Value" in ih_df.columns:
                col_cfg["Value"] = st.column_config.NumberColumn("Nilai", format="compact")
            st.dataframe(
                ih_df,
                hide_index=True,
                column_config=col_cfg,
                alt=f"Pemegang saham institusi terbesar {ticker}",
            )
        else:
            st.info(
                "Rincian daftar reksa dana / institusi tidak dilaporkan terpisah oleh Yahoo Finance untuk emiten ini. "
                "Lihat ringkasan pengendali utama pada kartu di atas."
            )

# Live News & Sentiment Feed
with st.container(border=True):
    st.subheader("Berita terkini & analisis sentimen", icon=":material/breaking_news:")
    n1, n2, n3, n4 = st.columns(4)
    n1.metric(
        "Sentimen agregat",
        f"{sentiment['aggregate_score']:+.2f}",
        delta=sentiment["overall_label"].split(" ")[0],
        delta_color=sentiment["badge_color"] if sentiment["badge_color"] in ("green", "red") else "off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    n2.metric("Berita Bullish", str(sentiment["bullish_count"]), border=True, height="stretch")
    n3.metric("Berita Netral", str(sentiment["neutral_count"]), border=True, height="stretch")
    n4.metric("Berita Bearish", str(sentiment["bearish_count"]), border=True, height="stretch")
    st.caption(f"Engine sentimen: {sentiment['engine_used']} • Confidence bobot waktu: {sentiment['confidence']:.2f}")

    if sentiment.get("ai_summary"):
        st.info(sentiment["ai_summary"], title="Ringkasan sentimen Gemini AI", icon=":material/auto_awesome:")

    articles = sentiment.get("articles", [])
    if not articles:
        st.info("Belum ditemukan berita terbaru untuk kode saham ini (atau sedang offline).")
    else:
        filter_sent = st.segmented_control(
            "Filter sentimen berita",
            options=["Semua", "Bullish", "Netral", "Bearish"],
            default="Semua",
            key="news_sent_filter",
        )
        filtered = articles if filter_sent in (None, "Semua") else [a for a in articles if a["label"] == filter_sent]
        if filtered:
            news_df = pd.DataFrame(
                [
                    {
                        "Tanggal": a["date_str"],
                        "Sentimen": a["label"],
                        "Skor": a["score"],
                        "Judul Berita": a["title"],
                        "Sumber": a["source"],
                        "Kata Kunci": a["keywords"],
                        "Tautan": a["link"],
                    }
                    for a in filtered
                ]
            )
            st.dataframe(
                news_df,
                hide_index=True,
                column_config={
                    "Skor": st.column_config.NumberColumn(format="%+.2f"),
                    "Tautan": st.column_config.LinkColumn("Baca", display_text="Buka"),
                },
                alt=f"Daftar berita terbaru dan skor sentimen untuk {ticker}",
            )
        else:
            st.caption(f"Tidak ada berita dengan kategori **{filter_sent}**.")
