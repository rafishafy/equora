"""Page 4: Profil Perusahaan ('Punya Siapa?'), Pembagian Kepemilikan & Suasana Berita Terkini."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_ownership_donut_option
from src.data_loader import format_currency
from src.pipeline import get_active_analysis
from src.ui_components import (
    hl,
    render_card_header,
    render_insight_paragraph,
    render_obscura_footer,
    render_pixel_cloud_divider,
    render_stock_header,
)

res = get_active_analysis()
ticker = res["ticker"]
fund = res["fundamentals"]
curr = fund["currency"]
fm = fund["metrics"]
own = fund["ownership"]
sentiment = res["sentiment_info"]

render_stock_header(
    res,
    "PROFIL & BERITA",
    f"Kenali siapa pemilik utama {ticker}, bagaimana pembagian kepemilikan sahamnya, serta suasana berita pasar terbaru.",
)

# Ownership & Scale KPIs
m1, m2, m3, m4 = st.columns(4)
with m1.container(border=True, height="stretch", key="card_pn_kpi_1"):
    st.metric(
        "Nilai total perusahaan",
        format_currency(fm.get("market_cap"), curr, compact=True),
        help="Market Cap: total nilai seluruh lembar saham perusahaan di bursa saat ini.",
        border=False,
    )
with m2.container(border=True, height="stretch", key="card_pn_kpi_2"):
    st.metric(
        "Porsi pemilik utama",
        f"{own['controller_insider_pct']:.1f}%",
        help="Persentase saham yang dipegang pemegang saham pengendali atau jajaran manajemen.",
        border=False,
    )
with m3.container(border=True, height="stretch", key="card_pn_kpi_3"):
    st.metric(
        "Porsi masyarakat (Publik)",
        f"{own['public_float_pct']:.1f}%",
        help="Free float: porsi saham yang beredar dan diperjualbelikan bebas oleh investor publik.",
        border=False,
    )
with m4.container(border=True, height="stretch", key="card_pn_kpi_4"):
    st.metric(
        "Bagi hasil dividen",
        f"{fm['dividend_yield_pct']:.2f}%" if fm.get("dividend_yield_pct") is not None else "-",
        help="Dividend Yield: perkiraan persentase uang tunai dividen tahunan dibanding harga saham.",
        border=False,
    )

# Company Identity & Highlights Card
with st.container(border=True, key="card_pn_id"):
    render_card_header(
        "Pemilik utama:",
        "building",
        highlight=fund["owner_group"],
        highlight_tone="blue",
    )
    id_table = {
        "Nama Perusahaan": fund["company_name"],
        "Grup / Pemilik Utama": fund["owner_group"],
        "Pemegang Saham Pengendali": fund["controller"],
        "Bidang Usaha": f"{fund['sector']} ({fund['industry']})",
        "Negara": fund["country"],
    }
    if fund.get("website"):
        id_table["Situs Resmi"] = f"[{fund['website']}]({fund['website']})"
    st.table(id_table, border="horizontal", alt=f"Identitas dan pemilik utama {ticker}")

    st.markdown("**Fakta penting & keunggulan bisnis:**")
    for insight in fund.get("insights", []):
        if ":" in insight:
            head_part, rest_part = insight.split(":", 1)
            st.markdown(f"- **{head_part.strip()}:**{rest_part}")
        else:
            st.markdown(f"- **{insight}**")

    if fund.get("summary"):
        with st.expander("Baca deskripsi lengkap profil bisnis perusahaan"):
            st.write(fund["summary"])

# Ownership Breakdown Charts & Institutions
col_own_chart, col_own_tbl = st.columns([1.0, 1.35])
with col_own_chart:
    with st.container(border=True, height="stretch", key="card_pn_donut"):
        render_card_header("Pembagian porsi kepemilikan")
        st.echarts_chart(
            build_ownership_donut_option(own),
            height=300,
            alt=f"Diagram pembagian kepemilikan saham {ticker}",
        )
        st.caption(f"Sumber: {own['source_note']}. Angka referensi mengikuti keterbukaan informasi terbaru.")

with col_own_tbl:
    with st.container(border=True, height="stretch", key="card_pn_inst"):
        render_card_header("Investor institusi / reksa dana terbesar")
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
                col_cfg["Shares"] = st.column_config.NumberColumn("Jumlah Saham", format="compact")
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
                "Daftar rinci reksa dana atau institusi tidak dilaporkan terpisah oleh Yahoo Finance untuk emiten ini. "
                "Lihat informasi pengendali utama pada kartu di atas."
            )

render_pixel_cloud_divider()

# Live News & Sentiment Feed
with st.container(border=True, key="card_pn_news"):
    render_card_header(
        "Suasana berita terkini:",
        highlight=sentiment["overall_label"],
        highlight_tone=sentiment["badge_color"],
    )
    mood_word = sentiment["overall_label"].split(" ")[0]
    sent_tone = sentiment["badge_color"] if sentiment["badge_color"] in ("green", "red", "blue", "orange") else "ink"
    bull_txt = f"{sentiment['bullish_count']} berita positif"
    neut_txt = f"{sentiment['neutral_count']} netral"
    bear_txt = f"{sentiment['bearish_count']} berita negatif"
    render_insight_paragraph(
        f"Secara keseluruhan, suasana berita terbaru bernada {hl(sentiment['overall_label'], sent_tone)}: "
        f"tercatat {hl(bull_txt, 'green')}, {hl(neut_txt, 'ink')}, dan {hl(bear_txt, 'red')}."
    )

    n1, n2, n3, n4 = st.columns(4)
    n1.metric(
        "Skor suasana berita",
        f"{sentiment['aggregate_score']:+.2f}",
        delta=mood_word,
        delta_color=sentiment["badge_color"] if sentiment["badge_color"] in ("green", "red") else "off",
        delta_arrow="off",
        help="Rentang -1.00 (sangat negatif) sampai +1.00 (sangat positif), dengan bobot lebih besar pada berita terbaru.",
        border=False,
    )
    n2.metric("Berita positif", str(sentiment["bullish_count"]), border=False)
    n3.metric("Berita netral", str(sentiment["neutral_count"]), border=False)
    n4.metric("Berita negatif", str(sentiment["bearish_count"]), border=False)

    st.caption(f"Mesin pembaca sentimen: {sentiment['engine_used']} • Tingkat keyakinan: {sentiment['confidence']:.2f}")

    if sentiment.get("ai_summary"):
        st.info(sentiment["ai_summary"], title="Ringkasan sentimen Gemini AI")

    articles = sentiment.get("articles", [])
    if not articles:
        st.info("Belum ditemukan berita terbaru untuk kode saham ini (atau sedang offline).")
    else:
        filter_sent = st.segmented_control(
            "Saring berita berdasarkan nada",
            options=["Semua", "Bullish", "Netral", "Bearish"],
            format_func=lambda x: {
                "Semua": "Semua",
                "Bullish": "Positif",
                "Netral": "Netral",
                "Bearish": "Negatif",
            }[x],
            default="Semua",
            key="news_sent_filter",
        )
        filtered = articles if filter_sent in (None, "Semua") else [a for a in articles if a["label"] == filter_sent]
        if filtered:
            news_df = pd.DataFrame(
                [
                    {
                        "Tanggal": a["date_str"],
                        "Nada": {"Bullish": "Positif", "Bearish": "Negatif"}.get(a["label"], a["label"]),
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
            st.caption("Tidak ada berita pada kategori yang dipilih.")

render_obscura_footer()
