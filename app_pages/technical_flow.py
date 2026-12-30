"""Page 3: Kesehatan Tren Harga, Keluar-Masuk Uang Investor Besar, Lantai/Atap & Makro."""

from __future__ import annotations

import streamlit as st

from src.charts import build_cmf_volume_option, build_macd_option, build_rsi_option
from src.data_loader import format_currency
from src.pipeline import get_active_analysis
from src.ui_components import (
    escape_md_inline,
    hl,
    render_card_header,
    render_insight_paragraph,
    render_obscura_footer,
    render_pixel_cloud_divider,
    render_section_intro,
    render_stock_header,
)

res = get_active_analysis()
ticker = res["ticker"]
curr = res["fundamentals"]["currency"]
feat_df = res["feat_df"]
sr_info = res["sr_info"]
flow = res["flow_info"]
macro = res["macro_info"]

last = feat_df.iloc[-1]
last_px = float(last["Close"])
ema20 = float(last["ema_20"])
ema50 = float(last["ema_50"])
rsi = float(last["rsi_14"])
atr_pct = float(last["atr_pct"]) * 100.0
bb_pct = float(last["bb_pct_b"])

render_stock_header(
    res,
    "TREN & ARUS UANG",
    f"Cek suhu harga {ticker}, apakah investor besar sedang belanja atau jualan, serta pengaruh IHSG, kurs, emas, dan minyak.",
)

# 4 Everyday Price Health Checks
if rsi > 70:
    rsi_tag, rsi_col = "Terlalu panas", "red"
elif rsi < 30:
    rsi_tag, rsi_col = "Terlalu murah", "green"
else:
    rsi_tag, rsi_col = "Normal / sehat", "off"

if last_px >= ema20 >= ema50:
    trend_lbl = "Tren Naik"
elif last_px < ema20 < ema50:
    trend_lbl = "Tren Turun"
else:
    trend_lbl = "Mendatar"

if bb_pct >= 0.85:
    bb_lbl = "Dekat atap pita"
elif bb_pct <= 0.15:
    bb_lbl = "Dekat lantai pita"
else:
    bb_lbl = "Di tengah pita"

t1, t2, t3, t4 = st.columns(4)
with t1.container(border=True, height="stretch", key="card_tf_kpi_1"):
    st.metric(
        "Suhu harga (RSI-14)",
        f"{rsi:.1f}",
        delta=rsi_tag,
        delta_color=rsi_col,
        delta_arrow="off",
        help="Skala 0 sampai 100. Di atas 70 = terlalu panas (rawan turun sebentar); di bawah 30 = jenuh jual (mulai murah).",
        border=False,
    )
with t2.container(border=True, height="stretch", key="card_tf_kpi_2"):
    st.metric(
        "Arah tren utama",
        trend_lbl,
        delta=f"{(last_px / max(ema50, 1e-6) - 1.0) * 100:+.1f}% vs EMA-50",
        delta_color="off",
        delta_arrow="off",
        help="Membandingkan harga hari ini terhadap rata-rata 20 hari dan 50 hari terakhir (EMA).",
        border=False,
    )
with t3.container(border=True, height="stretch", key="card_tf_kpi_3"):
    st.metric(
        "Ayunan harga harian",
        format_currency(float(last["atr_14"]), curr),
        delta=f"±{atr_pct:.2f}% per hari",
        delta_color="off",
        delta_arrow="off",
        help="ATR-14: rata-rata lebar naik-turun harga saham ini dalam satu hari perdagangan.",
        border=False,
    )
with t4.container(border=True, height="stretch", key="card_tf_kpi_4"):
    st.metric(
        "Posisi di pita harga",
        f"{bb_pct:.2f}",
        delta=bb_lbl,
        delta_color="off",
        delta_arrow="off",
        help="Bollinger %B: 0.00 berarti menyentuh batas bawah pita harga, 1.00 berarti menyentuh batas atas.",
        border=False,
    )

# Big Money Flow & Volume Anomalies (8-bit pixel wave icon replacing smooth black waves icon!)
obv_raw = str(flow["obv_trend"])
if "Akumulasi" in obv_raw:
    obv_short, obv_delta, obv_color, obv_arrow = "Banyak belanja", "OBV menanjak", "green", "up"
elif "Distribusi" in obv_raw:
    obv_short, obv_delta, obv_color, obv_arrow = "Banyak jualan", "OBV melemah", "red", "down"
else:
    obv_short, obv_delta, obv_color, obv_arrow = "Seimbang", "OBV mendatar", "off", "off"

flow_tone = flow["badge_color"] if flow["badge_color"] in ("green", "red", "blue", "orange") else "ink"
with st.container(border=True, key="card_tf_flow"):
    render_card_header(
        "Arus uang investor besar:",
        "coin",
        highlight=flow["status"],
        highlight_tone=flow["badge_color"],
    )
    cmf_txt = f"{flow['cmf_20']:+.3f}"
    render_insight_paragraph(
        f"Status utama: {hl(flow['status'], flow_tone)} &bull; "
        f"Skor arus uang CMF-20: {hl(cmf_txt, 'blue')}. "
        f"{escape_md_inline(flow['explanation'])}"
    )

    f1, f2, f3, f4 = st.columns(4)
    f1.metric(
        "Skor arus uang (CMF-20)",
        f"{flow['cmf_20']:+.3f}",
        help="Di atas 0 = uang masuk (akumulasi); di bawah 0 = uang keluar (tekanan jual).",
        border=False,
    )
    f2.metric(
        "Arah volume (OBV 20H)",
        obv_short,
        delta=obv_delta,
        delta_color=obv_color,
        delta_arrow=obv_arrow,
        border=False,
    )
    f3.metric(
        "Volume naik vs turun",
        f"{flow['up_down_vol_ratio']:.2f}x",
        help="Jika > 1.0x artinya transaksi saat harga naik lebih ramai daripada saat harga turun.",
        border=False,
    )
    f4.metric(
        "Anomali keramaian",
        f"{flow['latest_vol_zscore']:+.2f}",
        help="Volume Z-Score: nilai di atas +1.8 menandakan transaksi hari itu jauh lebih ramai dari biasanya.",
        border=False,
    )

    if flow["spike_dates"]:
        st.caption(f"Tanggal lonjakan transaksi luar biasa terbaru: {', '.join(flow['spike_dates'])}")

    st.caption("Grafik arus uang masuk/keluar (CMF-20): area di atas garis 0 berarti tekanan beli lebih kuat.")
    st.echarts_chart(build_cmf_volume_option(feat_df), height=225, alt=f"Grafik arus uang CMF-20 untuk {ticker}")

# Momentum Charts (RSI & MACD)
c_rsi, c_macd = st.columns(2)
with c_rsi:
    with st.container(border=True, key="card_tf_rsi"):
        render_card_header(
            "Grafik suhu harga (RSI-14)",
            subtitle="Di atas garis merah 70 = terlalu panas (rawan koreksi) • Di bawah garis hijau 30 = mulai diskon.",
        )
        st.echarts_chart(build_rsi_option(feat_df), height=260, alt=f"Grafik RSI 14 untuk {ticker}")

with c_macd:
    with st.container(border=True, key="card_tf_macd"):
        render_card_header(
            "Grafik dorongan tren (MACD)",
            subtitle="Batang hijau yang membesar menandakan dorongan naik menguat • Batang merah menandakan tekanan turun.",
        )
        st.echarts_chart(build_macd_option(feat_df), height=260, alt=f"Grafik MACD untuk {ticker}")

render_pixel_cloud_divider()

render_section_intro(
    "BATAS HARGA & EKONOMI GLOBAL",
    "Lantai Penahan &",
    "Cuaca Pasar",
    "Ketahui di harga berapa pembeli biasanya berjaga, serta sensitivitas saham ini terhadap IHSG, dolar, emas, dan minyak.",
)

# Floor/Ceiling Prices & Macro Weather
sr_col, mac_col = st.columns([0.95, 1.35])
with sr_col:
    with st.container(border=True, height="stretch", key="card_tf_sr"):
        render_card_header(
            "Lantai (Support) & atap harga (Resistance)",
            subtitle="Lantai = area harga yang sering menahan penurunan • Atap = area yang sering menahan kenaikan.",
        )
        st.table(
            {
                "Atap Kuat (Resistance 2)": format_currency(sr_info["resistances"][1] if len(sr_info["resistances"]) > 1 else None, curr),
                "Atap Terdekat (Resistance 1)": format_currency(sr_info["nearest_resistance"], curr),
                "Titik Tengah 20 Hari (Pivot)": format_currency(sr_info["pivot"], curr),
                "Harga Saat Ini": format_currency(last_px, curr),
                "Lantai Terdekat (Support 1)": format_currency(sr_info["nearest_support"], curr),
                "Lantai Kuat (Support 2)": format_currency(sr_info["supports"][1] if len(sr_info["supports"]) > 1 else None, curr),
            },
            border="horizontal",
            alt=f"Level lantai support, pivot, dan atap resistance untuk {ticker}",
        )

with mac_col:
    with st.container(border=True, height="stretch", key="card_tf_macro"):
        render_card_header(
            "Cuaca pasar & ekonomi global:",
            highlight=macro["regime"].split(" / ")[0],
            highlight_tone=macro["regime_color"],
        )
        with st.container(horizontal=True):
            st.badge(f"{macro['benchmark_label']}: {macro['regime']}", color=macro["regime_color"])
            if macro["beta"] is not None:
                st.badge(f"Sensitivitas pasar (Beta): {macro['beta']:.2f}x", color="blue")
        render_insight_paragraph(escape_md_inline(macro["regime_detail"]))
        st.caption(
            "Korelasi mendekati +1.00 = bergerak searah • Mendekati -1.00 = bergerak berlawanan • Dekat 0 = tidak terlalu berkaitan."
        )
        if macro["available"] and not macro["correlations"].empty:
            st.dataframe(
                macro["correlations"],
                hide_index=True,
                column_config={
                    "Korelasi 90H": st.column_config.NumberColumn(format="%+.2f"),
                    "Perubahan 1B (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                },
                alt=f"Tabel korelasi 90 hari {ticker} terhadap aset makro",
            )
        else:
            st.info("Data korelasi ekonomi makro belum tersedia saat ini.")

render_obscura_footer()
