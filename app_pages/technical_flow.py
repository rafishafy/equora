"""Page 3: Technical Indicators, Money Flow / Volume Anomalies & Macro Correlation."""

from __future__ import annotations

import streamlit as st

from src.charts import build_cmf_volume_option, build_macd_option, build_rsi_option
from src.data_loader import format_currency
from src.pipeline import get_active_analysis
from src.ui_components import render_stock_header

res = get_active_analysis()
ticker = res["ticker"]
curr = res["fundamentals"]["currency"]
feat_df = res["feat_df"]
sr_info = res["sr_info"]
flow = res["flow_info"]
macro = res["macro_info"]

last = feat_df.iloc[-1]
last_px = float(last["Close"])

render_stock_header(res, "Momentum teknikal, arus uang volume, & korelasi makro", ":material/monitoring:")

# Technical snapshot KPIs
t1, t2, t3, t4 = st.columns(4)
ema20 = float(last["ema_20"])
ema50 = float(last["ema_50"])
rsi = float(last["rsi_14"])
atr_pct = float(last["atr_pct"]) * 100.0

t1.metric(
    "RSI (14)",
    f"{rsi:.1f}",
    delta="Overbought" if rsi > 70 else ("Oversold" if rsi < 30 else "Netral"),
    delta_color="red" if rsi > 70 else ("green" if rsi < 30 else "off"),
    delta_arrow="off",
    border=True,
    height="stretch",
)
t2.metric(
    "Tren EMA 20/50",
    "Uptrend" if last_px >= ema20 >= ema50 else ("Downtrend" if last_px < ema20 < ema50 else "Sideways"),
    delta=f"{(last_px / max(ema50, 1e-6) - 1.0) * 100:+.1f}%",
    delta_description="vs EMA-50",
    border=True,
    height="stretch",
)
t3.metric(
    "ATR-14 harian",
    format_currency(float(last["atr_14"]), curr),
    delta=f"{atr_pct:.2f}% / hari",
    delta_color="off",
    delta_arrow="off",
    border=True,
    height="stretch",
)
t4.metric(
    "Bollinger %B",
    f"{float(last['bb_pct_b']):.2f}",
    delta=f"Lebar {float(last['bb_width']) * 100:.1f}%",
    delta_color="off",
    delta_arrow="off",
    border=True,
    height="stretch",
)

# Volume & Money Flow Detector Card
obv_raw = str(flow["obv_trend"])
if "Akumulasi" in obv_raw:
    obv_short, obv_delta, obv_color, obv_arrow = "Akumulasi", "OBV menanjak", "green", "up"
elif "Distribusi" in obv_raw:
    obv_short, obv_delta, obv_color, obv_arrow = "Distribusi", "OBV melemah", "red", "down"
else:
    obv_short, obv_delta, obv_color, obv_arrow = "Datar", "OBV netral", "off", "off"

with st.container(border=True):
    st.subheader("Detektor arus uang & anomali volume", icon=":material/waves:")
    st.badge(flow["status"], icon=":material/insights:", color=flow["badge_color"])
    st.markdown(flow["explanation"])
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("CMF-20", f"{flow['cmf_20']:+.3f}", border=True, height="stretch")
    f2.metric(
        "Tren OBV (20H)",
        obv_short,
        delta=obv_delta,
        delta_color=obv_color,
        delta_arrow=obv_arrow,
        border=True,
        height="stretch",
    )
    f3.metric("Rasio vol. naik/turun", f"{flow['up_down_vol_ratio']:.2f}x", border=True, height="stretch")
    f4.metric("Volume Z-Score", f"{flow['latest_vol_zscore']:+.2f}", border=True, height="stretch")
    if flow["spike_dates"]:
        st.caption(f"Tanggal lonjakan volume anomali terbaru (Z ≥ 1.8): {', '.join(flow['spike_dates'])}")

# Sub-charts: RSI, MACD, CMF
c_rsi, c_macd = st.columns(2)
with c_rsi:
    with st.container(border=True):
        st.subheader("RSI-14 (jenuh beli / jual)", icon=":material/speed:")
        st.echarts_chart(build_rsi_option(feat_df), height=260, alt=f"Grafik RSI 14 untuk {ticker}")

with c_macd:
    with st.container(border=True):
        st.subheader("MACD & sinyal momentum", icon=":material/multiline_chart:")
        st.echarts_chart(build_macd_option(feat_df), height=260, alt=f"Grafik MACD untuk {ticker}")

with st.container(border=True):
    st.subheader("Chaikin Money Flow (CMF-20)", icon=":material/waterfall_chart:")
    st.echarts_chart(build_cmf_volume_option(feat_df), height=230, alt=f"Grafik arus uang CMF-20 untuk {ticker}")

# Support / Resistance & Macro Correlation
sr_col, mac_col = st.columns([0.9, 1.4])
with sr_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Level support & resistance", icon=":material/horizontal_rule:")
        st.table(
            {
                "Resistance 2 (R2)": format_currency(sr_info["resistances"][1] if len(sr_info["resistances"]) > 1 else None, curr),
                "Resistance 1 (R1)": format_currency(sr_info["nearest_resistance"], curr),
                "Pivot Point (20H)": format_currency(sr_info["pivot"], curr),
                "Harga Saat Ini": format_currency(last_px, curr),
                "Support 1 (S1)": format_currency(sr_info["nearest_support"], curr),
                "Support 2 (S2)": format_currency(sr_info["supports"][1] if len(sr_info["supports"]) > 1 else None, curr),
            },
            border="horizontal",
            alt=f"Level support, pivot, dan resistance untuk {ticker}",
        )

with mac_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Rezim pasar & korelasi makro", icon=":material/public:")
        with st.container(horizontal=True):
            st.badge(f"{macro['benchmark_label']}: {macro['regime']}", color=macro["regime_color"])
            if macro["beta"] is not None:
                st.badge(f"Beta: {macro['beta']:.2f}x", color="blue")
        st.markdown(macro["regime_detail"])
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
            st.info("Data korelasi makro belum tersedia saat ini.")
