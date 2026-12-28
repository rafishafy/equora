"""Page 1: Executive Decision, Multi-Model Forecast Chart, Trade Plan, Lot Sizing & Scenarios."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_candlestick_forecast_option
from src.data_loader import format_currency
from src.decision_engine import calculate_position_sizing
from src.pipeline import get_active_analysis
from src.ui_components import render_stock_header

res = get_active_analysis()

ticker = res["ticker"]
fund = res["fundamentals"]
curr = fund["currency"]
is_idx = bool(fund["is_idx"])
horizon = res["horizon"]
last_px = res["last_price"]
feat_df = res["feat_df"]
sr_info = res["sr_info"]
backtest_info = res["backtest_info"]
ensemble_fc = res["ensemble_fc"]
sentiment_fc = res["sentiment_fc"]
target_fc = res["target_fc"]
decision = res["decision"]

render_stock_header(res, "Ringkasan keputusan swing & forecast multi-model", ":material/candlestick_chart:")

# Top KPI Row — ALL 4 cards carry meaningful sparklines/bars so visual balance is uniform (no empty gaps)
target_end = float(target_fc.predicted[-1])
lo_end = float(target_fc.lower_80[-1])
hi_end = float(target_fc.upper_80[-1])
expected_ret = (target_end / max(last_px, 1e-6) - 1.0) * 100.0
lo_ret = (lo_end / max(last_px, 1e-6) - 1.0) * 100.0
hi_ret = (hi_end / max(last_px, 1e-6) - 1.0) * 100.0
ens_m = backtest_info["ensemble_metrics"]

spark_pred = [round(last_px, 2)] + [round(float(x), 2) for x in target_fc.predicted]
spark_lo = [round(last_px, 2)] + [round(float(x), 2) for x in target_fc.lower_80]
spark_hi = [round(last_px, 2)] + [round(float(x), 2) for x in target_fc.upper_80]
fold_dirs = list(backtest_info.get("fold_dir_accuracies") or [])
if len(fold_dirs) < 2:
    fold_dirs = [round(float(ens_m.directional_accuracy), 1), round(float(ens_m.directional_accuracy), 1)]

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    f"Target {horizon}H",
    format_currency(target_end, curr),
    delta=f"{expected_ret:+.2f}%",
    icon=":material/flag:",
    chart_data=spark_pred,
    chart_type="area",
    border=True,
    height="stretch",
)
k2.metric(
    "Batas bawah 80%",
    format_currency(lo_end, curr),
    delta=f"{lo_ret:+.1f}%",
    icon=":material/south_east:",
    chart_data=spark_lo,
    chart_type="area",
    border=True,
    height="stretch",
)
k3.metric(
    "Batas atas 80%",
    format_currency(hi_end, curr),
    delta=f"{hi_ret:+.1f}%",
    icon=":material/north_east:",
    chart_data=spark_hi,
    chart_type="area",
    border=True,
    height="stretch",
)
k4.metric(
    "Akurasi arah",
    f"{ens_m.directional_accuracy:.1f}%",
    delta=f"MAPE {ens_m.mape:.2f}% ({ens_m.folds} folds)",
    delta_color="blue",
    delta_arrow="off",
    icon=":material/verified:",
    chart_data=fold_dirs,
    chart_type="bar",
    help="Grafik batang menunjukkan konsistensi akurasi arah di tiap lipatan (fold) walk-forward backtest.",
    border=True,
    height="stretch",
)

# Executive Decision Card
with st.container(border=True):
    head_l, head_r = st.columns([2.2, 1.0], vertical_alignment="center")
    with head_l:
        st.subheader(
            f"Keputusan untuk {horizon} hari bursa ke depan",
            icon=":material/psychology:",
        )
        with st.container(horizontal=True):
            st.badge(decision["verdict"], icon=":material/trending_up:", color=decision["verdict_color"])
            st.badge(
                f"Risiko: {decision['risk_level']} ({decision['risk_score']:.0f}/100)",
                icon=":material/shield:",
                color=decision["risk_color"],
            )
            st.badge(
                f"Volatilitas: {decision['vol_ann_pct']:.1f}%/thn",
                icon=":material/bolt:",
                color="gray",
            )
    with head_r:
        st.caption("Skor komposit 5 pilar")
        st.progress(
            min(1.0, max(0.0, (decision["signal_score"] + 6.0) / 12.0)),
            text=f"Skor: {decision['signal_score']:+.2f} (-6 s/d +6)",
        )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "Peluang harga naik",
        f"{decision['prob_up_pct']:.1f}%",
        icon=":material/arrow_upward:",
        border=True,
        height="stretch",
    )
    p2.metric(
        "Peluang harga turun",
        f"{decision['prob_down_pct']:.1f}%",
        icon=":material/arrow_downward:",
        border=True,
        height="stretch",
    )
    p3.metric(
        "Risiko koreksi ≥ 5%",
        f"{decision['prob_drawdown_5pct']:.1f}%",
        help="Probabilitas harga sempat turun 5% atau lebih selama periode holding.",
        icon=":material/warning:",
        border=True,
        height="stretch",
    )
    p4.metric(
        "VaR 95% (ekstrem)",
        f"{decision['var_95_pct']:+.2f}%",
        help="Perkiraan batas penurunan pada skenario 5% terburuk (Monte Carlo).",
        icon=":material/shield_lock:",
        border=True,
        height="stretch",
    )

    st.markdown("**Alasan & bukti pendukung (5 pilar):**")
    reasons = decision["reasons"]
    for i in range(0, len(reasons), 2):
        pair = reasons[i : i + 2]
        cols = st.columns(len(pair))
        for col, r in zip(cols, pair):
            with col.container(border=True, height="stretch"):
                badge_color = r["badge_color"]
                st.markdown(f"**{r['pillar']}** &nbsp; :{badge_color}-badge[{r['status']}]")
                st.caption(r["detail"])

# Interactive TradingView-style 2-Pane Candlestick + Volume + Forecast Chart
with st.container(border=True):
    st.subheader("Chart candlestick, volume, forecast & support/resistance", icon=":material/show_chart:")
    if sentiment_fc.metadata.get("applied"):
        tilt = sentiment_fc.metadata.get("max_tilt_pct", 0.0)
        st.caption(
            f"Garis biru = Forecast Kuantitatif murni • Garis kuning putus-putus = Setelah sentimen berita ({tilt:+.2f}%). "
            "Gunakan scroll atau slider bawah untuk zoom."
        )
    else:
        st.caption(
            "Panel atas: Candlestick + 80% Confidence Band + S1/R1 • Panel bawah: Volume transaksi. "
            "Scroll atau geser slider di bawah chart untuk zoom."
        )

    option = build_candlestick_forecast_option(
        feat_df=feat_df,
        ensemble_fc=ensemble_fc,
        sentiment_fc=sentiment_fc,
        model_results=res["model_results"],
        sr_info=sr_info,
        show_ema=bool(st.session_state.get("show_ema_lines", True)),
        show_bb=bool(st.session_state.get("show_bb_lines", False)),
        show_models=bool(st.session_state.get("show_individual_models", False)),
    )
    st.echarts_chart(
        option,
        height=540,
        alt=f"Candlestick, volume, dan proyeksi harga {ticker} untuk {horizon} hari bursa ke depan dengan rentang 80% CI",
    )

# Swing Trade Plan & Interactive Position Sizing Calculator
tp = decision["trade_plan"]
col_plan, col_calc = st.columns([1.05, 1.25])

with col_plan:
    with st.container(border=True, height="stretch"):
        st.subheader("Rencana swing trade otomatis", icon=":material/target:")
        st.table(
            {
                "Area Entry Ideal": f"{format_currency(tp['entry_low'], curr)} – {format_currency(tp['entry_high'], curr)}",
                "Titik Tengah Entry": format_currency(tp["entry_price"], curr),
                "Target Profit 1 (TP1)": format_currency(tp["tp1_price"], curr),
                "Target Profit 2 (TP2)": format_currency(tp["tp2_price"], curr),
                "Batas Stop Loss (SL)": format_currency(tp["stop_loss_price"], curr),
                "Rasio Risk : Reward": f"1 : {tp['rr_ratio']:.2f}",
                "Support (S1 / S2)": " / ".join(format_currency(x, curr) for x in sr_info["supports"]),
                "Resistance (R1 / R2)": " / ".join(format_currency(x, curr) for x in sr_info["resistances"]),
            },
            border="horizontal",
            alt=f"Rencana harga entry, target profit, dan stop loss untuk {ticker}",
        )

with col_calc:
    with st.container(border=True, height="stretch"):
        st.subheader("Kalkulator porsi modal & lot aman", icon=":material/calculate:")
        default_cap = 10_000_000.0 if is_idx else 2_500.0
        step_cap = 1_000_000.0 if is_idx else 500.0
        c1, c2 = st.columns(2)
        capital = c1.number_input(
            f"Modal trading ({curr})",
            min_value=100.0,
            value=default_cap,
            step=step_cap,
            key=f"calc_cap_{curr}",
        )
        max_risk_pct = c2.slider(
            "Batas risiko rugi (%)",
            min_value=0.5,
            max_value=5.0,
            value=2.0,
            step=0.25,
            key="calc_risk_pct",
        )
        sizing = calculate_position_sizing(
            capital=capital,
            max_risk_pct=max_risk_pct,
            entry_price=tp["entry_price"],
            stop_loss_price=tp["stop_loss_price"],
            target_price=tp["tp1_price"],
            is_idx=is_idx,
        )
        sc1, sc2, sc3 = st.columns(3)
        if is_idx:
            sc1.metric(
                "Maksimal aman",
                f"{sizing['lots']:,} lot",
                delta=f"{sizing['shares']:,} lbr",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
        else:
            sc1.metric("Maksimal aman", f"{sizing['shares']:,} lbr", border=True, height="stretch")
        sc2.metric(
            "Risiko jika SL",
            format_currency(sizing["actual_risk_amount"], curr),
            delta=f"{sizing['actual_risk_pct']:.2f}% modal",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        sc3.metric(
            "Potensi TP1",
            format_currency(sizing["potential_profit"], curr),
            delta=f"R:R {sizing['rr_ratio']:.2f}x",
            delta_color="green",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.caption(
            f"Nilai posisi: **{format_currency(sizing['position_value'], curr)}** ({sizing['capital_used_pct']:.1f}% modal) • "
            f"Anggaran risiko maksimal: {format_currency(sizing['risk_budget'], curr)}."
        )

# 3 Scenarios & Stress Test
sc_col, st_col = st.columns(2)
with sc_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Simulasi 3 skenario (Bull / Base / Bear)", icon=":material/alt_route:")
        scen_df = pd.DataFrame(decision["scenarios"])
        st.dataframe(
            scen_df,
            hide_index=True,
            column_config={
                "Target Harga": st.column_config.NumberColumn("Target Harga", format="%,.2f"),
                "Potensi Return (%)": st.column_config.NumberColumn("Return (%)", format="%+.2f%%"),
            },
            alt="Simulasi target harga skenario optimis, normal, dan pesimis",
        )

with st_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Stress test koreksi pasar", icon=":material/warning:")
        stress_df = pd.DataFrame(decision["stress_test"])
        st.dataframe(
            stress_df,
            hide_index=True,
            column_config={
                "Estimasi Dampak (%)": st.column_config.NumberColumn("Dampak (%)", format="%+.2f%%"),
                "Estimasi Harga": st.column_config.NumberColumn("Estimasi Harga", format="%,.2f"),
            },
            alt="Hasil stress test dampak penurunan indeks pasar terhadap harga saham",
        )

# Daily Forecast Table + CSV Export
with st.container(border=True):
    st.subheader("Tabel proyeksi harian & ekspor CSV", icon=":material/table_chart:")
    fc_table = pd.DataFrame(
        {
            "Tanggal": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in target_fc.dates],
            "Forecast Quant": ensemble_fc.predicted.round(2),
            "Forecast + Berita": target_fc.predicted.round(2),
            "Batas Bawah (80% CI)": target_fc.lower_80.round(2),
            "Batas Atas (80% CI)": target_fc.upper_80.round(2),
            "Potensi (%)": ((target_fc.predicted / max(last_px, 1e-6) - 1.0) * 100.0).round(2),
        }
    )
    st.dataframe(
        fc_table,
        hide_index=True,
        column_config={
            "Forecast Quant": st.column_config.NumberColumn(format="%,.2f"),
            "Forecast + Berita": st.column_config.NumberColumn(format="%,.2f"),
            "Batas Bawah (80% CI)": st.column_config.NumberColumn(format="%,.2f"),
            "Batas Atas (80% CI)": st.column_config.NumberColumn(format="%,.2f"),
            "Potensi (%)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
        alt=f"Tabel proyeksi harga harian {ticker}",
    )
    st.download_button(
        "Unduh tabel forecast (CSV)",
        data=fc_table.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_{ticker}_{horizon}d.csv",
        mime="text/csv",
        icon=":material/download:",
        width="content",
    )
