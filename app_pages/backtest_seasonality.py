"""Page 2: Walk-Forward Backtest Leaderboard & Auto-Seasonality Heatmap."""

from __future__ import annotations

import streamlit as st

from src.charts import (
    build_backtest_chart,
    build_feature_importance_chart,
    build_seasonality_bar_chart,
    build_seasonality_heatmap,
)
from src.pipeline import get_active_analysis
from src.ui_components import render_stock_header

res = get_active_analysis()
ticker = res["ticker"]
bt = res["backtest_info"]
seas = res["seasonality"]
hurst = res.get("hurst_info", {})
price_df = res["price_df"]

render_stock_header(res, "Evaluasi walk-forward backtest & deteksi pola musiman", ":material/query_stats:")

# Hurst Regime & Conformal Prediction Calibration Card
with st.container(border=True):
    st.subheader("Rezim Hurst, pemangkasan model & kalibrasi Conformal 80% CI", icon=":material/tune:")
    conf_q = float(bt.get("conformal_scale", 1.0))
    if hurst.get("summary"):
        st.markdown(hurst["summary"])
    h1, h2, h3, h4 = st.columns(4)
    h1.metric(
        "Hurst exponent",
        f"{hurst.get('hurst', 0.50):.2f}",
        delta=hurst.get("regime", "Campuran").split(" / ")[0],
        delta_color=hurst.get("badge_color", "blue"),
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    h2.metric(
        "Variance ratio (10H)",
        f"{hurst.get('variance_ratio_10', 1.00):.2f}",
        delta=">1 tren • <1 ayunan",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    h3.metric(
        "Skala Conformal 80%",
        f"{conf_q:.2f}x",
        delta="Diperlebar" if conf_q > 1.05 else ("Dipersempit" if conf_q < 0.95 else "Terkalibrasi"),
        delta_color="off",
        delta_arrow="off",
        help="Faktor kalibrasi Conformal Prediction dari error out-of-sample untuk menjaga cakupan empiris mendekati 80%.",
        border=True,
        height="stretch",
    )
    ens_m = bt["ensemble_metrics"]
    h4.metric(
        "Coverage 80% aktual",
        f"{ens_m.coverage_80:.1f}%",
        delta=f"Target 80% ({bt['n_folds']} folds)",
        delta_color="green" if 70.0 <= ens_m.coverage_80 <= 90.0 else "off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

# Auto-Seasonality Routing Card
with st.container(border=True):
    st.subheader("Detektor musiman otomatis & routing model", icon=":material/calendar_month:")
    st.badge(
        f"Status Musiman: {seas['label']} (Skor {seas['strength_score']:.2f})",
        color=seas["badge_color"],
    )
    st.markdown(seas["summary"])
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("STL bulanan (P=12)", f"{seas['stl_monthly']:.2f}", border=True, height="stretch")
    s2.metric("STL siklus 21H", f"{seas['stl_daily_21']:.2f}", border=True, height="stretch")
    s3.metric("Harmonic R²", f"{seas['harmonic_r2']:.2f}", border=True, height="stretch")
    s4.metric(
        "Bulan terbaik",
        ", ".join(seas["best_months"]) if seas["best_months"] else "-",
        delta=f"Terlemah: {', '.join(seas['worst_months'])}" if seas["worst_months"] else None,
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

# Walk-Forward Backtest Leaderboard
with st.container(border=True):
    st.subheader(
        f"Leaderboard walk-forward backtest ({bt['n_folds']} periode uji historis)",
        icon=":material/leaderboard:",
    )
    st.caption(
        "Setiap model dilatih hanya pada data sebelum titik uji (anti-leakage). "
        "Skill vs Baseline positif berarti model mengalahkan benchmark naive/drift."
    )
    st.dataframe(
        bt["leaderboard"],
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model", width="medium"),
            "MAPE (%)": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
            "RMSE": st.column_config.NumberColumn("RMSE", format="%,.2f"),
            "MAE": None,
            "Akurasi Arah (%)": st.column_config.NumberColumn("Arah", format="%.1f%%"),
            "Coverage 80% (%)": st.column_config.NumberColumn("Cov. 80%", format="%.1f%%"),
            "Skill vs Baseline (%)": st.column_config.NumberColumn("Skill", format="%+.1f%%"),
            "Bobot Ensemble (%)": st.column_config.ProgressColumn("Bobot", min_value=0, max_value=100, format="%.1f%%"),
            "Folds": None,
        },
        alt=f"Perbandingan performa backtest antar model untuk {ticker}",
    )

with st.container(border=True):
    st.subheader("Grafik prediksi masa lalu vs harga aktual", icon=":material/timeline:")
    st.caption("Garis solid = harga aktual • Garis putus-putus = prediksi out-of-sample pada masing-masing fold backtest.")
    if bt["fold_trajectories"]:
        chart = build_backtest_chart(price_df, bt["fold_trajectories"])
        st.altair_chart(chart, alt=f"Perbandingan prediksi backtest dengan harga aktual {ticker}")
    else:
        st.info("Data historis belum cukup panjang untuk menampilkan kurva fold backtest.")

# Explainable ML Feature Importance
lgbm_res = next(
    (v for k, v in res.get("model_results", {}).items() if "LightGBM" in k),
    None,
)
top_feats = lgbm_res.metadata.get("top_features", []) if lgbm_res else []
if top_feats:
    with st.container(border=True):
        st.subheader("Fitur paling berpengaruh pada model ML (LightGBM)", icon=":material/psychology:")
        st.caption(
            "Menampilkan 8 indikator teknikal & makroekonomi dengan kontribusi gain tertinggi dalam membentuk prediksi LightGBM."
        )
        st.altair_chart(
            build_feature_importance_chart(top_feats),
            alt=f"Grafik tingkat kepentingan fitur prediktor LightGBM untuk {ticker}",
        )

# Monthly Seasonality Charts
col_b, col_h = st.columns(2)
with col_b:
    with st.container(border=True, height="stretch"):
        st.subheader("Rata-rata return bulanan (Jan – Des)", icon=":material/bar_chart:")
        st.altair_chart(
            build_seasonality_bar_chart(seas["monthly_stats"]),
            alt=f"Rata-rata return bulanan {ticker} dari Januari hingga Desember",
        )

with col_h:
    with st.container(border=True, height="stretch"):
        st.subheader("Heatmap return bulanan per tahun", icon=":material/grid_on:")
        if not seas["heatmap_df"].empty:
            st.altair_chart(
                build_seasonality_heatmap(seas["heatmap_df"]),
                alt=f"Heatmap return bulanan historis per tahun untuk {ticker}",
            )
        else:
            st.info("Belum cukup riwayat bulanan untuk membentuk heatmap.")

with st.expander("Lihat tabel statistik win-rate bulanan"):
    st.dataframe(
        seas["monthly_stats"],
        hide_index=True,
        column_config={
            "month_num": None,
            "month": "Bulan",
            "avg_return_pct": st.column_config.NumberColumn("Rata-rata (%)", format="%+.2f%%"),
            "median_return_pct": st.column_config.NumberColumn("Median (%)", format="%+.2f%%"),
            "win_rate_pct": st.column_config.ProgressColumn("Win-Rate Hijau", min_value=0, max_value=100, format="%.1f%%"),
            "sample_years": "Sampel (Tahun)",
        },
        alt=f"Tabel statistik musiman bulanan {ticker}",
    )
