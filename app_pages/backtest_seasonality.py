"""Page 2: Uji Kejujuran Akurasi Masa Lalu, Pola Kebiasaan Bulanan & Detail Metodologi Kuantitatif."""

from __future__ import annotations

import streamlit as st

from src.charts import (
    build_backtest_chart,
    build_feature_importance_chart,
    build_seasonality_bar_chart,
    build_seasonality_heatmap,
)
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
bt = res["backtest_info"]
seas = res["seasonality"]
hurst = res.get("hurst_info", {})
price_df = res["price_df"]
ens_m = bt["ensemble_metrics"]

render_stock_header(
    res,
    "AKURASI & POLA BULANAN",
    f"Seberapa bisa dipercaya tebakan model Equora Research untuk {ticker} di masa lalu, dan bulan apa saham ini biasanya naik atau turun.",
)

raw_regime = str(hurst.get("regime", "Campuran")).lower()
if "mean" in raw_regime:
    gaya_gerak, gaya_sub = "Suka memantul", "Cocok untuk ayunan"
elif "trend" in raw_regime:
    gaya_gerak, gaya_sub = "Ikuti tren", "Cenderung berlanjut"
else:
    gaya_gerak, gaya_sub = "Campuran", "Adaptif tren & ayunan"

# Unified Honesty Report + 4 Clean Borderless KPIs
acc_tone = "green" if ens_m.directional_accuracy >= 55.0 else "blue"
cov_tone = "green" if 70.0 <= ens_m.coverage_80 <= 90.0 else "orange"
with st.container(border=True, key="card_bt_report"):
    render_card_header(
        "Uji kejujuran akurasi:",
        "shield",
        highlight=f"{ens_m.directional_accuracy:.1f}% Tepat Arah",
        highlight_tone=acc_tone,
    )
    folds_txt = f"{bt['n_folds']} kali uji historis"
    render_insight_paragraph(
        f"Kami memutar balik waktu dan menguji gabungan model sebanyak {hl(folds_txt, 'ink')} "
        f"tanpa boleh mengintip data masa depan. Hasilnya: ketepatan tebak arah mencapai "
        f"{hl(f'{ens_m.directional_accuracy:.1f}%', acc_tone)}, rata-rata selisih harga hanya "
        f"{hl(f'{ens_m.mape:.2f}%', 'blue')}, dan {hl(f'{ens_m.coverage_80:.1f}% harga asli', cov_tone)} "
        "jatuh di dalam pita rentang wajar (target ideal sekitar 80%)."
    )
    b1, b2, b3, b4 = st.columns(4)
    b1.metric(
        "Ketepatan tebak arah",
        f"{ens_m.directional_accuracy:.1f}%",
        delta=f"Dari {bt['n_folds']} kali uji",
        delta_color="blue",
        delta_arrow="off",
        help="Persentase uji masa lalu di mana arah naik/turun prediksi cocok dengan kenyataan.",
        border=False,
    )
    b2.metric(
        "Rata-rata selisih (MAPE)",
        f"{ens_m.mape:.2f}%",
        delta="Makin kecil makin baik",
        delta_color="off",
        delta_arrow="off",
        help="Rata-rata persentase selisih antara harga yang ditebak model dan harga asli di bursa.",
        border=False,
    )
    b3.metric(
        "Masuk rentang wajar",
        f"{ens_m.coverage_80:.1f}%",
        delta="Target ideal ~80%",
        delta_color="green" if 70.0 <= ens_m.coverage_80 <= 90.0 else "off",
        delta_arrow="off",
        help="Persentase harga asli yang benar-benar berada di dalam pita batas bawah sampai atas 80%.",
        border=False,
    )
    b4.metric(
        "Gaya gerak saham",
        gaya_gerak,
        delta=gaya_sub,
        delta_color="off",
        delta_arrow="off",
        help="Dideteksi otomatis dari Hurst Exponent untuk memilih bobot model yang paling pas.",
        border=False,
    )

with st.container(border=True, key="card_bt_chart"):
    render_card_header(
        "Bukti tebakan masa lalu vs harga asli",
        subtitle="Garis utuh adalah harga asli di pasar, sedangkan garis putus-putus adalah tebakan komputer saat diuji di masa lalu.",
    )
    if bt["fold_trajectories"]:
        chart = build_backtest_chart(price_df, bt["fold_trajectories"])
        st.altair_chart(chart, alt=f"Perbandingan prediksi backtest dengan harga aktual {ticker}")
    else:
        st.info("Data historis belum cukup panjang untuk menampilkan kurva uji masa lalu.")

render_pixel_cloud_divider()

render_section_intro(
    "KALENDER KEBIASAAN SAHAM",
    "Bulan Apa Saham Ini",
    "Biasanya Naik?",
    "Catatan historis bulan yang paling sering hijau maupun koreksi untuk membantu memilih waktu masuk.",
)

# Monthly Seasonality Summary + Charts
with st.container(border=True, key="card_bt_seas_intro"):
    render_card_header(
        "Kalender kebiasaan bulanan:",
        highlight=f"Pola {seas['label']}",
        highlight_tone=seas["badge_color"],
    )
    best_txt = ", ".join(seas["best_months"]) if seas["best_months"] else "-"
    worst_txt = ", ".join(seas["worst_months"]) if seas["worst_months"] else "-"
    with st.container(horizontal=True):
        st.badge(
            f"Skor musiman: {seas['strength_score']:.2f}",
            color=seas["badge_color"],
        )
        st.badge(f"Sering hijau: {best_txt}", color="green")
        st.badge(f"Sering koreksi: {worst_txt}", color="red")
    render_insight_paragraph(
        f"Bulan terbaik secara historis: {hl(best_txt, 'green')} &bull; "
        f"Bulan paling sering koreksi: {hl(worst_txt, 'red')}. "
        f"{escape_md_inline(seas['summary'])}"
    )

col_b, col_h = st.columns(2)
with col_b:
    with st.container(border=True, height="stretch", key="card_bt_bar"):
        render_card_header(
            "Rata-rata perubahan per bulan",
            subtitle="Batang hijau menandakan rata-rata historis naik di bulan tersebut, merah berarti rata-rata turun.",
        )
        st.altair_chart(
            build_seasonality_bar_chart(seas["monthly_stats"]),
            alt=f"Rata-rata return bulanan {ticker} dari Januari hingga Desember",
        )

with col_h:
    with st.container(border=True, height="stretch", key="card_bt_heat"):
        render_card_header(
            "Peta warna bulanan tiap tahun",
            subtitle="Arahkan kursor ke kotak untuk melihat persentase kenaikan atau penurunan tiap bulan dan tahun.",
        )
        if not seas["heatmap_df"].empty:
            st.altair_chart(
                build_seasonality_heatmap(seas["heatmap_df"]),
                alt=f"Heatmap return bulanan historis per tahun untuk {ticker}",
            )
        else:
            st.info("Belum cukup riwayat bulanan untuk membentuk peta warna tahunan.")

with st.expander("Lihat tabel peluang hijau tiap bulan (Januari s/d Desember)"):
    st.dataframe(
        seas["monthly_stats"],
        hide_index=True,
        column_config={
            "month_num": None,
            "month": "Bulan",
            "avg_return_pct": st.column_config.NumberColumn("Rata-rata (%)", format="%+.2f%%"),
            "median_return_pct": st.column_config.NumberColumn("Nilai Tengah (%)", format="%+.2f%%"),
            "win_rate_pct": st.column_config.ProgressColumn("Sering Hijau (%)", min_value=0, max_value=100, format="%.1f%%"),
            "sample_years": "Jumlah Tahun",
        },
        alt=f"Tabel statistik musiman bulanan {ticker}",
    )

# Explainable AI Feature Importance
lgbm_res = next(
    (v for k, v in res.get("model_results", {}).items() if "LightGBM" in k),
    None,
)
top_feats = lgbm_res.metadata.get("top_features", []) if lgbm_res else []
if top_feats:
    with st.container(border=True, key="card_bt_fi"):
        render_card_header(
            "Faktor pasar yang paling dilihat model AI",
            subtitle="Delapan petunjuk pasar (teknikal & ekonomi makro) dengan pengaruh terbesar dalam membentuk prediksi AI untuk saham ini.",
        )
        st.altair_chart(
            build_feature_importance_chart(top_feats),
            alt=f"Grafik faktor paling berpengaruh pada model AI LightGBM untuk {ticker}",
        )

# Progressive Disclosure: Full Quantitative & Competition Methodology
with st.expander("Detail metodologi kuantitatif, rezim Hurst & tabel perbandingan semua model (Untuk Riset & Lomba)"):
    conf_q = float(bt.get("conformal_scale", 1.0))
    if hurst.get("summary"):
        st.markdown(hurst["summary"])

    q1, q2, q3, q4 = st.columns(4)
    q1.metric(
        "Hurst exponent",
        f"{hurst.get('hurst', 0.50):.2f}",
        delta=hurst.get("regime", "Campuran").split(" / ")[0],
        delta_color=hurst.get("badge_color", "blue"),
        delta_arrow="off",
        border=False,
    )
    q2.metric(
        "Variance ratio (10H)",
        f"{hurst.get('variance_ratio_10', 1.00):.2f}",
        delta=">1 tren • <1 ayunan",
        delta_color="off",
        delta_arrow="off",
        border=False,
    )
    q3.metric(
        "Skala Conformal 80%",
        f"{conf_q:.2f}x",
        delta="Diperlebar" if conf_q > 1.05 else ("Dipersempit" if conf_q < 0.95 else "Terkalibrasi"),
        delta_color="off",
        delta_arrow="off",
        border=False,
    )
    q4.metric(
        "STL 21H / Harmonic R²",
        f"{seas['stl_daily_21']:.2f} / {seas['harmonic_r2']:.2f}",
        delta=f"STL Bulanan: {seas['stl_monthly']:.2f}",
        delta_color="off",
        delta_arrow="off",
        border=False,
    )

    st.markdown(f"**Leaderboard walk-forward backtest ({bt['n_folds']} lipatan uji out-of-sample):**")
    st.caption(
        "Setiap model hanya dilatih pada data sebelum tanggal uji (anti-leakage). "
        "Skill vs Baseline positif menandakan model mengalahkan acuan naive/drift."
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

render_obscura_footer()
