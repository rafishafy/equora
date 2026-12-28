"""Page 1: Ringkasan Bahasa Awam, Prediksi Multi-Model, Panduan Beli/Jual & Simulasi Modal."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_candlestick_forecast_option
from src.data_loader import format_currency
from src.decision_engine import calculate_position_sizing
from src.pipeline import get_active_analysis
from src.ui_components import (
    friendly_verdict,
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

target_end = float(target_fc.predicted[-1])
lo_end = float(target_fc.lower_80[-1])
hi_end = float(target_fc.upper_80[-1])
expected_ret = (target_end / max(last_px, 1e-6) - 1.0) * 100.0
lo_ret = (lo_end / max(last_px, 1e-6) - 1.0) * 100.0
hi_ret = (hi_end / max(last_px, 1e-6) - 1.0) * 100.0
ens_m = backtest_info["ensemble_metrics"]

verdict_plain, verdict_story = friendly_verdict(decision["verdict"])

render_stock_header(
    res,
    "RINGKASAN & PREDIKSI",
    f"Panduan sederhana untuk memahami arah gerak saham {ticker} dalam {horizon} hari kerja bursa ke depan.",
)

# Plain-Language Executive Summary Card (highlighted semantic verdict + bold colored core insights)
ret_tone = "green" if expected_ret >= 0 else "red"
with st.container(border=True, key="card_ov_story"):
    render_card_header(
        "Kesimpulan cepat:",
        "bulb",
        highlight=verdict_plain,
        highlight_tone=decision["verdict_color"],
    )
    with st.container(horizontal=True):
        st.badge(
            f"Risiko: {decision['risk_level']} ({decision['risk_score']:.0f}/100)",
            color=decision["risk_color"],
        )
        st.badge(
            f"Gejolak harga: {decision['vol_ann_pct']:.1f}%/tahun",
            color="gray",
        )
    render_insight_paragraph(
        f"{verdict_story} Dalam {hl(f'{horizon} hari kerja bursa', 'ink')} ke depan, "
        f"gabungan model Equora Research memperkirakan harga {hl(ticker, 'ink')} bergerak ke kisaran "
        f"{hl(f'{format_currency(target_end, curr)} ({expected_ret:+.2f}%)', ret_tone)}, "
        f"dengan rentang wajar (8 dari 10 kemungkinan) antara "
        f"{hl(f'{format_currency(lo_end, curr)} sampai {format_currency(hi_end, curr)}', 'blue')}."
    )

# Top KPI Row: 4 Equal-Height Paper-White cards with seamless white sparklines
spark_pred = [round(last_px, 2)] + [round(float(x), 2) for x in target_fc.predicted]
spark_lo = [round(last_px, 2)] + [round(float(x), 2) for x in target_fc.lower_80]
spark_hi = [round(last_px, 2)] + [round(float(x), 2) for x in target_fc.upper_80]
fold_dirs = list(backtest_info.get("fold_dir_accuracies") or [])
if len(fold_dirs) < 2:
    fold_dirs = [round(float(ens_m.directional_accuracy), 1), round(float(ens_m.directional_accuracy), 1)]

k1, k2, k3, k4 = st.columns(4)
with k1.container(border=True, height="stretch", key="card_ov_kpi_1"):
    st.metric(
        f"Perkiraan harga ({horizon}H)",
        format_currency(target_end, curr),
        delta=f"{expected_ret:+.2f}%",
        chart_data=spark_pred,
        chart_type="area",
        help="Harga rata-rata yang diperkirakan gabungan model pada akhir periode prediksi.",
        border=False,
    )
with k2.container(border=True, height="stretch", key="card_ov_kpi_2"):
    st.metric(
        "Batas wajar bawah",
        format_currency(lo_end, curr),
        delta=f"{lo_ret:+.1f}%",
        chart_data=spark_lo,
        chart_type="area",
        help="Batas bawah rentang wajar 80% apabila kondisi pasar sedang kurang mendukung.",
        border=False,
    )
with k3.container(border=True, height="stretch", key="card_ov_kpi_3"):
    st.metric(
        "Batas wajar atas",
        format_currency(hi_end, curr),
        delta=f"{hi_ret:+.1f}%",
        chart_data=spark_hi,
        chart_type="area",
        help="Batas atas rentang wajar 80% apabila kondisi pasar sedang optimis.",
        border=False,
    )
with k4.container(border=True, height="stretch", key="card_ov_kpi_4"):
    st.metric(
        "Ketepatan tebak arah",
        f"{ens_m.directional_accuracy:.1f}%",
        delta=f"Selisih rata-rata {ens_m.mape:.2f}%",
        delta_color="blue",
        delta_arrow="off",
        chart_data=fold_dirs,
        chart_type="bar",
        help=f"Seberapa sering model benar menebak arah naik/turun saat diuji {ens_m.folds} kali di masa lalu (MAPE {ens_m.mape:.2f}%).",
        border=False,
    )

# Interactive Candlestick & Forecast Chart
with st.container(border=True, key="card_ov_chart"):
    if sentiment_fc.metadata.get("applied"):
        tilt = sentiment_fc.metadata.get("max_tilt_pct", 0.0)
        chart_sub = (
            f"Kotak hijau/merah: riwayat harga harian • Garis biru: prediksi utama • "
            f"Garis cokelat putus-putus: setelah berita ({tilt:+.2f}%) • Area biru muda: rentang wajar 80% • S1/R1: lantai & atap terdekat."
        )
    else:
        chart_sub = (
            "Kotak hijau/merah: riwayat harga harian • Garis biru: prediksi utama • "
            "Area biru muda: rentang wajar 80% • S1/R1: lantai penahan bawah & atap atas. Geser slider bawah untuk zoom."
        )
    render_card_header("Grafik riwayat harga, prediksi & batas lantai/atap", subtitle=chart_sub)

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
        alt=f"Grafik candlestick, volume, dan proyeksi harga {ticker} untuk {horizon} hari bursa ke depan dengan rentang wajar 80%",
    )

render_pixel_cloud_divider()

render_section_intro(
    "KENAPA KESIMPULANNYA BEGITU?",
    "Peluang, Risiko &",
    "5 Alasan Utama",
    "Setiap kesimpulan dihitung dari 2.000 simulasi gerak harga serta 5 faktor pasar utama, bukan tebakan acak.",
)

# Probabilities & 5-Pillar Reasons
with st.container(border=True, key="card_ov_decision"):
    head_l, head_r = st.columns([2.2, 1.0], vertical_alignment="center")
    with head_l:
        render_card_header(
            "Peluang harga & 5 alasan pendukung",
            subtitle=f"Dihitung dari 2.000 simulasi gerak harga serta 5 faktor pasar utama (Status teknis: {decision['verdict']}).",
        )
    with head_r:
        st.caption("Skor kekuatan 5 alasan")
        st.progress(
            min(1.0, max(0.0, (decision["signal_score"] + 6.0) / 12.0)),
            text=f"Skor: {decision['signal_score']:+.2f} (dari -6 s/d +6)",
        )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "Peluang harga naik",
        f"{decision['prob_up_pct']:.1f}%",
        help="Persentase simulasi di mana harga akhir lebih tinggi dari harga hari ini.",
        border=False,
    )
    p2.metric(
        "Peluang harga turun",
        f"{decision['prob_down_pct']:.1f}%",
        help="Persentase simulasi di mana harga akhir lebih rendah dari harga hari ini.",
        border=False,
    )
    p3.metric(
        "Risiko sempat turun ≥ 5%",
        f"{decision['prob_drawdown_5pct']:.1f}%",
        help="Kemungkinan harga sempat merosot 5% atau lebih di tengah jalan sebelum periode selesai.",
        border=False,
    )
    p4.metric(
        "Batas rugi kondisi buruk",
        f"{decision['var_95_pct']:+.2f}%",
        help="VaR 95%: perkiraan penurunan pada 5% skenario pasar paling buruk dari simulasi Monte Carlo.",
        border=False,
    )

    st.space("small")
    pillar_friendly_titles = {
        "Model Forecast & Backtest": "1. Arah Prediksi & Uji Masa Lalu",
        "Teknikal, S/R & Arus Uang": "2. Tren Grafik & Arus Uang",
        "Pola Musiman (Seasonality)": "3. Kebiasaan di Bulan Ini",
        "Sentimen Berita Terkini": "4. Suasana Berita Terbaru",
        "Valuasi & Fundamental": "5. Kesehatan & Harga Wajar",
    }
    reasons = decision["reasons"]
    for i in range(0, len(reasons), 2):
        pair = reasons[i : i + 2]
        cols = st.columns(len(pair))
        for j, (col, r) in enumerate(zip(cols, pair)):
            idx = i + j
            with col.container(border=True, height="stretch", key=f"subcard_ov_reason_{idx}"):
                badge_color = r["badge_color"]
                nice_title = pillar_friendly_titles.get(r["pillar"], r["pillar"])
                st.markdown(f"**{nice_title}** &nbsp; :{badge_color}-badge[{r['status']}]")
                st.caption(r["detail"])

render_section_intro(
    "SIMULASI MODAL ANDA",
    "Panduan Beli/Jual &",
    "Kalkulator Lot Aman",
    "Masukkan modal dan batas rugi yang Anda sanggup tanggung agar Equora Research otomatis menghitung jumlah lot maksimal yang aman.",
)

# Live Interactive Trade Plan & Capital / Lot Simulator
tp = decision["trade_plan"]
col_plan, col_calc = st.columns([1.05, 1.25])

with col_plan:
    with st.container(border=True, height="stretch", key="card_ov_plan"):
        render_card_header(
            "Panduan titik harga beli & jual",
            subtitle="Level otomatis berdasarkan lantai penahan bawah (Support), atap atas (Resistance), dan ayunan harian.",
        )
        st.table(
            {
                "Rentang Harga Beli Ideal": f"{format_currency(tp['entry_low'], curr)} s/d {format_currency(tp['entry_high'], curr)}",
                "Harga Tengah Beli": format_currency(tp["entry_price"], curr),
                "Target Jual Untung 1": format_currency(tp["tp1_price"], curr),
                "Target Jual Untung 2": format_currency(tp["tp2_price"], curr),
                "Batas Jual Pengaman (SL)": format_currency(tp["stop_loss_price"], curr),
                "Perbandingan Risiko vs Untung": f"1 : {tp['rr_ratio']:.2f}",
                "Lantai Penahan Bawah (S1 / S2)": " / ".join(format_currency(x, curr) for x in sr_info["supports"]),
                "Atap Penahan Atas (R1 / R2)": " / ".join(format_currency(x, curr) for x in sr_info["resistances"]),
            },
            border="horizontal",
            alt=f"Panduan harga beli, target jual untung, dan batas jual pengaman untuk {ticker}",
        )

with col_calc:
    with st.container(border=True, height="stretch", key="card_ov_calc"):
        render_card_header(
            "Simulasi modal & jumlah lot aman",
            subtitle="Aturan aman pemula: batasi risiko rugi maksimal 1% sampai 2% dari total modal per transaksi.",
        )
        default_cap = 10_000_000.0 if is_idx else 2_500.0
        step_cap = 1_000_000.0 if is_idx else 500.0
        c1, c2 = st.columns(2)
        capital = c1.number_input(
            f"Uang modal ({curr})",
            min_value=100.0,
            value=default_cap,
            step=step_cap,
            key=f"calc_cap_{curr}",
        )
        max_risk_pct = c2.slider(
            "Batas rugi maksimal (%)",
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
                "Batas beli aman",
                f"{sizing['lots']:,} lot",
                delta=f"{sizing['shares']:,} lembar",
                delta_color="off",
                delta_arrow="off",
                border=False,
            )
        else:
            sc1.metric("Batas beli aman", f"{sizing['shares']:,} lembar", border=False)
        sc2.metric(
            "Rugi kena SL",
            format_currency(sizing["actual_risk_amount"], curr),
            delta=f"{sizing['actual_risk_pct']:.2f}% modal",
            delta_color="off",
            delta_arrow="off",
            help="Perkiraan kerugian maksimal jika harga menyentuh batas jual pengaman (Stop Loss).",
            border=False,
        )
        sc3.metric(
            "Potensi Target 1",
            format_currency(sizing["potential_profit"], curr),
            delta=f"Rasio {sizing['rr_ratio']:.2f}x",
            delta_color="green",
            delta_arrow="off",
            help="Perkiraan keuntungan jika harga berhasil mencapai Target Jual Untung 1.",
            border=False,
        )
        cap_used_txt = f"{sizing['capital_used_pct']:.1f}% modal"
        render_insight_paragraph(
            f"Total dana terpakai: {hl(format_currency(sizing['position_value'], curr), 'blue')} "
            f"({hl(cap_used_txt, 'ink')}) &bull; "
            f"Batas anggaran risiko Anda: {hl(format_currency(sizing['risk_budget'], curr), 'orange')}."
        )

# What-If Scenarios & Market Drop Stress Test
sc_col, st_col = st.columns(2)
with sc_col:
    with st.container(border=True, height="stretch", key="card_ov_scen"):
        render_card_header(
            "Jika pasar bagus, normal, atau buruk",
            subtitle="Tiga skenario kemungkinan harga (Bull / Base / Bear) di akhir periode prediksi.",
        )
        scen_df = pd.DataFrame(decision["scenarios"])
        st.dataframe(
            scen_df,
            hide_index=True,
            column_config={
                "Target Harga": st.column_config.NumberColumn("Target Harga", format="%,.2f"),
                "Potensi Return (%)": st.column_config.NumberColumn("Perubahan (%)", format="%+.2f%%"),
            },
            alt="Simulasi target harga skenario optimis, normal, dan pesimis",
        )

with st_col:
    with st.container(border=True, height="stretch", key="card_ov_stress"):
        render_card_header(
            "Uji ketahanan jika bursa anjlok",
            subtitle="Estimasi dampak pada harga saham ini apabila indeks pasar tiba-tiba jatuh tajam.",
        )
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

# Progressive Disclosure Expander: Full Daily Forecast Table + CSV Export
with st.expander("Lihat tabel angka prediksi harian lengkap & unduh file CSV"):
    st.caption("Angka proyeksi harian dari hari bursa pertama hingga akhir horizon prediksi.")
    fc_table = pd.DataFrame(
        {
            "Tanggal": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in target_fc.dates],
            "Prediksi Kuantitatif": ensemble_fc.predicted.round(2),
            "Prediksi + Berita": target_fc.predicted.round(2),
            "Batas Bawah (80%)": target_fc.lower_80.round(2),
            "Batas Atas (80%)": target_fc.upper_80.round(2),
            "Potensi (%)": ((target_fc.predicted / max(last_px, 1e-6) - 1.0) * 100.0).round(2),
        }
    )
    st.dataframe(
        fc_table,
        hide_index=True,
        column_config={
            "Prediksi Kuantitatif": st.column_config.NumberColumn(format="%,.2f"),
            "Prediksi + Berita": st.column_config.NumberColumn(format="%,.2f"),
            "Batas Bawah (80%)": st.column_config.NumberColumn(format="%,.2f"),
            "Batas Atas (80%)": st.column_config.NumberColumn(format="%,.2f"),
            "Potensi (%)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
        alt=f"Tabel proyeksi harga harian {ticker}",
    )
    st.download_button(
        "Unduh tabel prediksi (CSV)",
        data=fc_table.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_{ticker}_{horizon}d.csv",
        mime="text/csv",
        width="content",
    )

render_obscura_footer()
