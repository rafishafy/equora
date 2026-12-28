"""Page 5: Valuasi Harga Wajar (Bahasa Awam) + Toolkit CFA Equity Research Siap Lomba."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.charts import build_financial_trends_chart, build_football_field_chart
from src.data_loader import format_currency
from src.equity_research import (
    build_investment_thesis,
    compute_capm_wacc,
    compute_dupont_analysis,
    derive_peer_benchmark_multiples,
    extract_financial_trends,
    fetch_peer_comparison,
    generate_research_report_exports,
    resolve_peer_tickers,
    run_intrinsic_valuation,
)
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
last_px = res["last_price"]
target_fc = res["target_fc"]
usdidr_rate = float(res.get("usdidr_rate", 16200.0))

render_stock_header(
    res,
    "VALUASI & LOMBA",
    f"Cek apakah harga saham {ticker} saat ini tergolong murah atau mahal, lihat rapor keuangannya, dan ekspor laporan siap lomba.",
)

# Sanitize displayed PBV / P/E on dual-currency IDX stocks (e.g., ADRO.JK)
disp_pe = fm.get("trailing_pe")
disp_pbv = fm.get("pbv")
if fund.get("financial_currency") == "USD" and curr == "IDR" and usdidr_rate > 1000:
    if disp_pbv is not None and disp_pbv > 250.0:
        disp_pbv = round(disp_pbv / usdidr_rate, 2)
    if disp_pe is not None and disp_pe > 500.0:
        disp_pe = round(disp_pe / usdidr_rate, 2)

# Reserve top slot so layperson Fair-Value Verdict renders FIRST while updating live when sliders below move
verdict_slot = st.container()

# Compute financial trends, DuPont, Peers, and CAPM/WACC defaults
fin_df, unit_label, growth_summary = extract_financial_trends(fund, usdidr_rate=usdidr_rate)
dupont = compute_dupont_analysis(fund)

peer_list = resolve_peer_tickers(ticker, fund)
with st.spinner("Memuat perbandingan perusahaan pesaing..."):
    peers_df = fetch_peer_comparison(ticker, tuple(peer_list), usdidr_rate=usdidr_rate)
fund_for_bench = dict(fund)
fund_for_bench["metrics"] = dict(fm, trailing_pe=disp_pe, pbv=disp_pbv)
peer_bench = derive_peer_benchmark_multiples(fund_for_bench, peers_df)

capm_info = compute_capm_wacc(
    fund,
    empirical_beta=res.get("macro_info", {}).get("beta"),
    usdidr_rate=usdidr_rate,
)

growth_candidates = [
    v
    for v in (
        growth_summary.get("rev_cagr_pct"),
        growth_summary.get("ni_cagr_pct"),
        fm.get("revenue_growth_pct"),
    )
    if v is not None and np.isfinite(v)
]
raw_g1 = float(np.median(growth_candidates)) if growth_candidates else 9.0
default_g1 = round(float(np.clip(raw_g1, 3.0, 20.0)) * 2.0) / 2.0
default_gt = 4.5 if fund["is_idx"] else 3.0

render_pixel_cloud_divider()

# 8 Fundamental Health Ratios
with st.container(border=True, key="card_er_ratios"):
    render_card_header(
        "Rapor kesehatan keuangan (8 rasio utama)",
        subtitle="Arahkan kursor ke tanda tanya (?) di tiap indikator untuk membaca arti singkatnya.",
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric(
        "P/E (Tahun balik modal)",
        f"{disp_pe:.2f}x" if disp_pe else "-",
        help="Harga saham dibagi laba per lembar. Makin kecil angkanya dibanding pesaing, biasanya makin murah.",
        border=False,
    )
    r2.metric(
        "PBV (Harga vs modal)",
        f"{disp_pbv:.2f}x" if disp_pbv else "-",
        help="Perbandingan harga saham terhadap nilai kekayaan bersih (ekuitas) perusahaan per lembar.",
        border=False,
    )
    r3.metric(
        "ROE (Efisiensi laba)",
        f"{fm['roe_pct']:.1f}%" if fm.get("roe_pct") is not None else "-",
        help="Seberapa pintar perusahaan menghasilkan laba dari modal pemegang saham. Di atas 15% tergolong kuat.",
        border=False,
    )
    r4.metric(
        "Margin laba bersih",
        f"{fm['net_margin_pct']:.1f}%" if fm.get("net_margin_pct") is not None else "-",
        help="Dari setiap Rp 100 pendapatan, berapa rupiah yang benar-benar menjadi keuntungan bersih.",
        border=False,
    )

    st.space("small")
    r5, r6, r7, r8 = st.columns(4)
    r5.metric(
        "ROA (Hasil total aset)",
        f"{fm['roa_pct']:.1f}%" if fm.get("roa_pct") is not None else "-",
        help="Seberapa produktif seluruh aset perusahaan dalam menghasilkan keuntungan bersih.",
        border=False,
    )
    r6.metric(
        "DER (Utang vs modal)",
        f"{fm['der']:.2f}x" if fm.get("der") is not None else "-",
        help="Perbandingan utang terhadap modal sendiri. Pada perusahaan non-bank, di bawah 1.0x lebih aman.",
        border=False,
    )
    r7.metric(
        "Current Ratio (Kas)",
        f"{fm['current_ratio']:.2f}x" if fm.get("current_ratio") is not None else "-",
        help="Kemampuan aset lancar melunasi kewajiban jangka pendek. Di atas 1.0x berarti likuiditas terjaga.",
        border=False,
    )
    r8.metric(
        "Yield dividen",
        f"{fm['dividend_yield_pct']:.2f}%" if fm.get("dividend_yield_pct") is not None else "-",
        help="Perkiraan persentase bagi hasil tunai tahunan dibandingkan harga saham saat ini.",
        border=False,
    )

# Financial Trends + 3-Step DuPont ROE
col_fin, col_dup = st.columns([1.2, 1.0])
with col_fin:
    with st.container(border=True, height="stretch", key="card_er_fin"):
        render_card_header("Pertumbuhan pendapatan & laba tahunan")
        if growth_summary.get("fx_note"):
            st.caption(growth_summary["fx_note"])
        cagr_parts = []
        if growth_summary.get("rev_cagr_pct") is not None:
            cagr_parts.append(f"Pertumbuhan Pendapatan/thn: **{growth_summary['rev_cagr_pct']:+.1f}%**")
        if growth_summary.get("ni_cagr_pct") is not None:
            cagr_parts.append(f"Pertumbuhan Laba Bersih/thn: **{growth_summary['ni_cagr_pct']:+.1f}%**")
        if cagr_parts:
            st.markdown(" • ".join(cagr_parts))
        if not fin_df.empty:
            st.altair_chart(
                build_financial_trends_chart(fin_df, unit_label=unit_label),
                alt=f"Tren pendapatan, laba usaha, laba bersih, dan free cash flow {ticker} dalam {unit_label}",
            )
        else:
            st.info("Laporan keuangan tahunan belum tersedia dari sumber data untuk instrumen ini.")

with col_dup:
    with st.container(border=True, height="stretch", key="card_er_dup"):
        render_card_header(
            "Sumber mesin laba (3-Step DuPont)",
            subtitle="Membedah apakah efisiensi laba (ROE) berasal dari untung tebal, perputaran cepat, atau dorongan utang.",
        )
        if dupont["available"]:
            st.dataframe(
                dupont["df"],
                hide_index=True,
                column_config={
                    "Tahun": st.column_config.TextColumn("Tahun", width="small"),
                    "Net Margin (%)": st.column_config.NumberColumn("Margin", format="%.1f%%"),
                    "Asset Turnover (x)": st.column_config.NumberColumn("Perputaran", format="%.2fx"),
                    "Equity Multiplier (x)": st.column_config.NumberColumn("Leverage", format="%.2fx"),
                    "DuPont ROE (%)": st.column_config.NumberColumn("ROE", format="%.1f%%"),
                },
                alt=f"Dekomposisi DuPont 3-tahap ROE {ticker}",
            )
        st.markdown(dupont["diagnosis"])

# Sector Peer Comparison
with st.container(border=True, key="card_er_peers"):
    render_card_header(
        "Perbandingan dengan perusahaan pesaing satu sektor",
        subtitle=f"Posisi relatif dibanding pesaing: {peer_bench['diagnosis']}",
    )
    if not peers_df.empty:
        st.dataframe(
            peers_df,
            hide_index=True,
            column_config={
                "Harga": st.column_config.NumberColumn(format="%,.2f"),
                "P/E (x)": st.column_config.NumberColumn("P/E", format="%.1fx"),
                "PBV (x)": st.column_config.NumberColumn("PBV", format="%.2fx"),
                "ROE (%)": st.column_config.NumberColumn("ROE", format="%.1f%%"),
                "Net Margin (%)": st.column_config.NumberColumn("Margin", format="%.1f%%"),
                "DER (x)": st.column_config.NumberColumn("DER", format="%.2fx"),
                "Div Yield (%)": st.column_config.NumberColumn("Dividen", format="%.2f%%"),
                "Return 1T (%)": st.column_config.NumberColumn("1 Tahun", format="%+.1f%%"),
            },
            alt=f"Perbandingan valuasi dan profitabilitas {ticker} dibanding kompetitor",
        )
    else:
        st.info("Belum berhasil memuat data perusahaan pesaing saat ini.")

render_pixel_cloud_divider()

# Interactive Analyst Lab (Progressive Disclosure for CFA sliders & sensitivity matrix)
with st.container(border=True, key="card_er_lab"):
    render_card_header(
        "Laboratorium asumsi valuasi (untuk analis & lomba)",
        subtitle="Nilai bawaan sudah dihitung otomatis dari CAPM/WACC dan rata-rata pesaing sektor. Buka panel di bawah untuk mengubah asumsi.",
    )
    with st.expander("Buka pengaturan asumsi valuasi (CAPM / WACC / DCF) & matriks sensitivitas 5×5", expanded=False):
        capm_desc = (
            f"**{capm_info['mode']}:** `{capm_info['raw_discount_rate_pct']:.2f}%` "
            f"(Risk-Free Rate `Rf = {capm_info['rf_pct']:.2f}%` • Beta `{capm_info['beta']:.2f}x` • "
            f"ERP `{capm_info['erp_pct']:.2f}%` → Cost of Equity `Ke = {capm_info['ke_pct']:.2f}%`"
        )
        if capm_info["kd_after_tax_pct"] is not None:
            capm_desc += (
                f" • Bobot Ekuitas/Utang `{capm_info['equity_weight_pct']:.0f}% / {capm_info['debt_weight_pct']:.0f}%` • "
                f"Kd after-tax `{capm_info['kd_after_tax_pct']:.2f}%`)"
            )
        else:
            capm_desc += ")"
        st.caption(capm_desc)

        sl1, sl2, sl3 = st.columns(3)
        wacc_pct = sl1.slider(
            "Discount rate / WACC (%)",
            6.0,
            18.0,
            float(capm_info["discount_rate_pct"]),
            0.5,
            key=f"val_wacc_{ticker}",
        )
        growth_5y = sl2.slider(
            "Pertumbuhan 5 tahun (%)",
            -2.0,
            25.0,
            float(default_g1),
            0.5,
            key=f"val_g1_{ticker}",
        )
        term_g = sl3.slider(
            "Pertumbuhan jangka panjang g (%)",
            1.0,
            6.0,
            float(default_gt),
            0.25,
            key=f"val_gt_{ticker}",
        )

        sl4, sl5 = st.columns(2)
        target_pe = sl4.slider(
            "Target P/E multiple (acuan pesaing)",
            5.0,
            50.0,
            float(peer_bench["target_pe"]),
            0.5,
            key=f"val_pe_{ticker}",
        )
        target_pbv = sl5.slider(
            "Target PBV multiple (acuan pesaing)",
            0.5,
            15.0,
            float(peer_bench["target_pbv"]),
            0.1,
            key=f"val_pbv_{ticker}",
        )

        valuation = run_intrinsic_valuation(
            fundamentals=fund,
            current_price=last_px,
            quant_lo=float(target_fc.lower_80[-1]),
            quant_hi=float(target_fc.upper_80[-1]),
            discount_rate_pct=wacc_pct,
            growth_stage1_pct=growth_5y,
            terminal_growth_pct=term_g,
            target_pe=target_pe,
            target_pbv=target_pbv,
            usdidr_rate=usdidr_rate,
        )

        method_caption = f"Metode intrinsik aktif: **{valuation['method_used']}**"
        if valuation.get("fx_note"):
            method_caption += f" • {valuation['fx_note']}"
        st.caption(method_caption)

        st.markdown("**Matriks sensitivitas valuasi intrinsik (Discount Rate vs Terminal Growth)**")
        sens_df = valuation["sensitivity_df"]
        sens_cfg = {
            col: st.column_config.NumberColumn(col, format="%,.2f")
            for col in sens_df.columns
            if col != "Discount Rate \\ g_T"
        }
        st.dataframe(
            sens_df,
            hide_index=True,
            column_config=sens_cfg,
            alt=f"Tabel matriks sensitivitas valuasi untuk {ticker}",
        )

# Populate Top Verdict Slot (renders at top of page with live slider results)
rating_plain_map = {
    "BUY": ("Masih Diskon / Di Bawah Nilai Wajar", "Harga saham di pasar saat ini masih lebih murah dibanding estimasi nilai wajar 12 bulannya."),
    "HOLD": ("Mendekati Harga Wajar", "Harga saham di pasar saat ini sudah cukup sejalan dengan estimasi nilai wajar bisnisnya."),
    "SELL": ("Sudah Cukup Mahal (Premium)", "Harga saham di pasar saat ini berada di atas estimasi nilai wajar jangka menengahnya."),
}
val_headline, val_desc = rating_plain_map.get(
    valuation["rating"],
    (valuation["rating"], "Bandingkan harga pasar saat ini dengan kisaran nilai wajar dari berbagai metode di bawah."),
)

with verdict_slot:
    upside_tone = "green" if valuation["blended_upside_pct"] >= 0 else "red"
    with st.container(border=True, key="card_er_verdict"):
        render_card_header(
            "Apakah harganya wajar?",
            "trophy",
            highlight=val_headline,
            highlight_tone=valuation["rating_color"],
        )
        upside_txt = f"{valuation['blended_upside_pct']:+.1f}% vs pasar"
        render_insight_paragraph(
            f"{val_desc} Harga saat ini {hl(format_currency(last_px, curr), 'ink')}, "
            f"sedangkan target nilai wajar gabungan 12 bulan berada di "
            f"{hl(format_currency(valuation['blended_target'], curr), 'blue')} "
            f"({hl(upside_txt, upside_tone)})."
        )

        v1, v2, v3, v4 = st.columns(4)
        v1.metric(
            "Rating riset 12B",
            valuation["rating"],
            delta=f"{valuation['blended_upside_pct']:+.1f}% vs pasar",
            delta_color=valuation["rating_color"],
            delta_arrow="off",
            border=False,
        )
        v2.metric(
            "Target nilai wajar 12B",
            format_currency(valuation["blended_target"], curr),
            delta="50% Intrinsik + 50% Pesaing",
            delta_color="off",
            delta_arrow="off",
            border=False,
        )
        v3.metric(
            "Nilai wajar murni",
            format_currency(valuation["fair_value"], curr),
            delta=f"{valuation['upside_pct']:+.1f}% margin",
            help=f"Dihitung dengan metode {valuation['method_used']}.",
            border=False,
        )
        v4.metric(
            "Harga pasar sekarang",
            format_currency(last_px, curr),
            delta=f"Acuan P/E: {format_currency(valuation['pe_fair_value'], curr)}" if valuation.get("pe_fair_value") else None,
            delta_color="off",
            delta_arrow="off",
            border=False,
        )

        st.space("small")
        st.markdown("**Peta rentang nilai wajar (Football Field chart)**")
        st.caption(
            "Balok biru adalah kisaran harga wajar tiap metode dan titik hitam adalah nilai tengahnya. "
            "Garis oranye = harga sekarang • Garis hijau = target nilai wajar 12 bulan."
        )
        st.altair_chart(
            build_football_field_chart(
                valuation["football_df"],
                current_price=last_px,
                blended_target=valuation["blended_target"],
            ),
            alt=f"Football Field chart perbandingan rentang valuasi {ticker}",
        )

# Investment Thesis (Bull Catalysts vs Key Risks)
thesis = build_investment_thesis(
    fundamentals=fund,
    valuation=valuation,
    peer_bench=peer_bench,
    dupont_info=dupont,
    decision=res["decision"],
    growth_summary=growth_summary,
    sentiment=res["sentiment_info"],
)
with st.container(border=True, key="card_er_thesis"):
    render_card_header("Rangkuman alasan investasi (siap bahan slide lomba)")
    b_col, r_col = st.columns(2)
    with b_col:
        with st.container(border=True, height="stretch", key="subcard_er_bull"):
            st.markdown("**:green[Potensi Penggerak Naik (Bull Case)]**")
            for item in thesis["bull_catalysts"]:
                st.markdown(f"- {item}")
    with r_col:
        with st.container(border=True, height="stretch", key="subcard_er_bear"):
            st.markdown("**:red[Risiko yang Perlu Diwaspadai (Bear Case)]**")
            for item in thesis["key_risks"]:
                st.markdown(f"- {item}")

# One-Click Competition Export Pack
with st.container(border=True, key="card_er_export"):
    render_card_header(
        "Unduh laporan riset siap lomba (HTML / PDF & Markdown)",
        subtitle="Buka file HTML di browser lalu tekan Ctrl+P → Save as PDF untuk langsung mendapatkan laporan rapi bergaya Equity Research.",
    )
    md_report, html_report = generate_research_report_exports(
        fundamentals=fund,
        decision=res["decision"],
        valuation=valuation,
        seasonality=res["seasonality"],
        sentiment=res["sentiment_info"],
        backtest_info=res["backtest_info"],
        dupont_info=dupont,
        peers_df=peers_df,
        current_price=last_px,
        horizon=res["horizon"],
        capm_info=capm_info,
        thesis=thesis,
    )
    with st.container(horizontal=True):
        st.download_button(
            "Unduh laporan HTML (siap Save as PDF)",
            data=html_report.encode("utf-8"),
            file_name=f"equity_research_{ticker}.html",
            mime="text/html",
            type="primary",
            width="content",
        )
        st.download_button(
            "Unduh ringkasan Markdown (.md)",
            data=md_report.encode("utf-8"),
            file_name=f"equity_research_{ticker}.md",
            mime="text/markdown",
            width="content",
        )

render_obscura_footer()
