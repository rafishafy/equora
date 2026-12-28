"""Page 5: CFA-Style Equity Research Lab (Financials, DuPont, Peers, CAPM/WACC, RI/DCF, Blended TP, Thesis & Exports)."""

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
from src.ui_components import render_stock_header

res = get_active_analysis()
ticker = res["ticker"]
fund = res["fundamentals"]
curr = fund["currency"]
fm = fund["metrics"]
last_px = res["last_price"]
target_fc = res["target_fc"]
usdidr_rate = float(res.get("usdidr_rate", 16200.0))

render_stock_header(res, "Toolkit fundamental, CAPM/WACC, valuasi wajar & laporan lomba", ":material/account_balance:")

# Sanitize displayed PBV / P/E on dual-currency IDX stocks (e.g., ADRO.JK USD bookValue / IDR price bug in yfinance)
disp_pe = fm.get("trailing_pe")
disp_pbv = fm.get("pbv")
if fund.get("financial_currency") == "USD" and curr == "IDR" and usdidr_rate > 1000:
    if disp_pbv is not None and disp_pbv > 250.0:
        disp_pbv = round(disp_pbv / usdidr_rate, 2)
    if disp_pe is not None and disp_pe > 500.0:
        disp_pe = round(disp_pe / usdidr_rate, 2)

# 1. Fundamental Ratio Scorecard
with st.container(border=True):
    st.subheader("Scorecard rasio fundamental utama", icon=":material/fact_check:")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("P/E (TTM)", f"{disp_pe:.2f}x" if disp_pe else "-", border=True, height="stretch")
    r2.metric("PBV", f"{disp_pbv:.2f}x" if disp_pbv else "-", border=True, height="stretch")
    r3.metric("ROE", f"{fm['roe_pct']:.1f}%" if fm.get("roe_pct") is not None else "-", border=True, height="stretch")
    r4.metric("Net Margin", f"{fm['net_margin_pct']:.1f}%" if fm.get("net_margin_pct") is not None else "-", border=True, height="stretch")

    r5, r6, r7, r8 = st.columns(4)
    r5.metric("ROA", f"{fm['roa_pct']:.1f}%" if fm.get("roa_pct") is not None else "-", border=True, height="stretch")
    r6.metric("DER", f"{fm['der']:.2f}x" if fm.get("der") is not None else "-", border=True, height="stretch")
    r7.metric("Current Ratio", f"{fm['current_ratio']:.2f}x" if fm.get("current_ratio") is not None else "-", border=True, height="stretch")
    r8.metric("Dividend Yield", f"{fm['dividend_yield_pct']:.2f}%" if fm.get("dividend_yield_pct") is not None else "-", border=True, height="stretch")

# 2. Scaled Financial Trends + CAGR & 3-Step DuPont ROE
fin_df, unit_label, growth_summary = extract_financial_trends(fund, usdidr_rate=usdidr_rate)
dupont = compute_dupont_analysis(fund)

col_fin, col_dup = st.columns([1.2, 1.0])
with col_fin:
    with st.container(border=True, height="stretch"):
        st.subheader("Tren kinerja keuangan tahunan", icon=":material/bar_chart:")
        if growth_summary.get("fx_note"):
            st.caption(f":material/currency_exchange: {growth_summary['fx_note']}")
        cagr_parts = []
        if growth_summary.get("rev_cagr_pct") is not None:
            cagr_parts.append(f"CAGR Pendapatan: **{growth_summary['rev_cagr_pct']:+.1f}%**")
        if growth_summary.get("ni_cagr_pct") is not None:
            cagr_parts.append(f"CAGR Laba Bersih: **{growth_summary['ni_cagr_pct']:+.1f}%**")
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
    with st.container(border=True, height="stretch"):
        st.subheader("3-Step DuPont ROE breakdown", icon=":material/account_tree:")
        if dupont["available"]:
            st.dataframe(
                dupont["df"],
                hide_index=True,
                column_config={
                    "Tahun": st.column_config.TextColumn("Tahun", width="small"),
                    "Net Margin (%)": st.column_config.NumberColumn("Net Margin", format="%.1f%%"),
                    "Asset Turnover (x)": st.column_config.NumberColumn("Asset Turn.", format="%.2fx"),
                    "Equity Multiplier (x)": st.column_config.NumberColumn("Eq. Mult.", format="%.2fx"),
                    "DuPont ROE (%)": st.column_config.NumberColumn("ROE", format="%.1f%%"),
                },
                alt=f"Dekomposisi DuPont 3-tahap ROE {ticker}",
            )
        st.markdown(dupont["diagnosis"])

# 3. Automated Peer Comparison
with st.container(border=True):
    st.subheader("Perbandingan kompetitor sektor (peer comparison)", icon=":material/compare_arrows:")
    peer_list = resolve_peer_tickers(ticker, fund)
    with st.spinner("Memuat perbandingan kompetitor..."):
        peers_df = fetch_peer_comparison(ticker, tuple(peer_list), usdidr_rate=usdidr_rate)
    fund_for_bench = dict(fund)
    fund_for_bench["metrics"] = dict(fm, trailing_pe=disp_pe, pbv=disp_pbv)
    peer_bench = derive_peer_benchmark_multiples(fund_for_bench, peers_df)
    st.caption(f"Posisi relatif vs sektor: {peer_bench['diagnosis']}")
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
                "Div Yield (%)": st.column_config.NumberColumn("Yield", format="%.2f%%"),
                "Return 1T (%)": st.column_config.NumberColumn("1T", format="%+.1f%%"),
            },
            alt=f"Perbandingan valuasi dan profitabilitas {ticker} dibanding kompetitor",
        )
    else:
        st.info("Belum berhasil memuat data kompetitor saat ini.")

# 4. CAPM / WACC Breakdown, Ticker-Scoped Valuation Sliders, Blended 12M Target & Football Field
capm_info = compute_capm_wacc(
    fund,
    empirical_beta=res.get("macro_info", {}).get("beta"),
    usdidr_rate=usdidr_rate,
)

# Historical growth auto-seed (clipped cleanly inside slider range)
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

with st.container(border=True):
    st.subheader("Valuasi wajar (CAPM/WACC, DCF/Residual Income) & Football Field", icon=":material/price_check:")

    # Transparent CAPM/WACC summary for Equity Research competition judges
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

    # Ticker-scoped keys so switching stocks automatically resets every slider to that stock's real fundamentals!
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
        "Terminal growth g (%)",
        1.0,
        6.0,
        float(default_gt),
        0.25,
        key=f"val_gt_{ticker}",
    )

    sl4, sl5 = st.columns(2)
    target_pe = sl4.slider(
        "Target P/E multiple (acuan peers)",
        5.0,
        50.0,
        float(peer_bench["target_pe"]),
        0.5,
        key=f"val_pe_{ticker}",
    )
    target_pbv = sl5.slider(
        "Target PBV multiple (acuan peers)",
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

    v1, v2, v3, v4 = st.columns(4)
    v1.metric(
        "Rating 12M (Blended)",
        valuation["rating"],
        delta=f"{valuation['blended_upside_pct']:+.1f}% vs pasar",
        delta_color=valuation["rating_color"],
        delta_arrow="off",
        icon=":material/workspace_premium:",
        border=True,
        height="stretch",
    )
    v2.metric(
        "Blended 12M Target",
        format_currency(valuation["blended_target"], curr),
        delta="50% Intrinsik + 50% Peers",
        delta_color="off",
        delta_arrow="off",
        icon=":material/flag:",
        border=True,
        height="stretch",
    )
    v3.metric(
        "Intrinsic Fair Value",
        format_currency(valuation["fair_value"], curr),
        delta=f"{valuation['upside_pct']:+.1f}% MoS",
        icon=":material/calculate:",
        border=True,
        height="stretch",
    )
    v4.metric(
        "Harga saat ini",
        format_currency(last_px, curr),
        delta=f"P/E TP: {format_currency(valuation['pe_fair_value'], curr)}" if valuation.get("pe_fair_value") else None,
        delta_color="off",
        delta_arrow="off",
        icon=":material/payments:",
        border=True,
        height="stretch",
    )

    st.markdown("**Football Field valuation chart** *(garis kuning = harga saat ini • garis hijau = Blended 12M Target)*")
    st.altair_chart(
        build_football_field_chart(
            valuation["football_df"],
            current_price=last_px,
            blended_target=valuation["blended_target"],
        ),
        alt=f"Football Field chart perbandingan rentang valuasi {ticker}",
    )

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

# 5. On-Screen Investment Thesis (Bull Catalysts vs Key Risks)
thesis = build_investment_thesis(
    fundamentals=fund,
    valuation=valuation,
    peer_bench=peer_bench,
    dupont_info=dupont,
    decision=res["decision"],
    growth_summary=growth_summary,
    sentiment=res["sentiment_info"],
)
with st.container(border=True):
    st.subheader("Investment thesis otomatis (siap slide lomba)", icon=":material/description:")
    b_col, r_col = st.columns(2)
    with b_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/trending_up: Bull Case — Katalis Utama**")
            for item in thesis["bull_catalysts"]:
                st.markdown(f"- {item}")
    with r_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/warning: Bear Case — Risiko Investasi**")
            for item in thesis["key_risks"]:
                st.markdown(f"- {item}")

# 6. One-Click Export Pack for Competitions
with st.container(border=True):
    st.subheader("Ekspor laporan siap lomba (Equity Research pack)", icon=":material/download:")
    st.caption(
        "Unduh laporan ringkas HTML (buka di browser → Ctrl+P → Save as PDF untuk lampiran lomba) atau versi Markdown."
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
            icon=":material/picture_as_pdf:",
            width="content",
        )
        st.download_button(
            "Unduh ringkasan Markdown (.md)",
            data=md_report.encode("utf-8"),
            file_name=f"equity_research_{ticker}.md",
            mime="text/markdown",
            icon=":material/description:",
            width="content",
        )
