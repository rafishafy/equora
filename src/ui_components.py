"""Shared polished UI components across Equora pages."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.data_loader import format_currency


def render_stock_header(res: dict[str, Any], page_subtitle: str, icon: str) -> None:
    """Consistent, untruncated stock hero banner for ticker-focused pages."""
    ticker = res["ticker"]
    fund = res["fundamentals"]
    curr = fund["currency"]
    last_px = res["last_price"]
    feat_df = res["feat_df"]
    seasonality = res["seasonality"]
    hurst_info = res.get("hurst_info", {})
    macro = res["macro_info"]
    sentiment = res["sentiment_info"]

    prev_close = float(feat_df["Close"].iloc[-2]) if len(feat_df) >= 2 else last_px
    chg_1d = (last_px / max(prev_close, 1e-6) - 1.0) * 100.0
    spark_hist = feat_df["Close"].tail(30).round(2).astype(float).tolist()

    with st.container(border=True):
        left_col, right_col = st.columns([3.0, 1.25], vertical_alignment="center")
        with left_col:
            st.markdown(f"## {icon} {ticker} — {fund['company_name']}")
            st.caption(
                f"{page_subtitle} • Data terakhir {res['last_date'].strftime('%Y-%m-%d')} • "
                f"Sektor: {fund['sector']} • Horizon: {res['horizon']}H"
            )
            market_tag = "IDX" if fund["is_idx"] else "US / Global"
            with st.container(horizontal=True):
                st.badge(f"Pasar: {market_tag}", icon=":material/storefront:", color="blue")
                if hurst_info.get("regime"):
                    st.badge(
                        f"Karakter: {hurst_info['regime'].split(' / ')[0]}",
                        icon=":material/timeline:",
                        color=hurst_info.get("badge_color", "blue"),
                    )
                st.badge(
                    f"Musiman: {seasonality['label']}",
                    icon=":material/calendar_month:",
                    color=seasonality["badge_color"],
                )
                st.badge(
                    f"Indeks: {macro['regime'].split(' / ')[0]}",
                    icon=":material/public:",
                    color=macro["regime_color"],
                )
                st.badge(
                    f"Berita: {sentiment['overall_label'].split(' ')[0]}",
                    icon=":material/newspaper:",
                    color=sentiment["badge_color"],
                )
        with right_col:
            st.metric(
                "Harga terakhir (30H)",
                format_currency(last_px, curr),
                delta=f"{chg_1d:+.2f}%",
                delta_description="1 hari",
                chart_data=spark_hist if len(spark_hist) >= 2 else None,
                chart_type="line",
                border=True,
            )
