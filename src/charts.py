"""Theme-consistent ECharts & Altair chart builders for Equora (Dark Mode)."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from src.models.base import ForecastResult

UP_COLOR = "#34D399"
DOWN_COLOR = "#F87171"
BLUE_COLOR = "#60A5FA"
VIOLET_COLOR = "#A78BFA"
YELLOW_COLOR = "#FBBF24"
ORANGE_COLOR = "#FB923C"
SLATE_COLOR = "#94A3B8"

_DARK_TOOLTIP_STYLE: dict[str, Any] = {
    "backgroundColor": "#0F172A",
    "borderColor": "#334155",
    "borderWidth": 1,
    "textStyle": {"color": "#F1F5F9", "fontSize": 12},
}


def build_candlestick_forecast_option(
    feat_df: pd.DataFrame,
    ensemble_fc: ForecastResult,
    sentiment_fc: ForecastResult,
    model_results: dict[str, ForecastResult],
    sr_info: dict[str, Any],
    show_ema: bool = True,
    show_bb: bool = False,
    show_models: bool = False,
    hist_bars: int = 130,
) -> dict[str, Any]:
    """Build TradingView-style 2-pane (Candlestick+Forecast & Volume) ECharts option with zero nulls in OHLC/Volume."""
    hist = feat_df.tail(min(len(feat_df), hist_bars)).copy()
    hist_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in hist.index]
    fut_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in ensemble_fc.dates]
    all_dates = hist_dates + fut_dates

    n_hist = len(hist_dates)
    last_close = round(float(hist["Close"].iloc[-1]), 2)

    # IMPORTANT: ECharts candlestick (whiskerBoxCommon) crashes with
    # "Cannot read properties of null (reading 'value')" if data contains None/null.
    # Supply ONLY the n_hist valid [open, close, low, high] arrays; ECharts aligns them to 0..n_hist-1.
    candle_data: list[list[float]] = [
        [
            round(float(r["Open"]), 2),
            round(float(r["Close"]), 2),
            round(float(r["Low"]), 2),
            round(float(r["High"]), 2),
        ]
        for _, r in hist.iterrows()
    ]

    volume_data: list[dict[str, Any]] = [
        {
            "value": int(max(0.0, float(r["Volume"]))),
            "itemStyle": {
                "color": "rgba(52, 211, 153, 0.55)"
                if float(r["Close"]) >= float(r["Open"])
                else "rgba(248, 113, 113, 0.55)"
            },
        }
        for _, r in hist.iterrows()
    ]

    # Bridge point on last historical date so forecast lines connect seamlessly
    def _fut_line(arr: np.ndarray) -> list[float | None]:
        return [None] * (n_hist - 1) + [last_close] + [round(float(x), 2) for x in arr]

    # Stacked confidence interval band (lower base + span width)
    lo_vals = [None] * (n_hist - 1) + [last_close] + [round(float(x), 2) for x in ensemble_fc.lower_80]
    hi_vals = [None] * (n_hist - 1) + [last_close] + [round(float(x), 2) for x in ensemble_fc.upper_80]
    band_width = (
        [None] * (n_hist - 1)
        + [0.0]
        + [round(max(0.0, float(h - l)), 2) for h, l in zip(ensemble_fc.upper_80, ensemble_fc.lower_80)]
    )

    series: list[dict[str, Any]] = [
        {
            "name": "Harga (OHLC)",
            "type": "candlestick",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": candle_data,
            "itemStyle": {
                "color": UP_COLOR,
                "color0": DOWN_COLOR,
                "borderColor": UP_COLOR,
                "borderColor0": DOWN_COLOR,
            },
            "markLine": {
                "symbol": ["none", "none"],
                "silent": True,
                "lineStyle": {"type": "dashed", "width": 1},
                "label": {"position": "insideEndTop", "fontSize": 10},
                "data": [
                    {
                        "yAxis": round(float(sr_info["nearest_support"]), 2),
                        "name": "Support",
                        "lineStyle": {"color": UP_COLOR, "opacity": 0.72},
                        "label": {"formatter": "S1: {c}", "color": UP_COLOR},
                    },
                    {
                        "yAxis": round(float(sr_info["nearest_resistance"]), 2),
                        "name": "Resistance",
                        "lineStyle": {"color": DOWN_COLOR, "opacity": 0.72},
                        "label": {"formatter": "R1: {c}", "color": DOWN_COLOR},
                    },
                    {
                        "xAxis": hist_dates[-1],
                        "name": "Batas Forecast",
                        "lineStyle": {"color": SLATE_COLOR, "type": "dotted", "opacity": 0.65},
                        "label": {"formatter": "Mulai Forecast", "color": SLATE_COLOR},
                    },
                ],
            },
        },
        {
            "name": "_ci_base",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": lo_vals,
            "stack": "ci_band",
            "symbol": "none",
            "lineStyle": {"opacity": 0},
            "tooltip": {"show": False},
        },
        {
            "name": "Rentang 80% CI",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": band_width,
            "stack": "ci_band",
            "symbol": "none",
            "lineStyle": {"opacity": 0},
            "areaStyle": {"color": "rgba(96, 165, 250, 0.20)"},
            "tooltip": {"show": False},
        },
        {
            "name": "Batas Atas 80%",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": hi_vals,
            "showSymbol": False,
            "lineStyle": {"color": "rgba(96, 165, 250, 0.50)", "width": 1, "type": "dotted"},
            "itemStyle": {"color": BLUE_COLOR},
        },
        {
            "name": "Batas Bawah 80%",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": lo_vals,
            "showSymbol": False,
            "lineStyle": {"color": "rgba(96, 165, 250, 0.50)", "width": 1, "type": "dotted"},
            "itemStyle": {"color": BLUE_COLOR},
        },
        {
            "name": "Forecast Ensemble",
            "type": "line",
            "xAxisIndex": 0,
            "yAxisIndex": 0,
            "data": _fut_line(ensemble_fc.predicted),
            "showSymbol": False,
            "smooth": False,
            "lineStyle": {"color": BLUE_COLOR, "width": 2.6},
            "itemStyle": {"color": BLUE_COLOR},
            "markPoint": {
                "symbol": "circle",
                "symbolSize": 8,
                "label": {
                    "position": "left",
                    "distance": 8,
                    "backgroundColor": "#1E3A5F",
                    "borderColor": BLUE_COLOR,
                    "borderWidth": 1,
                    "borderRadius": 4,
                    "padding": [3, 6],
                    "color": "#F8FAFC",
                    "fontSize": 11,
                    "fontWeight": "bold",
                },
                "itemStyle": {"color": BLUE_COLOR},
                "data": [
                    {
                        "name": "Target",
                        "coord": [all_dates[-1], round(float(ensemble_fc.predicted[-1]), 2)],
                        "value": round(float(ensemble_fc.predicted[-1]), 2),
                    }
                ],
            },
        },
        {
            "name": "Volume",
            "type": "bar",
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "data": volume_data,
        },
    ]

    if sentiment_fc.metadata.get("applied"):
        series.append(
            {
                "name": "Ensemble + Berita",
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": _fut_line(sentiment_fc.predicted),
                "showSymbol": False,
                "smooth": False,
                "lineStyle": {"color": YELLOW_COLOR, "width": 2.3, "type": "dashed"},
                "itemStyle": {"color": YELLOW_COLOR},
            }
        )

    if show_ema:
        ema20_data = [round(float(x), 2) for x in hist["ema_20"]]
        ema50_data = [round(float(x), 2) for x in hist["ema_50"]]
        series.extend(
            [
                {
                    "name": "EMA 20",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": ema20_data,
                    "showSymbol": False,
                    "lineStyle": {"color": "#38BDF8", "width": 1.3, "opacity": 0.85},
                    "itemStyle": {"color": "#38BDF8"},
                },
                {
                    "name": "EMA 50",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": ema50_data,
                    "showSymbol": False,
                    "lineStyle": {"color": VIOLET_COLOR, "width": 1.3, "opacity": 0.85},
                    "itemStyle": {"color": VIOLET_COLOR},
                },
            ]
        )

    if show_bb and "bb_upper" in hist.columns and "bb_lower" in hist.columns:
        bb_up = [round(float(x), 2) for x in hist["bb_upper"]]
        bb_lo = [round(float(x), 2) for x in hist["bb_lower"]]
        series.extend(
            [
                {
                    "name": "BB Upper",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": bb_up,
                    "showSymbol": False,
                    "lineStyle": {"color": "rgba(148, 163, 184, 0.55)", "width": 1.1, "type": "dashed"},
                    "itemStyle": {"color": SLATE_COLOR},
                },
                {
                    "name": "BB Lower",
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": bb_lo,
                    "showSymbol": False,
                    "lineStyle": {"color": "rgba(148, 163, 184, 0.55)", "width": 1.1, "type": "dashed"},
                    "itemStyle": {"color": SLATE_COLOR},
                },
            ]
        )

    if show_models:
        palette = [ORANGE_COLOR, "#2DD4BF", "#E879F9", SLATE_COLOR]
        for idx, (m_name, m_res) in enumerate(model_results.items()):
            col = palette[idx % len(palette)]
            series.append(
                {
                    "name": m_name,
                    "type": "line",
                    "xAxisIndex": 0,
                    "yAxisIndex": 0,
                    "data": _fut_line(m_res.predicted),
                    "showSymbol": False,
                    "lineStyle": {"color": col, "width": 1.3, "type": "dotted"},
                    "itemStyle": {"color": col},
                }
            )

    legend_items = [
        s["name"]
        for s in series
        if s["name"] not in ("_ci_base", "Batas Atas 80%", "Batas Bawah 80%", "Volume")
    ]
    zoom_start = max(0, int((n_hist - min(85, n_hist)) / max(1, len(all_dates)) * 100))

    return {
        "backgroundColor": "transparent",
        "legend": {
            "type": "scroll",
            "top": 2,
            "textStyle": {"color": "#CBD5E1", "fontSize": 12},
            "data": legend_items,
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross", "link": [{"xAxisIndex": "all"}]},
            **_DARK_TOOLTIP_STYLE,
        },
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "grid": [
            {"left": 14, "right": 34, "top": 42, "height": "58%", "containLabel": True},
            {"left": 14, "right": 34, "top": "71%", "height": "14%", "containLabel": True},
        ],
        "xAxis": [
            {
                "type": "category",
                "gridIndex": 0,
                "data": all_dates,
                "boundaryGap": True,
                "axisLine": {"lineStyle": {"color": "#334155"}},
                "axisLabel": {"show": False},
                "axisTick": {"show": False},
            },
            {
                "type": "category",
                "gridIndex": 1,
                "data": all_dates,
                "boundaryGap": True,
                "axisLine": {"lineStyle": {"color": "#334155"}},
                "axisLabel": {"color": "#94A3B8", "fontSize": 11},
            },
        ],
        "yAxis": [
            {
                "type": "value",
                "gridIndex": 0,
                "scale": True,
                "splitLine": {"lineStyle": {"color": "rgba(71, 85, 105, 0.32)"}},
                "axisLabel": {"color": "#94A3B8", "fontSize": 11},
            },
            {
                "type": "value",
                "gridIndex": 1,
                "scale": True,
                "splitNumber": 2,
                "splitLine": {"show": False},
                "axisLabel": {"show": False},
            },
        ],
        "dataZoom": [
            {"type": "inside", "xAxisIndex": [0, 1], "start": zoom_start, "end": 100},
            {
                "type": "slider",
                "xAxisIndex": [0, 1],
                "start": zoom_start,
                "end": 100,
                "bottom": 8,
                "height": 22,
                "borderColor": "#24324D",
                "fillerColor": "rgba(96, 165, 250, 0.16)",
                "textStyle": {"color": "#94A3B8"},
            },
        ],
        "series": series,
    }


def build_rsi_option(feat_df: pd.DataFrame, bars: int = 120) -> dict[str, Any]:
    sub = feat_df.tail(min(len(feat_df), bars)).copy()
    plot_df = pd.DataFrame(
        {
            "Date": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sub.index],
            "RSI_14": np.round(sub["rsi_14"].to_numpy(dtype=float), 2),
        }
    )
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", **_DARK_TOOLTIP_STYLE},
        "dataset": {"source": plot_df},
        "grid": {"left": 12, "right": 18, "top": 20, "bottom": 16, "containLabel": True},
        "xAxis": {"type": "category", "axisLabel": {"color": "#94A3B8", "fontSize": 11}},
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "splitLine": {"lineStyle": {"color": "rgba(71, 85, 105, 0.30)"}},
            "axisLabel": {"color": "#94A3B8", "fontSize": 11},
        },
        "series": [
            {
                "name": "RSI 14",
                "type": "line",
                "encode": {"x": "Date", "y": "RSI_14"},
                "showSymbol": False,
                "lineStyle": {"color": VIOLET_COLOR, "width": 2},
                "markLine": {
                    "symbol": ["none", "none"],
                    "silent": True,
                    "data": [
                        {"yAxis": 70, "lineStyle": {"color": DOWN_COLOR, "type": "dashed"}},
                        {"yAxis": 30, "lineStyle": {"color": UP_COLOR, "type": "dashed"}},
                    ],
                },
            }
        ],
    }


def build_macd_option(feat_df: pd.DataFrame, bars: int = 120) -> dict[str, Any]:
    sub = feat_df.tail(min(len(feat_df), bars)).copy()
    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sub.index]
    hist_vals = [
        {
            "value": round(float(v), 4),
            "itemStyle": {"color": UP_COLOR if v >= 0 else DOWN_COLOR},
        }
        for v in sub["macd_hist"].to_numpy(dtype=float)
    ]
    return {
        "backgroundColor": "transparent",
        "legend": {"top": 0, "textStyle": {"color": "#CBD5E1", "fontSize": 11}},
        "tooltip": {"trigger": "axis", **_DARK_TOOLTIP_STYLE},
        "grid": {"left": 12, "right": 18, "top": 32, "bottom": 16, "containLabel": True},
        "xAxis": {"type": "category", "data": dates, "axisLabel": {"color": "#94A3B8", "fontSize": 11}},
        "yAxis": {
            "type": "value",
            "scale": True,
            "splitLine": {"lineStyle": {"color": "rgba(71, 85, 105, 0.30)"}},
            "axisLabel": {"color": "#94A3B8", "fontSize": 11},
        },
        "series": [
            {"name": "Histogram", "type": "bar", "data": hist_vals},
            {
                "name": "MACD",
                "type": "line",
                "data": [round(float(x), 4) for x in sub["macd"]],
                "showSymbol": False,
                "lineStyle": {"color": BLUE_COLOR, "width": 1.8},
            },
            {
                "name": "Signal",
                "type": "line",
                "data": [round(float(x), 4) for x in sub["macd_signal"]],
                "showSymbol": False,
                "lineStyle": {"color": ORANGE_COLOR, "width": 1.5},
            },
        ],
    }


def build_cmf_volume_option(feat_df: pd.DataFrame, bars: int = 100) -> dict[str, Any]:
    sub = feat_df.tail(min(len(feat_df), bars)).copy()
    plot_df = pd.DataFrame(
        {
            "Date": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in sub.index],
            "CMF_20": np.round(sub["cmf_20"].to_numpy(dtype=float), 3),
        }
    )
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", **_DARK_TOOLTIP_STYLE},
        "dataset": {"source": plot_df},
        "grid": {"left": 14, "right": 38, "top": 18, "bottom": 16, "containLabel": True},
        "xAxis": {"type": "category", "axisLabel": {"color": "#94A3B8", "fontSize": 11}},
        "yAxis": {
            "type": "value",
            "min": -0.5,
            "max": 0.5,
            "splitLine": {"lineStyle": {"color": "rgba(71, 85, 105, 0.30)"}},
            "axisLabel": {"color": "#94A3B8", "fontSize": 11},
        },
        "series": [
            {
                "name": "CMF-20 (Arus Uang)",
                "type": "line",
                "encode": {"x": "Date", "y": "CMF_20"},
                "showSymbol": False,
                "lineStyle": {"color": "#38BDF8", "width": 2},
                "areaStyle": {"color": "rgba(56, 189, 248, 0.16)"},
                "markLine": {
                    "symbol": ["none", "none"],
                    "silent": True,
                    "data": [{"yAxis": 0, "lineStyle": {"color": SLATE_COLOR, "type": "dashed"}}],
                },
            }
        ],
    }


def build_football_field_chart(
    football_df: pd.DataFrame,
    current_price: float,
    blended_target: float | None = None,
) -> alt.Chart:
    """Horizontal CFA Football Field Valuation chart with range bars, midpoint labels & reference rules."""
    base = alt.Chart(football_df).encode(
        y=alt.Y("Method:N", title=None, sort=None, axis=alt.Axis(labelLimit=260, labelFontSize=12)),
    )
    bars = base.mark_bar(size=24, cornerRadius=4, color=BLUE_COLOR, opacity=0.82).encode(
        x=alt.X("Low:Q", title="Estimasi Rentang Harga", scale=alt.Scale(zero=False)),
        x2="High:Q",
        tooltip=[
            alt.Tooltip("Method:N", title="Metode"),
            alt.Tooltip("Low:Q", title="Batas Bawah", format=",.2f"),
            alt.Tooltip("Mid:Q", title="Titik Tengah", format=",.2f"),
            alt.Tooltip("High:Q", title="Batas Atas", format=",.2f"),
        ],
    )
    midpoints = base.mark_point(size=85, filled=True, color="#F8FAFC").encode(x="Mid:Q")
    mid_labels = base.mark_text(dy=-16, fontSize=11, color="#CBD5E1").encode(
        x="Mid:Q",
        text=alt.Text("Mid:Q", format=",.1f"),
    )

    ref_rows = [{"price": float(current_price), "Ref": "Harga Saat Ini"}]
    domain_refs = ["Harga Saat Ini"]
    range_colors = [YELLOW_COLOR]
    if blended_target is not None and blended_target > 0:
        ref_rows.append({"price": float(blended_target), "Ref": "Blended 12M Target"})
        domain_refs.append("Blended 12M Target")
        range_colors.append(UP_COLOR)

    ref_df = pd.DataFrame(ref_rows)
    rules = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=2.2)
        .encode(
            x="price:Q",
            color=alt.Color(
                "Ref:N",
                title="Garis Acuan",
                scale=alt.Scale(domain=domain_refs, range=range_colors),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Ref:N", title="Acuan"),
                alt.Tooltip("price:Q", title="Harga", format=",.2f"),
            ],
        )
    )
    return (bars + midpoints + mid_labels + rules).properties(height=300)


def build_seasonality_bar_chart(monthly_stats: pd.DataFrame) -> alt.Chart:
    """Jan-Des average monthly return bar chart with horizontal month labels."""
    df = monthly_stats.copy()
    df["Color"] = np.where(df["avg_return_pct"] >= 0, "Positif", "Negatif")
    month_order = df["month"].tolist()
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("month:N", title="Bulan", sort=month_order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("avg_return_pct:Q", title="Rata-rata Return (%)"),
            color=alt.Color(
                "Color:N",
                scale=alt.Scale(domain=["Positif", "Negatif"], range=[UP_COLOR, DOWN_COLOR]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("month:N", title="Bulan"),
                alt.Tooltip("avg_return_pct:Q", title="Rata-rata Return (%)", format="+.2f"),
                alt.Tooltip("median_return_pct:Q", title="Median Return (%)", format="+.2f"),
                alt.Tooltip("win_rate_pct:Q", title="Win-Rate Hijau (%)", format=".1f"),
                alt.Tooltip("sample_years:Q", title="Jumlah Sampel (Tahun)"),
            ],
        )
        .properties(height=270)
    )


def build_seasonality_heatmap(heatmap_df: pd.DataFrame) -> alt.Chart:
    """Year x Month return heatmap with horizontal month labels."""
    month_order = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    return (
        alt.Chart(heatmap_df)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X("Month:N", title="Bulan", sort=month_order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Year:N", title="Tahun", sort="descending"),
            color=alt.Color(
                "return_pct:Q",
                title="Return (%)",
                scale=alt.Scale(scheme="redyellowgreen", domainMid=0),
            ),
            tooltip=[
                alt.Tooltip("Year:N", title="Tahun"),
                alt.Tooltip("Month:N", title="Bulan"),
                alt.Tooltip("return_pct:Q", title="Return (%)", format="+.2f"),
            ],
        )
        .properties(height=270)
    )


def build_backtest_chart(df: pd.DataFrame, fold_trajectories: list[dict[str, Any]]) -> alt.Chart:
    """Plot actual historical close vs walk-forward out-of-sample fold predictions."""
    recent_actual = df.tail(min(len(df), 180)).reset_index()
    date_col = recent_actual.columns[0]
    actual_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(recent_actual[date_col]),
            "Price": recent_actual["Close"].astype(float),
            "Series": "Harga Aktual",
        }
    )

    parts = [actual_df]
    for ft in fold_trajectories:
        parts.append(
            pd.DataFrame(
                {
                    "Date": pd.to_datetime(ft["dates"]),
                    "Price": ft["ensemble_pred"].astype(float),
                    "Series": f"Prediksi Fold {ft['fold']}",
                }
            )
        )
    combined = pd.concat(parts, ignore_index=True)

    return (
        alt.Chart(combined)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Date:T", title="Tanggal"),
            y=alt.Y("Price:Q", title="Harga", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", title="Seri"),
            strokeDash=alt.condition(
                alt.datum.Series == "Harga Aktual",
                alt.value([1, 0]),
                alt.value([5, 3]),
            ),
            tooltip=[
                alt.Tooltip("Date:T", title="Tanggal"),
                alt.Tooltip("Series:N", title="Seri"),
                alt.Tooltip("Price:Q", title="Harga", format=",.2f"),
            ],
        )
        .properties(height=320)
    )


def build_financial_trends_chart(fin_df: pd.DataFrame, unit_label: str = "Nilai Nominal") -> alt.Chart:
    """Grouped annual Revenue, Operating Income, Net Income, and Free Cash Flow chart."""
    value_cols = [c for c in ["Pendapatan", "Laba Usaha", "Laba Bersih", "Free Cash Flow"] if c in fin_df.columns]
    melted = fin_df.melt(id_vars=["Tahun"], value_vars=value_cols, var_name="Metrik", value_name="Nilai").dropna()
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Tahun:N", title="Tahun Fiskal", axis=alt.Axis(labelAngle=0)),
            xOffset="Metrik:N",
            y=alt.Y("Nilai:Q", title=unit_label),
            color=alt.Color("Metrik:N", title="Metrik", legend=alt.Legend(orient="top")),
            tooltip=[
                alt.Tooltip("Tahun:N", title="Tahun"),
                alt.Tooltip("Metrik:N", title="Metrik"),
                alt.Tooltip("Nilai:Q", title=unit_label, format=",.2f"),
            ],
        )
        .properties(height=300)
    )


_FEATURE_LABELS_ID: dict[str, str] = {
    "horizon": "Horizon Prediksi (H)",
    "sqrt_horizon": "Akar Horizon (√H)",
    "ewma_vol_daily": "Volatilitas EWMA Harian",
    "volatility_20d": "Volatilitas 20H Tahunan",
    "dist_ema20": "Jarak Harga ke EMA-20",
    "dist_ema50": "Jarak Harga ke EMA-50",
    "z_ema50": "Z-Score Jarak EMA-50",
    "dd_52w": "Drawdown dari Puncak 52M",
    "pos_52w": "Posisi Rentang 52 Minggu",
    "rsi_14": "Momentum RSI-14",
    "macd_hist_norm": "Histogram MACD",
    "bb_pct_b": "Bollinger %B",
    "bb_width": "Lebar Bollinger Band",
    "atr_pct": "ATR Harian (%)",
    "cmf_20": "Arus Uang CMF-20",
    "vol_zscore": "Anomali Volume Z-Score",
    "bench_ret_5d": "Return Indeks Acuan (5H)",
    "bench_ret_20d": "Return Indeks Acuan (20H)",
    "rel_strength_5d": "Relative Strength vs Indeks (5H)",
    "rel_strength_20d": "Relative Strength vs Indeks (20H)",
    "bench_vol_ratio": "Rasio Volatilitas Indeks",
    "fx_ret_20d": "Perubahan Kurs USD/IDR (20H)",
    "gold_ret_20d": "Return Emas Global (20H)",
    "oil_ret_20d": "Return Minyak WTI (20H)",
    "ret_lag_1": "Return 1 Hari",
    "ret_lag_2": "Return 2 Hari",
    "ret_lag_3": "Return 3 Hari",
    "ret_lag_5": "Return 5 Hari",
    "ret_lag_10": "Return 10 Hari",
    "ret_lag_20": "Return 20 Hari",
    "lr_std_5": "Simpangan Return 5H",
    "lr_std_20": "Simpangan Return 20H",
}


def build_feature_importance_chart(top_features: list[tuple[str, float]]) -> alt.Chart:
    """Horizontal bar chart of top LightGBM predictors with readable Indonesian labels."""
    rows = [
        {"Fitur": _FEATURE_LABELS_ID.get(k, k), "kontribusi_pct": float(v)}
        for k, v in top_features
    ]
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=BLUE_COLOR)
        .encode(
            x=alt.X("kontribusi_pct:Q", title="Kontribusi Gain (%)"),
            y=alt.Y("Fitur:N", title=None, sort="-x", axis=alt.Axis(labelLimit=240)),
            tooltip=[
                alt.Tooltip("Fitur:N", title="Fitur Prediktor"),
                alt.Tooltip("kontribusi_pct:Q", title="Kontribusi (%)", format=".1f"),
            ],
        )
        .properties(height=260)
    )


def build_scanner_upside_chart(scan_df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar chart comparing forecast upside % across scanned watchlist tickers."""
    df = scan_df[["Ticker", "Potensi (%)", "Keputusan"]].rename(
        columns={"Potensi (%)": "upside_pct"}
    ).copy()
    df["upside_pct"] = pd.to_numeric(df["upside_pct"], errors="coerce").fillna(0.0)
    df["Arah"] = np.where(df["upside_pct"] >= 0, "Positif", "Negatif")

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=4, size=22)
        .encode(
            x=alt.X("upside_pct:Q", title="Potensi Return Forecast (%)"),
            y=alt.Y("Ticker:N", title=None, sort="-x"),
            color=alt.Color(
                "Arah:N",
                scale=alt.Scale(domain=["Positif", "Negatif"], range=[UP_COLOR, DOWN_COLOR]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Ticker:N", title="Ticker"),
                alt.Tooltip("upside_pct:Q", title="Potensi (%)", format="+.2f"),
                alt.Tooltip("Keputusan:N", title="Keputusan"),
            ],
        )
    )
    zero_rule = (
        alt.Chart(pd.DataFrame({"x": [0.0]}))
        .mark_rule(color="#64748B", strokeDash=[4, 3], strokeWidth=1.5)
        .encode(x="x:Q")
    )
    return (zero_rule + bars).properties(height=max(220, min(380, len(df) * 34)))


def build_ownership_donut_option(ownership: dict[str, Any]) -> dict[str, Any]:
    """ECharts donut chart for shareholder ownership split."""
    data = [
        {"name": "Pengendali / Insider", "value": float(ownership.get("controller_insider_pct", 0.0))},
        {"name": "Institusi / Fund", "value": float(ownership.get("institutional_pct", 0.0))},
        {"name": "Publik / Free Float", "value": float(ownership.get("public_float_pct", 0.0))},
    ]
    data = [d for d in data if d["value"] > 0]
    if not data:
        data = [{"name": "Publik / Free Float", "value": 100.0}]

    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "item", "formatter": "{b}: {c}%", **_DARK_TOOLTIP_STYLE},
        "legend": {"bottom": 2, "textStyle": {"color": "#CBD5E1", "fontSize": 11}},
        "series": [
            {
                "name": "Kepemilikan",
                "type": "pie",
                "radius": ["44%", "70%"],
                "center": ["50%", "42%"],
                "itemStyle": {"borderRadius": 6, "borderColor": "#0B1120", "borderWidth": 2},
                "label": {"show": True, "formatter": "{d}%", "color": "#F1F5F9", "fontSize": 12},
                "data": data,
            }
        ],
    }
