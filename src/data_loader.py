"""Market data fetching, ticker normalization, fundamentals merging, and formatting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from src.constants import IDX_COMPANY_KB, TICKER_ALIASES, US_COMPANY_KB

_KNOWN_IDX_BARE = {
    k.replace(".JK", "") for k in IDX_COMPANY_KB if k.endswith(".JK")
}


def normalize_ticker(raw_ticker: str, market_mode: str = "Auto") -> str:
    """Normalize user input ticker for IDX, US, and major market index symbols."""
    cleaned = (raw_ticker or "").strip().upper()
    if not cleaned:
        return "BBCA.JK"

    if cleaned in TICKER_ALIASES:
        return TICKER_ALIASES[cleaned]

    if cleaned.startswith("^") or "." in cleaned or "=" in cleaned or "-" in cleaned:
        return cleaned

    if market_mode in ("IDX (Indonesia)", "IDX"):
        if len(cleaned) == 4 and cleaned.isalpha():
            return f"{cleaned}.JK"
        return cleaned

    if market_mode == "Auto" and cleaned in _KNOWN_IDX_BARE:
        return f"{cleaned}.JK"

    return cleaned


def is_idx_ticker(ticker: str) -> bool:
    """Return True if ticker belongs to the Indonesia Stock Exchange."""
    t = ticker.upper()
    return t.endswith(".JK") or t == "^JKSE"


def get_currency_for_ticker(ticker: str, info_currency: str | None = None) -> str:
    """Determine display currency code."""
    if is_idx_ticker(ticker):
        return "IDR"
    if info_currency:
        return str(info_currency).upper()
    return "USD"


def format_currency(
    value: float | int | None,
    currency: str = "IDR",
    compact: bool = False,
    signed: bool = False,
) -> str:
    """Format currency cleanly in Indonesian (Rp / T / M) or US ($ / B / M) style."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "-"

    val = float(value)
    sign_prefix = ""
    if val < 0:
        sign_prefix = "-"
    elif signed and val > 0:
        sign_prefix = "+"
    abs_val = abs(val)

    curr = (currency or "USD").upper()
    if curr == "IDR":
        if compact:
            if abs_val >= 1e12:
                return f"{sign_prefix}Rp {abs_val / 1e12:,.2f} T"
            if abs_val >= 1e9:
                return f"{sign_prefix}Rp {abs_val / 1e9:,.1f} M"
            if abs_val >= 1e6:
                return f"{sign_prefix}Rp {abs_val / 1e6:,.1f} jt"
        if abs_val >= 100:
            formatted = f"{abs_val:,.0f}".replace(",", ".")
            return f"{sign_prefix}Rp {formatted}"
        return f"{sign_prefix}Rp {abs_val:,.1f}"

    if compact:
        if abs_val >= 1e12:
            return f"{sign_prefix}${abs_val / 1e12:,.2f}T"
        if abs_val >= 1e9:
            return f"{sign_prefix}${abs_val / 1e9:,.2f}B"
        if abs_val >= 1e6:
            return f"{sign_prefix}${abs_val / 1e6:,.1f}M"
    return f"{sign_prefix}${abs_val:,.2f}"


def _clean_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize yfinance OHLCV output into clean timezone-naive daily dataframe."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            if col == "Volume":
                df[col] = 0.0
            else:
                return pd.DataFrame()

    df = df[required].copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"

    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]
    df["Open"] = df["Open"].fillna(df["Close"])
    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
    return df


@st.cache_data(ttl="15m", max_entries=64, show_spinner=False)
def fetch_price_history(ticker: str, period: str = "2y") -> tuple[str, pd.DataFrame]:
    """Fetch OHLCV history from Yahoo Finance with automatic .JK fallback for IDX tickers."""
    resolved = ticker.strip().upper()
    candidates = [resolved]
    if (
        len(resolved) == 4
        and resolved.isalpha()
        and "." not in resolved
        and not resolved.startswith("^")
    ):
        candidates.append(f"{resolved}.JK")

    last_error: str | None = None
    for cand in candidates:
        try:
            t_obj = yf.Ticker(cand)
            hist = t_obj.history(period=period, auto_adjust=True)
            df = _clean_ohlcv_df(hist)
            if not df.empty:
                if len(df) < 60:
                    last_error = (
                        f"Data historis {cand} terlalu singkat ({len(df)} hari bursa). "
                        "Minimal 60 hari bursa diperlukan untuk forecasting."
                    )
                    continue
                return cand, df
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = str(exc)

    msg = last_error or (
        f"Data harga untuk kode saham '{resolved}' tidak ditemukan di Yahoo Finance. "
        "Pastikan kode benar (misal BBCA.JK untuk IDX atau AAPL untuk US)."
    )
    raise ValueError(msg)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _df_to_clean_records(df: pd.DataFrame | None, max_rows: int = 12) -> list[dict[str, Any]]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    out = df.head(max_rows).copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    out = out.replace({np.nan: None})
    return out.to_dict(orient="records")


def _statement_to_dict(df: pd.DataFrame | None) -> dict[str, dict[str, float]]:
    """Serialize yfinance financial statement DataFrame (rows=line items, cols=dates)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {}
    result: dict[str, dict[str, float]] = {}
    for col in df.columns:
        year_key = str(col)[:4] if col is not None else "N/A"
        col_dict: dict[str, float] = {}
        for row_name, val in df[col].items():
            fval = _safe_float(val)
            if fval is not None:
                col_dict[str(row_name)] = fval
        if col_dict:
            result[year_key] = col_dict
    return result


def _compute_ownership_breakdown(
    ticker: str,
    info: dict[str, Any],
    kb_entry: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build sanitized Controller/Insider, Institutional, and Public Free Float percentages."""
    insider_raw = _safe_float(info.get("heldPercentInsiders"))
    inst_raw = _safe_float(info.get("heldPercentInstitutions"))

    insider = insider_raw if insider_raw is not None and 0.0 <= insider_raw <= 1.0 else None
    inst = inst_raw if inst_raw is not None and 0.0 <= inst_raw <= 1.0 else None

    source_note = "Yahoo Finance"
    if kb_entry and kb_entry.get("controller_pct", 0) > 0:
        kb_ctrl = float(kb_entry["controller_pct"])
        if insider is None or insider < 0.05:
            insider = kb_ctrl
            source_note = "Referensi Kepemilikan IDX + Yahoo Finance"
        else:
            insider = max(insider, kb_ctrl * 0.95)
            source_note = "Yahoo Finance + Referensi IDX"

    if insider is None:
        insider = 0.0
    if inst is None:
        inst = 0.0

    # Handle overlapping reporting where insider + inst > 1.0
    if insider + inst > 0.98:
        total = insider + inst
        if insider >= 0.35:
            inst = max(0.0, 0.90 - insider)
        else:
            insider = insider / total * 0.92
            inst = inst / total * 0.92

    public_float = max(0.0, 1.0 - insider - inst)

    return {
        "controller_insider_pct": round(insider * 100.0, 2),
        "institutional_pct": round(inst * 100.0, 2),
        "public_float_pct": round(public_float * 100.0, 2),
        "source_note": source_note,
    }


@st.cache_data(ttl="1h", max_entries=64, show_spinner=False)
def fetch_company_fundamentals(ticker: str) -> dict[str, Any]:
    """Fetch company profile, ownership, institutional holders, and financial statements."""
    resolved = ticker.strip().upper()
    kb_entry = IDX_COMPANY_KB.get(resolved) or US_COMPANY_KB.get(resolved)

    info: dict[str, Any] = {}
    inst_holders: list[dict[str, Any]] = []
    major_holders: list[dict[str, Any]] = []
    income_stmt: dict[str, dict[str, float]] = {}
    balance_sheet: dict[str, dict[str, float]] = {}
    cashflow: dict[str, dict[str, float]] = {}

    try:
        t_obj = yf.Ticker(resolved)
        raw_info = t_obj.info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception:  # pragma: no cover - network dependent
        info = {}

    try:
        t_obj = yf.Ticker(resolved)
        if not resolved.startswith("^"):
            inst_df = t_obj.institutional_holders
            inst_holders = _df_to_clean_records(inst_df, max_rows=10)
            maj_df = t_obj.major_holders
            if maj_df is not None and isinstance(maj_df, pd.DataFrame) and not maj_df.empty:
                maj_reset = maj_df.reset_index()
                major_holders = _df_to_clean_records(maj_reset, max_rows=10)
            income_stmt = _statement_to_dict(t_obj.financials)
            balance_sheet = _statement_to_dict(t_obj.balance_sheet)
            cashflow = _statement_to_dict(t_obj.cashflow)
    except Exception:  # pragma: no cover - network dependent
        pass

    currency = get_currency_for_ticker(resolved, info.get("currency"))
    financial_currency = str(info.get("financialCurrency") or currency).upper()
    company_name = (
        info.get("longName")
        or info.get("shortName")
        or (kb_entry["name"] if kb_entry else resolved)
    )
    sector = info.get("sector") or (kb_entry["sector_id"] if kb_entry else "Umum")
    industry = info.get("industry") or (kb_entry["sector_id"] if kb_entry else "-")

    ownership = _compute_ownership_breakdown(resolved, info, kb_entry)

    # Dividend yield handling: yfinance can return decimal (0.03) or pct depending on ticker version
    div_yield_raw = _safe_float(info.get("dividendYield"))
    div_rate = _safe_float(info.get("dividendRate"))
    last_px = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    if div_rate is not None and last_px is not None and last_px > 0:
        div_yield_pct = round((div_rate / last_px) * 100.0, 2)
    elif div_yield_raw is not None:
        div_yield_pct = round(div_yield_raw if div_yield_raw > 0.35 else div_yield_raw * 100.0, 2)
    else:
        div_yield_pct = None

    roe_raw = _safe_float(info.get("returnOnEquity"))
    roa_raw = _safe_float(info.get("returnOnAssets"))
    pm_raw = _safe_float(info.get("profitMargins"))
    om_raw = _safe_float(info.get("operatingMargins"))
    gm_raw = _safe_float(info.get("grossMargins"))
    rg_raw = _safe_float(info.get("revenueGrowth"))
    eg_raw = _safe_float(info.get("earningsGrowth"))

    # debtToEquity from yfinance is typically percentage (e.g. 45.2 means 0.45x)
    dte_raw = _safe_float(info.get("debtToEquity"))
    der_ratio = round(dte_raw / 100.0, 2) if dte_raw is not None else None

    insights: list[str] = []
    if kb_entry and kb_entry.get("highlights"):
        insights.extend(kb_entry["highlights"])
    if roe_raw is not None and roe_raw >= 0.15:
        insights.append(f"Profitabilitas modal tinggi (ROE {roe_raw * 100:.1f}%).")
    if div_yield_pct is not None and div_yield_pct >= 4.0:
        insights.append(f"Termasuk profil dividen menarik (Yield ~{div_yield_pct:.2f}%).")
    if der_ratio is not None and der_ratio <= 0.6 and "Bank" not in industry and "Financial" not in sector:
        insights.append(f"Struktur utang konservatif (DER {der_ratio:.2f}x).")
    if not insights:
        insights.append("Gunakan tab Equity Research Lab untuk membandingkan rasio dengan kompetitor sektor.")

    return {
        "ticker": resolved,
        "company_name": str(company_name),
        "currency": currency,
        "financial_currency": financial_currency,
        "is_idx": is_idx_ticker(resolved),
        "is_index": resolved.startswith("^"),
        "sector": str(sector),
        "industry": str(industry),
        "country": str(info.get("country") or ("Indonesia" if is_idx_ticker(resolved) else "United States")),
        "website": str(info.get("website") or ""),
        "summary": str(info.get("longBusinessSummary") or ""),
        "owner_group": kb_entry["group"] if kb_entry else "Perusahaan Publik & Institusi",
        "controller": kb_entry["controller"] if kb_entry else "Kepemilikan tersebar (Institusi & Publik)",
        "ownership": ownership,
        "institutional_holders": inst_holders,
        "major_holders": major_holders,
        "insights": insights,
        "metrics": {
            "current_price": _safe_float(info.get("currentPrice") or info.get("regularMarketPrice")),
            "market_cap": _safe_float(info.get("marketCap")),
            "shares_outstanding": _safe_float(info.get("sharesOutstanding")),
            "trailing_pe": _safe_float(info.get("trailingPE")),
            "forward_pe": _safe_float(info.get("forwardPE")),
            "pbv": _safe_float(info.get("priceToBook")),
            "ev_ebitda": _safe_float(info.get("enterpriseToEbitda")),
            "eps": _safe_float(info.get("trailingEps")),
            "book_value": _safe_float(info.get("bookValue")),
            "roe_pct": round(roe_raw * 100.0, 2) if roe_raw is not None else None,
            "roa_pct": round(roa_raw * 100.0, 2) if roa_raw is not None else None,
            "net_margin_pct": round(pm_raw * 100.0, 2) if pm_raw is not None else None,
            "op_margin_pct": round(om_raw * 100.0, 2) if om_raw is not None else None,
            "gross_margin_pct": round(gm_raw * 100.0, 2) if gm_raw is not None else None,
            "revenue_growth_pct": round(rg_raw * 100.0, 2) if rg_raw is not None else None,
            "earnings_growth_pct": round(eg_raw * 100.0, 2) if eg_raw is not None else None,
            "der": der_ratio,
            "current_ratio": _safe_float(info.get("currentRatio")),
            "dividend_yield_pct": div_yield_pct,
            "dividend_rate": div_rate,
            "beta": _safe_float(info.get("beta")),
            "high_52w": _safe_float(info.get("fiftyTwoWeekHigh")),
            "low_52w": _safe_float(info.get("fiftyTwoWeekLow")),
            "free_cashflow": _safe_float(info.get("freeCashflow")),
            "total_cash": _safe_float(info.get("totalCash")),
            "total_debt": _safe_float(info.get("totalDebt")),
            "target_mean_price": _safe_float(info.get("targetMeanPrice")),
        },
        "income_stmt": income_stmt,
        "balance_sheet": balance_sheet,
        "cashflow": cashflow,
    }
