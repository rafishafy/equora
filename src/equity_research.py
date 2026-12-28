"""CFA-style Equity Research engine: Dual-FX Financials, CAPM/WACC, Residual Income/DCF, Blended TP & Report Exports."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from src.constants import IDX_COMPANY_KB, SECTOR_FALLBACK_PEERS, US_SECTOR_PEERS
from src.data_loader import format_currency, is_idx_ticker


def _lookup_line_item(stmt_col: dict[str, float], candidates: list[str]) -> float | None:
    for key in candidates:
        if key in stmt_col:
            return float(stmt_col[key])
    lower_map = {k.lower(): float(v) for k, v in stmt_col.items()}
    for key in candidates:
        lk = key.lower()
        for existing_k, val in lower_map.items():
            if lk == existing_k or lk in existing_k:
                return val
    return None


def _is_financial_company(fundamentals: dict[str, Any]) -> bool:
    sector = str(fundamentals.get("sector", "")).lower()
    industry = str(fundamentals.get("industry", "")).lower()
    return any(w in sector or w in industry for w in ("financial", "bank", "perbankan", "insurance", "asuransi"))


def resolve_reporting_fx_multiplier(
    fundamentals: dict[str, Any],
    usdidr_rate: float = 16200.0,
) -> tuple[float, str]:
    """Return FX multiplier converting reporting currency (financialCurrency) to trading currency."""
    trade_curr = str(fundamentals.get("currency") or "USD").upper()
    fin_curr = str(fundamentals.get("financial_currency") or trade_curr).upper()
    rate = float(usdidr_rate) if 10000.0 <= float(usdidr_rate) <= 25000.0 else 16200.0

    if fin_curr == "USD" and trade_curr == "IDR":
        return rate, f"Laporan keuangan USD dikonversi otomatis ke IDR (kurs Rp {rate:,.0f}/USD)."
    if fin_curr == "IDR" and trade_curr == "USD":
        return 1.0 / rate, f"Laporan keuangan IDR dikonversi otomatis ke USD (kurs Rp {rate:,.0f}/USD)."
    return 1.0, ""


def _compute_cagr_pct(series: pd.Series) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 2:
        return None
    start = float(clean.iloc[0])
    end = float(clean.iloc[-1])
    years = len(clean) - 1
    if start <= 0 or end <= 0 or years <= 0:
        return None
    return round(float(((end / start) ** (1.0 / years) - 1.0) * 100.0), 2)


def extract_financial_trends(
    fundamentals: dict[str, Any],
    usdidr_rate: float = 16200.0,
) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    """Extract multi-year financials scaled cleanly to Triliun/Miliar/$B/$M plus CAGR metrics."""
    inc = fundamentals.get("income_stmt", {}) or {}
    cf = fundamentals.get("cashflow", {}) or {}
    years = sorted(set(inc.keys()) | set(cf.keys()))
    fx_mult, fx_note = resolve_reporting_fx_multiplier(fundamentals, usdidr_rate=usdidr_rate)
    trade_curr = str(fundamentals.get("currency") or "USD").upper()

    rows: list[dict[str, Any]] = []
    for y in years:
        inc_y = inc.get(y, {})
        cf_y = cf.get(y, {})
        rev = _lookup_line_item(inc_y, ["Total Revenue", "Operating Revenue"])
        op_inc = _lookup_line_item(inc_y, ["Operating Income", "Pretax Income", "EBIT"])
        net_inc = _lookup_line_item(
            inc_y, ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operations"]
        )
        fcf = _lookup_line_item(cf_y, ["Free Cash Flow"])
        if fcf is None:
            ocf = _lookup_line_item(cf_y, ["Operating Cash Flow", "Total Cash From Operating Activities"])
            capex = _lookup_line_item(cf_y, ["Capital Expenditure", "Capital Expenditures"])
            if ocf is not None and capex is not None:
                fcf = ocf + capex if capex < 0 else ocf - capex
            elif ocf is not None:
                fcf = ocf

        if any(v is not None for v in (rev, op_inc, net_inc, fcf)):
            rows.append(
                {
                    "Tahun": str(y),
                    "Pendapatan": rev * fx_mult if rev is not None else None,
                    "Laba Usaha": op_inc * fx_mult if op_inc is not None else None,
                    "Laba Bersih": net_inc * fx_mult if net_inc is not None else None,
                    "Free Cash Flow": fcf * fx_mult if fcf is not None else None,
                }
            )

    raw_df = pd.DataFrame(rows)
    if raw_df.empty:
        return raw_df, f"Nilai ({trade_curr})", {"rev_cagr_pct": None, "ni_cagr_pct": None, "fx_note": fx_note}

    rev_cagr = _compute_cagr_pct(raw_df["Pendapatan"])
    ni_cagr = _compute_cagr_pct(raw_df["Laba Bersih"])

    num_cols = ["Pendapatan", "Laba Usaha", "Laba Bersih", "Free Cash Flow"]
    max_abs = float(np.nanmax(np.abs(raw_df[num_cols].to_numpy(dtype=float)))) if not raw_df.empty else 0.0

    if trade_curr == "IDR":
        if max_abs >= 1e12:
            divisor, unit_label = 1e12, "Nilai (Rp Triliun)"
        elif max_abs >= 1e9:
            divisor, unit_label = 1e9, "Nilai (Rp Miliar)"
        else:
            divisor, unit_label = 1e6, "Nilai (Rp Juta)"
    else:
        if max_abs >= 1e9:
            divisor, unit_label = 1e9, f"Nilai ({trade_curr} Miliar / B)"
        elif max_abs >= 1e6:
            divisor, unit_label = 1e6, f"Nilai ({trade_curr} Juta / M)"
        else:
            divisor, unit_label = 1.0, f"Nilai ({trade_curr})"

    scaled_df = raw_df.copy()
    for c in num_cols:
        scaled_df[c] = pd.to_numeric(scaled_df[c], errors="coerce") / divisor
        scaled_df[c] = scaled_df[c].round(2)

    growth_summary = {
        "rev_cagr_pct": rev_cagr,
        "ni_cagr_pct": ni_cagr,
        "years_span": len(raw_df),
        "fx_note": fx_note,
    }
    return scaled_df, unit_label, growth_summary


def compute_dupont_analysis(fundamentals: dict[str, Any]) -> dict[str, Any]:
    """Compute 3-Step DuPont ROE breakdown across available historical years."""
    inc = fundamentals.get("income_stmt", {}) or {}
    bs = fundamentals.get("balance_sheet", {}) or {}
    years = sorted(set(inc.keys()) & set(bs.keys()))

    rows: list[dict[str, Any]] = []
    for y in years:
        inc_y = inc.get(y, {})
        bs_y = bs.get(y, {})
        rev = _lookup_line_item(inc_y, ["Total Revenue", "Operating Revenue"])
        ni = _lookup_line_item(inc_y, ["Net Income", "Net Income Common Stockholders"])
        assets = _lookup_line_item(bs_y, ["Total Assets"])
        equity = _lookup_line_item(
            bs_y,
            ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"],
        )
        if not all(v is not None and abs(v) > 1e-6 for v in (rev, ni, assets, equity)):
            continue
        npm = (ni / rev) * 100.0
        ato = rev / assets
        em = assets / equity
        roe = (ni / equity) * 100.0
        rows.append(
            {
                "Tahun": str(y),
                "Net Margin (%)": round(npm, 2),
                "Asset Turnover (x)": round(ato, 2),
                "Equity Multiplier (x)": round(em, 2),
                "DuPont ROE (%)": round(roe, 2),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return {
            "available": False,
            "df": df,
            "diagnosis": "Data laporan laba rugi dan neraca tahunan belum cukup lengkap untuk dekomposisi DuPont 3-tahap.",
        }

    latest = df.iloc[-1]
    npm_v = float(latest["Net Margin (%)"])
    ato_v = float(latest["Asset Turnover (x)"])
    em_v = float(latest["Equity Multiplier (x)"])
    roe_v = float(latest["DuPont ROE (%)"])

    if npm_v >= 18.0 and em_v <= 3.0:
        diag = (
            f"ROE tahun {latest['Tahun']} ({roe_v:.1f}%) terutama ditopang **margin laba bersih tebal ({npm_v:.1f}%)** "
            f"dengan leverage terkendali ({em_v:.2f}x), mencerminkan kualitas bisnis yang kuat."
        )
    elif em_v >= 5.0:
        diag = (
            f"ROE tahun {latest['Tahun']} ({roe_v:.1f}%) memiliki **Equity Multiplier tinggi ({em_v:.2f}x)**. "
            "Wajar untuk perbankan (dana pihak ketiga), namun pada sektor non-bank perlu dicermati risiko utang."
        )
    elif ato_v >= 1.2:
        diag = (
            f"ROE tahun {latest['Tahun']} ({roe_v:.1f}%) didorong oleh **efisiensi perputaran aset tinggi ({ato_v:.2f}x)** "
            f"dengan Net Margin {npm_v:.1f}%."
        )
    else:
        diag = (
            f"Dekomposisi ROE {latest['Tahun']} ({roe_v:.1f}%): Net Margin {npm_v:.1f}% × "
            f"Asset Turnover {ato_v:.2f}x × Equity Multiplier {em_v:.2f}x."
        )

    return {"available": True, "df": df, "diagnosis": diag}


def compute_capm_wacc(
    fundamentals: dict[str, Any],
    empirical_beta: float | None = None,
    usdidr_rate: float = 16200.0,
) -> dict[str, Any]:
    """Bottom-up CAPM Cost of Equity (Ke) and WACC breakdown for Equity Research competitions."""
    is_idx = bool(fundamentals.get("is_idx", True))
    is_fin = _is_financial_company(fundamentals)
    m = fundamentals.get("metrics", {})
    fx_mult, _ = resolve_reporting_fx_multiplier(fundamentals, usdidr_rate=usdidr_rate)

    rf = 6.75 if is_idx else 4.30
    erp = 5.50 if is_idx else 4.75
    tax_rate = 0.22 if is_idx else 0.21

    raw_beta = empirical_beta if empirical_beta is not None else m.get("beta")
    beta = float(np.clip(float(raw_beta) if raw_beta is not None else 1.0, 0.50, 2.00))
    ke = rf + beta * erp

    if is_fin:
        disc = float(np.clip(ke, 7.0, 17.5))
        return {
            "mode": "CAPM Cost of Equity (Ke Perbankan/Keuangan)",
            "rf_pct": rf,
            "erp_pct": erp,
            "beta": round(beta, 2),
            "ke_pct": round(ke, 2),
            "kd_after_tax_pct": None,
            "equity_weight_pct": 100.0,
            "debt_weight_pct": 0.0,
            "discount_rate_pct": round(disc * 2.0) / 2.0,  # snap to 0.5% slider step
            "raw_discount_rate_pct": round(disc, 2),
        }

    mcap = float(m.get("market_cap") or 0.0)
    debt = float(m.get("total_debt") or 0.0) * fx_mult
    total_v = mcap + debt
    if total_v > 0 and mcap > 0:
        w_e = float(np.clip(mcap / total_v, 0.25, 1.0))
        w_d = 1.0 - w_e
    else:
        w_e, w_d = 0.85, 0.15

    kd_pre = rf + 1.75
    kd_after = kd_pre * (1.0 - tax_rate)
    wacc = w_e * ke + w_d * kd_after
    wacc_clipped = float(np.clip(wacc, 6.5, 17.5))

    return {
        "mode": "WACC (CAPM + Struktur Modal)",
        "rf_pct": rf,
        "erp_pct": erp,
        "beta": round(beta, 2),
        "ke_pct": round(ke, 2),
        "kd_after_tax_pct": round(kd_after, 2),
        "equity_weight_pct": round(w_e * 100.0, 1),
        "debt_weight_pct": round(w_d * 100.0, 1),
        "discount_rate_pct": round(wacc_clipped * 2.0) / 2.0,
        "raw_discount_rate_pct": round(wacc_clipped, 2),
    }


def resolve_peer_tickers(ticker: str, fundamentals: dict[str, Any]) -> list[str]:
    """Select 3-4 direct sector peers for comparison."""
    t = ticker.upper()
    peers: list[str] = []
    if t in IDX_COMPANY_KB and IDX_COMPANY_KB[t].get("peers"):
        peers = list(IDX_COMPANY_KB[t]["peers"])
    elif t in US_SECTOR_PEERS:
        peers = list(US_SECTOR_PEERS[t])
    else:
        market_key = "IDX" if is_idx_ticker(t) else "US"
        sector = str(fundamentals.get("sector", ""))
        sector_map = SECTOR_FALLBACK_PEERS[market_key]
        peers = list(sector_map.get(sector, sector_map["Default"]))

    cleaned = [p for p in peers if p.upper() != t]
    return cleaned[:4]


@st.cache_data(ttl="1h", max_entries=32, show_spinner=False)
def fetch_peer_comparison(
    ticker: str,
    peer_tickers: tuple[str, ...],
    usdidr_rate: float = 16200.0,
) -> pd.DataFrame:
    """Fetch comparative fundamental metrics across the target stock and sector peers (dual-FX sanitized)."""
    all_tickers = [ticker.upper()] + [p.upper() for p in peer_tickers if p.upper() != ticker.upper()]
    rows: list[dict[str, Any]] = []

    for sym in all_tickers:
        try:
            t_obj = yf.Ticker(sym)
            info = t_obj.info or {}
            px = info.get("currentPrice") or info.get("regularMarketPrice")
            mcap = info.get("marketCap")
            pe = info.get("trailingPE")
            pbv = info.get("priceToBook")
            fin_curr = str(info.get("financialCurrency") or "").upper()
            trade_curr = "IDR" if is_idx_ticker(sym) else str(info.get("currency") or "USD").upper()

            # Sanitize yfinance dual-currency bug (e.g., ADRO.JK IDR price / USD bookValue -> PBV > 500x)
            if fin_curr == "USD" and trade_curr == "IDR" and usdidr_rate > 1000:
                if pbv is not None and float(pbv) > 250.0:
                    pbv = float(pbv) / usdidr_rate
                if pe is not None and float(pe) > 500.0:
                    pe = float(pe) / usdidr_rate

            roe = info.get("returnOnEquity")
            pm = info.get("profitMargins")
            dte = info.get("debtToEquity")
            dy = info.get("dividendYield")
            div_rate = info.get("dividendRate")
            if div_rate and px and px > 0:
                dy_pct = round(float(div_rate) / float(px) * 100.0, 2)
            elif dy is not None:
                dy_val = float(dy)
                dy_pct = round(dy_val if dy_val > 0.35 else dy_val * 100.0, 2)
            else:
                dy_pct = None

            ret_1y = None
            try:
                hist = t_obj.history(period="1y", auto_adjust=True)
                if hist is not None and len(hist) >= 20:
                    ret_1y = round(float((hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1.0) * 100.0), 1)
            except Exception:
                pass

            rows.append(
                {
                    "Ticker": sym,
                    "Nama": (info.get("shortName") or sym)[:22],
                    "Harga": round(float(px), 2) if px else np.nan,
                    "Market Cap": format_currency(mcap, "IDR" if is_idx_ticker(sym) else "USD", compact=True),
                    "P/E (x)": round(float(pe), 2) if pe else np.nan,
                    "PBV (x)": round(float(pbv), 2) if pbv else np.nan,
                    "ROE (%)": round(float(roe) * 100.0, 1) if roe is not None else np.nan,
                    "Net Margin (%)": round(float(pm) * 100.0, 1) if pm is not None else np.nan,
                    "DER (x)": round(float(dte) / 100.0, 2) if dte is not None else np.nan,
                    "Div Yield (%)": dy_pct if dy_pct is not None else np.nan,
                    "Return 1T (%)": ret_1y if ret_1y is not None else np.nan,
                }
            )
        except Exception:  # pragma: no cover - network dependent
            continue

    if len(rows) >= 2:
        peers_df_tmp = pd.DataFrame([r for r in rows if r["Ticker"] != ticker.upper()])
        median_row: dict[str, Any] = {
            "Ticker": "MEDIAN PEERS",
            "Nama": "Benchmark Sektor",
            "Harga": np.nan,
            "Market Cap": "-",
        }
        for col in ["P/E (x)", "PBV (x)", "ROE (%)", "Net Margin (%)", "DER (x)", "Div Yield (%)", "Return 1T (%)"]:
            vals = pd.to_numeric(peers_df_tmp[col], errors="coerce").dropna()
            median_row[col] = round(float(vals.median()), 2) if not vals.empty else np.nan
        rows.append(median_row)

    return pd.DataFrame(rows)


def derive_peer_benchmark_multiples(
    fundamentals: dict[str, Any],
    peers_df: pd.DataFrame,
) -> dict[str, Any]:
    """Derive peer-anchored Target P/E & Target PBV with modest ROE quality adjustment."""
    fm = fundamentals.get("metrics", {})
    own_pe = fm.get("trailing_pe")
    own_pbv = fm.get("pbv")
    own_roe = fm.get("roe_pct")

    peer_pe: float | None = None
    peer_pbv: float | None = None
    peer_roe: float | None = None

    if peers_df is not None and not peers_df.empty and "MEDIAN PEERS" in peers_df["Ticker"].values:
        med = peers_df[peers_df["Ticker"] == "MEDIAN PEERS"].iloc[0]
        if pd.notna(med.get("P/E (x)")) and float(med["P/E (x)"]) > 0:
            peer_pe = float(med["P/E (x)"])
        if pd.notna(med.get("PBV (x)")) and float(med["PBV (x)"]) > 0:
            peer_pbv = float(med["PBV (x)"])
        if pd.notna(med.get("ROE (%)")):
            peer_roe = float(med["ROE (%)"])

    # Quality adjustment if ROE meaningfully exceeds peer median (e.g., BBCA justified premium)
    roe_mult = 1.0
    if own_roe is not None and peer_roe is not None and peer_roe > 2.0:
        ratio = own_roe / peer_roe
        roe_mult = float(np.clip(1.0 + (ratio - 1.0) * 0.35, 0.85, 1.30))

    raw_target_pe = (peer_pe * roe_mult) if peer_pe is not None else (own_pe if own_pe and own_pe > 0 else 16.0)
    raw_target_pbv = (peer_pbv * roe_mult) if peer_pbv is not None else (own_pbv if own_pbv and own_pbv > 0 else 2.2)

    target_pe = round(float(np.clip(raw_target_pe, 5.0, 50.0)) * 2.0) / 2.0
    target_pbv = round(float(np.clip(raw_target_pbv, 0.5, 15.0)), 1)

    # Comparative diagnosis string
    diag_parts: list[str] = []
    if own_pe and peer_pe:
        diff_pe = (own_pe / peer_pe - 1.0) * 100.0
        tag = "diskon" if diff_pe < -5 else ("premium" if diff_pe > 5 else "sejajar")
        diag_parts.append(f"P/E {own_pe:.1f}x ({tag} {diff_pe:+.1f}% vs median sektor {peer_pe:.1f}x)")
    if own_pbv and peer_pbv:
        diff_pbv = (own_pbv / peer_pbv - 1.0) * 100.0
        tag = "diskon" if diff_pbv < -5 else ("premium" if diff_pbv > 5 else "sejajar")
        diag_parts.append(f"PBV {own_pbv:.2f}x ({tag} {diff_pbv:+.1f}% vs median {peer_pbv:.2f}x)")
    if own_roe is not None and peer_roe is not None:
        diag_parts.append(f"ROE {own_roe:.1f}% vs median {peer_roe:.1f}%")

    return {
        "target_pe": target_pe,
        "target_pbv": target_pbv,
        "peer_pe": peer_pe,
        "peer_pbv": peer_pbv,
        "peer_roe": peer_roe,
        "diagnosis": " • ".join(diag_parts) if diag_parts else "Target multiple diinisialisasi dari rasio historis emiten.",
    }


def _resolve_per_share_in_trade_currency(
    raw_val: float | None,
    implied_val: float | None,
    fx_mult: float,
    current_price: float = 0.0,
) -> float | None:
    """Resolve EPS or BVPS in trading currency, auto-correcting dual-currency yfinance bugs."""
    if raw_val is None or raw_val <= 0:
        return implied_val if implied_val and implied_val > 0 else None
    val = float(raw_val)
    # Direct dual-FX check: if USD reporting on IDR stock (fx_mult > 1000) and raw_val is tiny (< price / 250),
    # yfinance reported USD per-share directly without multiplying by USD/IDR!
    if fx_mult > 1000.0 and current_price > 0 and val < (current_price / 250.0):
        return val * fx_mult
    if implied_val is not None and implied_val > 0 and fx_mult != 1.0:
        err_raw = abs(np.log(val / implied_val))
        err_fx = abs(np.log((val * fx_mult) / implied_val))
        if err_fx < err_raw * 0.5:
            return val * fx_mult
    return val


def run_intrinsic_valuation(
    fundamentals: dict[str, Any],
    current_price: float,
    quant_lo: float,
    quant_hi: float,
    discount_rate_pct: float,
    growth_stage1_pct: float,
    terminal_growth_pct: float,
    target_pe: float,
    target_pbv: float,
    usdidr_rate: float = 16200.0,
) -> dict[str, Any]:
    """Run CFA-grade DCF (non-fin) or Residual Income (banks), Blended 12M Target, Rating, & Football Field."""
    m = fundamentals.get("metrics", {})
    fx_mult, fx_note = resolve_reporting_fx_multiplier(fundamentals, usdidr_rate=usdidr_rate)

    raw_pe = float(m["trailing_pe"]) if m.get("trailing_pe") and float(m["trailing_pe"]) > 0 else None
    raw_pbv = float(m["pbv"]) if m.get("pbv") and float(m["pbv"]) > 0 else None
    if fx_mult > 1000.0:
        if raw_pbv is not None and raw_pbv > 250.0:
            raw_pbv = raw_pbv / fx_mult
        if raw_pe is not None and raw_pe > 500.0:
            raw_pe = raw_pe / fx_mult

    implied_eps = (current_price / raw_pe) if raw_pe and raw_pe > 0 else None
    implied_bvps = (current_price / raw_pbv) if raw_pbv and raw_pbv > 0 else None
    eps = _resolve_per_share_in_trade_currency(m.get("eps"), implied_eps, fx_mult, current_price=current_price)
    bvps = _resolve_per_share_in_trade_currency(m.get("book_value"), implied_bvps, fx_mult, current_price=current_price)

    fcf_raw = m.get("free_cashflow")
    fcf = float(fcf_raw) * fx_mult if fcf_raw is not None else None
    shares = m.get("shares_outstanding")
    total_cash = float(m.get("total_cash") or 0.0) * fx_mult
    total_debt = float(m.get("total_debt") or 0.0) * fx_mult
    high_52w = m.get("high_52w") or current_price * 1.15
    low_52w = m.get("low_52w") or current_price * 0.85

    r = max(0.055, float(discount_rate_pct) / 100.0)
    g1 = float(growth_stage1_pct) / 100.0
    gt = min(r - 0.015, float(terminal_growth_pct) / 100.0)

    is_fin = _is_financial_company(fundamentals)
    can_dcf = (not is_fin) and fcf is not None and fcf > 0 and shares is not None and shares > 0

    if can_dcf:
        method_used = "Two-Stage FCF DCF Model"
        base_fcf = float(fcf)
        net_cash = total_cash - total_debt
        n_shares = float(shares)

        def _calc_val(rate: float, g_term: float) -> float:
            eff_gt = min(rate - 0.015, g_term)
            pv_sum = 0.0
            cf_t = base_fcf
            for t in range(1, 6):
                cf_t *= 1.0 + g1
                pv_sum += cf_t / ((1.0 + rate) ** t)
            tv = cf_t * (1.0 + eff_gt) / max(rate - eff_gt, 0.015)
            pv_tv = tv / ((1.0 + rate) ** 5)
            equity_val = pv_sum + pv_tv + net_cash
            return max(1e-4, equity_val / n_shares)

    elif is_fin and bvps is not None and bvps > 0:
        # CFA gold standard for Banks/Financials: Two-Stage Residual Income (Excess Return) Model
        method_used = "Two-Stage Residual Income / Excess Return Model (Standar Perbankan)"
        b0 = float(bvps)
        roe_from_info = (float(m["roe_pct"]) / 100.0) if m.get("roe_pct") is not None else None
        roe_from_eps = (float(eps) / b0) if eps and eps > 0 else None
        roe_0 = float(np.clip(roe_from_info or roe_from_eps or 0.14, 0.06, 0.32))
        # Terminal sustainable ROE fades gently toward cost-of-equity + durable moat spread
        bv_growth = float(np.clip(g1, 0.02, 0.16))

        def _calc_val(rate: float, g_term: float) -> float:
            eff_gt = min(rate - 0.015, g_term)
            roe_term = max(rate + 0.01, 0.70 * roe_0 + 0.30 * (rate + 0.02))
            pv_ri = 0.0
            b_prev = b0
            for t in range(1, 6):
                roe_t = roe_0 + (roe_term - roe_0) * (t / 5.0)
                ri_t = (roe_t - rate) * b_prev
                pv_ri += ri_t / ((1.0 + rate) ** t)
                b_prev = b_prev * (1.0 + bv_growth)
            ri_term = (roe_term - rate) * b_prev
            tv_ri = ri_term / max(rate - eff_gt, 0.015)
            pv_tv = tv_ri / ((1.0 + rate) ** 5)
            return max(b0 * 0.4, b0 + pv_ri + pv_tv)

    else:
        method_used = "Two-Stage Earnings Discount Model"
        base_eps = float(eps) if eps is not None and eps > 0 else max(current_price / 15.0, 1.0)
        payout = 0.50

        def _calc_val(rate: float, g_term: float) -> float:
            eff_gt = min(rate - 0.015, g_term)
            pv_divs = 0.0
            e_t = base_eps
            for t in range(1, 6):
                e_t *= 1.0 + g1
                pv_divs += (e_t * payout) / ((1.0 + rate) ** t)
            tv = (e_t * (1.0 + eff_gt) * 0.65) / max(rate - eff_gt, 0.015)
            return max(1e-4, pv_divs + tv / ((1.0 + rate) ** 5))

    fair_value = _calc_val(r, gt)
    upside_pct = (fair_value / max(current_price, 1e-6) - 1.0) * 100.0

    # Relative valuation targets
    pe_val = float(eps) * float(target_pe) if eps is not None and eps > 0 else None
    pbv_val = float(bvps) * float(target_pbv) if bvps is not None and bvps > 0 else None

    # Blended 12M Target Price (50% Intrinsic + 25% Relative P/E + 25% Relative PBV, renormalized)
    blend_parts: list[tuple[float, float]] = [(0.50, fair_value)]
    if pe_val is not None and pe_val > 0:
        blend_parts.append((0.25, pe_val))
    if pbv_val is not None and pbv_val > 0:
        blend_parts.append((0.25, pbv_val))
    w_tot = sum(w for w, _ in blend_parts)
    blended_target = sum((w / w_tot) * v for w, v in blend_parts)
    blended_upside_pct = (blended_target / max(current_price, 1e-6) - 1.0) * 100.0

    if blended_upside_pct >= 15.0:
        rating, rating_color = "BUY", "green"
    elif blended_upside_pct <= -10.0:
        rating, rating_color = "SELL", "red"
    else:
        rating, rating_color = "HOLD", "orange"

    # 5x5 Sensitivity Matrix (strictly distinct ascending discount rates & terminal growth rates)
    r_start = max(0.055, round(r - 0.02, 4))
    r_grid = [round(r_start + 0.01 * i, 4) for i in range(5)]
    g_start = max(0.01, round(gt - 0.01, 4))
    g_grid = [round(g_start + 0.005 * i, 4) for i in range(5)]
    sens_rows: list[dict[str, Any]] = []
    for rv in r_grid:
        row: dict[str, Any] = {"Discount Rate \\ g_T": f"{rv * 100:.1f}%"}
        for gv in g_grid:
            row[f"g={gv * 100:.2f}%"] = round(_calc_val(rv, gv), 2)
        sens_rows.append(row)
    sensitivity_df = pd.DataFrame(sens_rows)

    # Football Field Chart Data (up to 5 methods)
    ff_rows: list[dict[str, Any]] = [
        {
            "Method": "Rentang 52 Minggu",
            "Low": round(float(low_52w), 2),
            "High": round(float(max(high_52w, low_52w * 1.01)), 2),
            "Mid": round((float(low_52w) + float(high_52w)) / 2.0, 2),
        },
        {
            "Method": "Forecast Kuantitatif (80% CI)",
            "Low": round(float(quant_lo), 2),
            "High": round(float(max(quant_hi, quant_lo * 1.01)), 2),
            "Mid": round((float(quant_lo) + float(quant_hi)) / 2.0, 2),
        },
        {
            "Method": "Valuasi Intrinsik (DCF / RI)",
            "Low": round(_calc_val(r + 0.01, max(0.01, gt - 0.005)), 2),
            "High": round(_calc_val(max(0.06, r - 0.01), gt + 0.005), 2),
            "Mid": round(fair_value, 2),
        },
    ]
    if pe_val is not None:
        ff_rows.append(
            {
                "Method": f"Target P/E ({target_pe:.1f}x)",
                "Low": round(pe_val * 0.88, 2),
                "High": round(pe_val * 1.12, 2),
                "Mid": round(pe_val, 2),
            }
        )
    if pbv_val is not None:
        ff_rows.append(
            {
                "Method": f"Target PBV ({target_pbv:.1f}x)",
                "Low": round(pbv_val * 0.88, 2),
                "High": round(pbv_val * 1.12, 2),
                "Mid": round(pbv_val, 2),
            }
        )

    football_df = pd.DataFrame(ff_rows)
    return {
        "method_used": method_used,
        "fx_note": fx_note,
        "fair_value": round(fair_value, 2),
        "upside_pct": round(upside_pct, 2),
        "blended_target": round(blended_target, 2),
        "blended_upside_pct": round(blended_upside_pct, 2),
        "rating": rating,
        "rating_color": rating_color,
        "pe_fair_value": round(pe_val, 2) if pe_val is not None else None,
        "pbv_fair_value": round(pbv_val, 2) if pbv_val is not None else None,
        "sensitivity_df": sensitivity_df,
        "football_df": football_df,
    }


def build_investment_thesis(
    fundamentals: dict[str, Any],
    valuation: dict[str, Any],
    peer_bench: dict[str, Any],
    dupont_info: dict[str, Any],
    decision: dict[str, Any],
    growth_summary: dict[str, Any],
    sentiment: dict[str, Any],
) -> dict[str, list[str]]:
    """Synthesize data-backed Bull Case (Catalysts) and Bear Case (Key Risks) for Equity Research."""
    fm = fundamentals.get("metrics", {})
    bulls: list[str] = []
    bears: list[str] = []

    if valuation["blended_upside_pct"] >= 10.0:
        bulls.append(
            f"Valuasi atraktif: Blended 12M Target menunjukkan potensi kenaikan {valuation['blended_upside_pct']:+.1f}% "
            f"(Rating {valuation['rating']})."
        )
    elif valuation["blended_upside_pct"] <= -8.0:
        bears.append(
            f"Valuasi relatif mahal: harga pasar saat ini berada di atas Blended 12M Target ({valuation['blended_upside_pct']:+.1f}%)."
        )

    roe = fm.get("roe_pct")
    if roe is not None and roe >= 15.0:
        bulls.append(f"Profitabilitas modal unggul (ROE {roe:.1f}%), mencerminkan keunggulan kompetitif (economic moat).")
    elif roe is not None and roe < 8.0:
        bears.append(f"Profitabilitas ekuitas relatif rendah (ROE {roe:.1f}%), membatasi ruang re-rating valuasi.")

    rev_cagr = growth_summary.get("rev_cagr_pct")
    ni_cagr = growth_summary.get("ni_cagr_pct")
    if rev_cagr is not None and rev_cagr >= 7.0:
        bulls.append(f"Pertumbuhan top-line konsisten dengan CAGR pendapatan {rev_cagr:+.1f}%.")
    elif rev_cagr is not None and rev_cagr < 0:
        bears.append(f"Kontraksi pendapatan historis (CAGR {rev_cagr:+.1f}%) menjadi risiko fundamental utama.")
    if ni_cagr is not None and ni_cagr >= 8.0:
        bulls.append(f"Pertumbuhan laba bersih solid (CAGR {ni_cagr:+.1f}%).")

    dy = fm.get("dividend_yield_pct")
    if dy is not None and dy >= 3.5:
        bulls.append(f"Memberikan bantalan imbal hasil tunai menarik (Dividend Yield ~{dy:.2f}%).")

    if sentiment.get("aggregate_score", 0.0) >= 0.14:
        bulls.append(f"Momentum katalis berita terkini positif (skor sentimen {sentiment['aggregate_score']:+.2f}).")
    elif sentiment.get("aggregate_score", 0.0) <= -0.14:
        bears.append(f"Sentimen berita jangka pendek negatif ({sentiment['aggregate_score']:+.2f}) berpotensi menekan harga.")

    if decision.get("risk_score", 50.0) >= 60.0:
        bears.append(
            f"Volatilitas tinggi ({decision['vol_ann_pct']:.1f}%/thn, Beta {decision['beta']:.2f}x) meningkatkan risiko drawdown."
        )
    if decision.get("prob_drawdown_5pct", 0.0) >= 35.0:
        bears.append(
            f"Simulasi Monte Carlo menunjukkan peluang koreksi ≥ 5% sebesar {decision['prob_drawdown_5pct']:.1f}% dalam horizon swing."
        )

    der = fm.get("der")
    if der is not None and der > 1.5 and not _is_financial_company(fundamentals):
        bears.append(f"Leverage relatif tinggi (DER {der:.2f}x) meningkatkan sensitivitas terhadap suku bunga.")

    if peer_bench.get("peer_pe") and fm.get("trailing_pe"):
        if fm["trailing_pe"] > peer_bench["peer_pe"] * 1.25:
            bears.append(
                f"Diperdagangkan premium ({fm['trailing_pe']:.1f}x P/E) dibanding median sektor ({peer_bench['peer_pe']:.1f}x)."
            )
        elif fm["trailing_pe"] < peer_bench["peer_pe"] * 0.85:
            bulls.append(
                f"Valuasi diskon ({fm['trailing_pe']:.1f}x P/E) dibanding median kompetitor ({peer_bench['peer_pe']:.1f}x)."
            )

    if len(bulls) < 2 and fundamentals.get("insights"):
        bulls.append(fundamentals["insights"][0])
    if not bulls:
        bulls.append("Stabilisasi fundamental dan efisiensi operasional dapat menjadi katalis pemulihan harga.")
    if not bears:
        bears.append("Risiko makroekonomi (suku bunga, nilai tukar, dan arus dana asing) tetap dapat memicu koreksi pasar.")

    return {"bull_catalysts": bulls[:4], "key_risks": bears[:4]}


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GFM markdown table without requiring optional `tabulate`."""
    if df is None or df.empty:
        return "_Data peer belum tersedia._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for val in row.tolist():
            if val is None or (isinstance(val, float) and np.isnan(val)):
                cells.append("-")
            else:
                cells.append(str(val).replace("|", "/"))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


def generate_research_report_exports(
    fundamentals: dict[str, Any],
    decision: dict[str, Any],
    valuation: dict[str, Any],
    seasonality: dict[str, Any],
    sentiment: dict[str, Any],
    backtest_info: dict[str, Any],
    dupont_info: dict[str, Any],
    peers_df: pd.DataFrame,
    current_price: float,
    horizon: int,
    capm_info: dict[str, Any] | None = None,
    thesis: dict[str, list[str]] | None = None,
) -> tuple[str, str]:
    """Generate both Markdown and standalone Print-to-PDF HTML CFA-style Equity Research reports."""
    ticker = fundamentals["ticker"]
    name = fundamentals["company_name"]
    curr = fundamentals["currency"]
    tp = decision["trade_plan"]
    ens_m = backtest_info.get("ensemble_metrics")
    own = fundamentals["ownership"]

    def _fmt(v: float | None, compact: bool = False) -> str:
        return format_currency(v, curr, compact=compact)

    reasons_md = "\n".join(
        f"- **{r['pillar']} ({r['status']}):** {r['detail']}" for r in decision["reasons"]
    )
    bulls = (thesis or {}).get("bull_catalysts", fundamentals.get("insights", []))
    bears = (thesis or {}).get("key_risks", [])
    bulls_md = "\n".join(f"- {b}" for b in bulls)
    bears_md = "\n".join(f"- {b}" for b in bears) if bears else "- Risiko volatilitas makro dan sentimen pasar."
    peers_md = _df_to_markdown_table(peers_df)

    capm_line = ""
    if capm_info:
        capm_line = (
            f"**{capm_info['mode']}:** {capm_info['raw_discount_rate_pct']:.2f}% "
            f"(Rf {capm_info['rf_pct']:.2f}%, Beta {capm_info['beta']:.2f}x, ERP {capm_info['erp_pct']:.2f}%, Ke {capm_info['ke_pct']:.2f}%)"
        )

    md_report = f"""# Equity Research Summary: {name} ({ticker})

**Institutional Rating (12M):** `{valuation['rating']}` | **Blended 12M Target:** {_fmt(valuation['blended_target'])} ({valuation['blended_upside_pct']:+.2f}%)  
**Swing Verdict ({horizon}H):** `{decision['verdict']}` | **Tingkat Risiko:** `{decision['risk_level']}` ({decision['risk_score']}/100)  
**Harga Saat Ini:** {_fmt(current_price)} | **Nilai Wajar Intrinsik ({valuation['method_used']}):** {_fmt(valuation['fair_value'])} ({valuation['upside_pct']:+.2f}%)  
{capm_line}

---

## 1. Investment Thesis: Catalysts vs Key Risks
### Bull Case (Catalysts)
{bulls_md}

### Bear Case (Key Investment Risks)
{bears_md}

---

## 2. Profil Emiten & Struktur Kepemilikan
- **Grup / Pemilik Utama:** {fundamentals['owner_group']}
- **Pengendali:** {fundamentals['controller']}
- **Sektor / Industri:** {fundamentals['sector']} / {fundamentals['industry']}
- **Pembagian Kepemilikan:** Pengendali/Insider {own['controller_insider_pct']:.1f}% | Institusi {own['institutional_pct']:.1f}% | Publik/Free Float {own['public_float_pct']:.1f}%

---

## 3. Keputusan Kuantitatif, Probabilitas & Swing Trade Plan
- **Proyeksi Return ({horizon}H):** {decision['expected_return_pct']:+.2f}%
- **Peluang Harga Naik:** {decision['prob_up_pct']:.1f}% | **Peluang Harga Turun:** {decision['prob_down_pct']:.1f}%
- **Risiko Koreksi ≥ 5% selama holding:** {decision['prob_drawdown_5pct']:.1f}% | **VaR 95%:** {decision['var_95_pct']:+.2f}%
- **Backtest Ensemble ({ens_m.folds} folds):** MAPE {ens_m.mape:.2f}% | Directional Accuracy {ens_m.directional_accuracy:.1f}% | Conformal Coverage 80%: {ens_m.coverage_80:.1f}%
- **Entry Zone:** {_fmt(tp['entry_low'])} – {_fmt(tp['entry_high'])} | **TP1 / TP2:** {_fmt(tp['tp1_price'])} / {_fmt(tp['tp2_price'])} | **Stop Loss:** {_fmt(tp['stop_loss_price'])} (R:R {tp['rr_ratio']:.2f}x)

{reasons_md}

---

## 4. DuPont ROE Analysis & Peer Comparison
{dupont_info.get('diagnosis', '')}

{peers_md}

---

*Disclaimer: Laporan ini dihasilkan otomatis oleh Equora Research untuk keperluan riset edukasi & kompetisi equity research, bukan saran investasi berlisensi.*
"""

    bulls_html = "".join(f"<li>{html.escape(b)}</li>" for b in bulls)
    bears_html = "".join(f"<li>{html.escape(b)}</li>" for b in bears)
    peers_table_html = (
        peers_df.to_html(index=False, border=0, classes="data-table")
        if not peers_df.empty
        else "<p>Data peer belum tersedia.</p>"
    )
    sens_table_html = valuation["sensitivity_df"].to_html(index=False, border=0, classes="data-table")
    rating_bg = "#15803d" if valuation["rating"] == "BUY" else ("#b91c1c" if valuation["rating"] == "SELL" else "#b45309")

    html_report = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8" />
<title>Equity Research Report | {html.escape(ticker)}</title>
<style>
  body {{ font-family: 'Segoe UI', Inter, Arial, sans-serif; color: #0f172a; margin: 26px auto; max-width: 920px; line-height: 1.5; }}
  .header {{ border-bottom: 3px solid #1d4ed8; padding-bottom: 12px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: flex-end; }}
  .title {{ font-size: 23px; font-weight: 700; margin: 0; }}
  .sub {{ font-size: 13px; color: #475569; margin-top: 4px; }}
  .badge {{ background: {rating_bg}; color: #fff; padding: 7px 14px; border-radius: 6px; font-weight: 700; font-size: 14px; letter-spacing: 0.5px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 14px 0; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 12px 0; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 12px; }}
  .card .k {{ font-size: 11px; text-transform: uppercase; color: #64748b; }}
  .card .v {{ font-size: 17px; font-weight: 700; margin-top: 2px; }}
  h2 {{ font-size: 15px; border-left: 4px solid #1d4ed8; padding-left: 8px; margin-top: 20px; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
  .data-table th {{ background: #1e293b; color: #fff; text-align: left; padding: 6px 8px; }}
  .data-table td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; }}
  .footer {{ margin-top: 24px; font-size: 11px; color: #64748b; border-top: 1px solid #cbd5e1; padding-top: 8px; }}
  @media print {{ body {{ margin: 10px; }} }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <p class="title">{html.escape(name)} ({html.escape(ticker)})</p>
      <p class="sub">{html.escape(fundamentals['sector'])} • {html.escape(fundamentals['owner_group'])} • Swing Horizon {horizon}H</p>
    </div>
    <div class="badge">{html.escape(valuation['rating'])} • 12M TP {html.escape(_fmt(valuation['blended_target']))}</div>
  </div>

  <div class="grid">
    <div class="card"><div class="k">Harga Terakhir</div><div class="v">{html.escape(_fmt(current_price))}</div></div>
    <div class="card"><div class="k">Blended 12M Target</div><div class="v">{html.escape(_fmt(valuation['blended_target']))} ({valuation['blended_upside_pct']:+.1f}%)</div></div>
    <div class="card"><div class="k">Intrinsic Fair Value</div><div class="v">{html.escape(_fmt(valuation['fair_value']))}</div></div>
    <div class="card"><div class="k">Swing Verdict &amp; Risk</div><div class="v">{html.escape(decision['verdict'])}</div></div>
  </div>

  <h2>1. Investment Thesis (Catalysts vs Key Risks)</h2>
  <div class="grid-2">
    <div class="card"><strong>Bull Case / Catalysts</strong><ul>{bulls_html}</ul></div>
    <div class="card"><strong>Bear Case / Key Risks</strong><ul>{bears_html}</ul></div>
  </div>

  <h2>2. Profil Kepemilikan &amp; Metodologi Diskonto</h2>
  <p><strong>Pengendali:</strong> {html.escape(fundamentals['controller'])}<br />
     <strong>Distribusi Kepemilikan:</strong> Pengendali/Insider {own['controller_insider_pct']:.1f}% &bull; Institusi {own['institutional_pct']:.1f}% &bull; Publik/Free Float {own['public_float_pct']:.1f}%<br />
     <strong>Asumsi Diskonto:</strong> {html.escape(capm_line or valuation['method_used'])}</p>

  <h2>3. Perbandingan Kompetitor (Peer Comparison)</h2>
  {peers_table_html}

  <h2>4. Matriks Sensitivitas Valuasi ({html.escape(valuation['method_used'])})</h2>
  {sens_table_html}

  <div class="footer">
    Dibuat dengan Equora Research (Forecast &amp; Equity Research Intelligence Suite). Gunakan <strong>Ctrl+P &rarr; Save as PDF</strong> untuk ekspor PDF laporan lomba. Bukan saran investasi berlisensi.
  </div>
</body>
</html>"""

    return md_report, html_report
