"""Live news fetching (Yahoo Finance + Google News RSS ID/EN) and bilingual sentiment scoring."""

from __future__ import annotations

import email.utils
import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

import numpy as np
import requests
import streamlit as st
import yfinance as yf

from src.constants import (
    INTENSIFIERS,
    NEGATION_WORDS,
    SENTIMENT_LEXICON_NEG,
    SENTIMENT_LEXICON_POS,
)
from src.data_loader import is_idx_ticker


def _clean_company_query(company_name: str, ticker: str) -> str:
    name = re.sub(r"\b(PT|Tbk|Persero|Inc\.?|Corp\.?|Corporation|Ltd\.?|Holdings?|PLC)\b", "", company_name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip(" ,.-()")
    if not name or len(name) < 3:
        return ticker.replace(".JK", "")
    return " ".join(name.split()[:3])


def _parse_pub_date(raw_val: Any) -> datetime:
    now = datetime.now(timezone.utc)
    if raw_val is None:
        return now
    if isinstance(raw_val, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw_val), tz=timezone.utc)
        except Exception:
            return now
    text = str(raw_val).strip()
    if not text:
        return now
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return now


def score_headline_bilingual(headline: str) -> tuple[float, str, list[str]]:
    """Score a single headline in [-1.0, +1.0] using Indonesian + English financial lexicon."""
    raw = html.unescape(headline or "").lower()
    clean = re.sub(r"[^a-z0-9\s\-]", " ", raw)
    tokens = clean.split()

    score = 0.0
    matched: list[str] = []

    # Check multi-word phrases first
    consumed = set()
    for lexicon in (SENTIMENT_LEXICON_POS, SENTIMENT_LEXICON_NEG):
        for phrase, weight in lexicon.items():
            if " " in phrase and phrase in clean:
                idx_pos = clean.find(phrase)
                prefix_words = clean[:idx_pos].split()[-2:]
                negated = any(w in NEGATION_WORDS for w in prefix_words)
                intensified = any(w in INTENSIFIERS for w in prefix_words)
                w = weight * (1.25 if intensified else 1.0)
                if negated:
                    w = -0.75 * w
                score += w
                matched.append(phrase)
                for pw in phrase.split():
                    consumed.add(pw)

    # Check single tokens
    for i, tok in enumerate(tokens):
        if tok in consumed:
            continue
        weight = SENTIMENT_LEXICON_POS.get(tok)
        if weight is None:
            weight = SENTIMENT_LEXICON_NEG.get(tok)
        if weight is None:
            continue
        window = tokens[max(0, i - 2) : i]
        negated = any(w in NEGATION_WORDS for w in window)
        intensified = any(w in INTENSIFIERS for w in window)
        w = weight * (1.25 if intensified else 1.0)
        if negated:
            w = -0.75 * w
        score += w
        matched.append(tok)

    # Smooth squashing to [-1, +1]
    norm_score = float(np.tanh(score / 1.35))
    if norm_score >= 0.16:
        label = "Bullish"
    elif norm_score <= -0.16:
        label = "Bearish"
    else:
        label = "Netral"
    return round(norm_score, 3), label, matched[:4]


def _fetch_yfinance_news(ticker: str) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    try:
        items = yf.Ticker(ticker).news or []
        for item in items[:15]:
            if not isinstance(item, dict):
                continue
            content = item.get("content") if isinstance(item.get("content"), dict) else {}
            title = content.get("title") or item.get("title") or ""
            if not title:
                continue
            provider_obj = content.get("provider") if isinstance(content.get("provider"), dict) else {}
            source = provider_obj.get("displayName") or item.get("publisher") or "Yahoo Finance"
            url_obj = content.get("canonicalUrl") if isinstance(content.get("canonicalUrl"), dict) else {}
            link = url_obj.get("url") or item.get("link") or ""
            pub_raw = content.get("pubDate") or item.get("providerPublishTime")
            pub_dt = _parse_pub_date(pub_raw)
            articles.append(
                {
                    "title": str(title).strip(),
                    "source": str(source).strip(),
                    "link": str(link).strip(),
                    "published_dt": pub_dt,
                    "origin": "Yahoo Finance",
                }
            )
    except Exception:  # pragma: no cover - network dependent
        pass
    return articles


def _fetch_google_news_rss(ticker: str, company_name: str, is_idx: bool) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    short_code = ticker.replace(".JK", "").replace("^", "")
    clean_name = _clean_company_query(company_name, ticker)

    if ticker == "^JKSE":
        query = "IHSG OR Bursa Efek Indonesia saham"
        locale = "hl=id&gl=ID&ceid=ID:id"
    elif is_idx:
        query = f'"{short_code}" OR "{clean_name}" saham'
        locale = "hl=id&gl=ID&ceid=ID:id"
    else:
        query = f'"{short_code}" OR "{clean_name}" stock'
        locale = "hl=en-US&gl=US&ceid=US:en"

    rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&{locale}"
    try:
        resp = requests.get(
            rss_url,
            timeout=5,
            headers={"User-Agent": "Mozilla/5.0 (compatible; Equora/1.0)"},
        )
        if resp.status_code != 200 or not resp.content:
            return []
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:18]:
            title_raw = item.findtext("title") or ""
            if not title_raw:
                continue
            source_el = item.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else "Google News"
            # Strip trailing " - Source" from Google News title if present
            title = title_raw.split(" - ")[0].strip() if " - " in title_raw else title_raw.strip()
            link = (item.findtext("link") or "").strip()
            pub_dt = _parse_pub_date(item.findtext("pubDate"))
            articles.append(
                {
                    "title": title,
                    "source": source,
                    "link": link,
                    "published_dt": pub_dt,
                    "origin": "Google News RSS",
                }
            )
    except Exception:  # pragma: no cover - network dependent
        pass
    return articles


def _call_gemini_summary(
    ticker: str,
    company_name: str,
    articles: list[dict[str, Any]],
    api_key: str,
) -> tuple[str | None, float | None]:
    """Optional Gemini AI executive sentiment synthesis when user supplies an API key."""
    if not api_key or not articles:
        return None, None
    headlines = "\n".join(f"- [{a['source']}, {a['date_str']}] {a['title']}" for a in articles[:12])
    prompt = (
        f"Anda adalah analis equity research. Evaluasi sentimen berita terkini untuk saham {ticker} ({company_name}) "
        f"berdasarkan headline berikut:\n{headlines}\n\n"
        "Jawab dalam Bahasa Indonesia ringkas maksimal 4 kalimat berisi:\n"
        "1) SKOR: <angka desimal antara -1.0 sampai 1.0>\n"
        "2) RINGKASAN: <katalis utama positif/negatif & dampaknya untuk prospek jangka pendek>.\n"
        "Format wajib baris pertama dimulai 'SKOR:' dan baris kedua dimulai 'RINGKASAN:'."
    )
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    try:
        resp = requests.post(
            endpoint,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=8,
        )
        if resp.status_code != 200:
            return None, None
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        if not text:
            return None, None
        score_match = re.search(r"SKOR:\s*([+-]?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        ai_score = float(np.clip(float(score_match.group(1)), -1.0, 1.0)) if score_match else None
        sum_match = re.search(r"RINGKASAN:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
        summary = sum_match.group(1).strip() if sum_match else text.strip()
        return summary, ai_score
    except Exception:  # pragma: no cover - network dependent
        return None, None


@st.cache_data(ttl="20m", max_entries=64, show_spinner=False)
def fetch_and_score_news(
    ticker: str,
    company_name: str,
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """Fetch, deduplicate, and recency-weight score recent news from Yahoo Finance & Google News RSS."""
    is_idx = is_idx_ticker(ticker)
    raw_items = _fetch_yfinance_news(ticker) + _fetch_google_news_rss(ticker, company_name, is_idx)

    now = datetime.now(timezone.utc)
    seen_keys: set[str] = set()
    scored_articles: list[dict[str, Any]] = []

    for art in raw_items:
        norm_title = re.sub(r"[^a-z0-9]", "", art["title"].lower())[:55]
        if not norm_title or norm_title in seen_keys:
            continue
        seen_keys.add(norm_title)

        pub_dt: datetime = art["published_dt"]
        age_days = max(0.0, (now - pub_dt).total_seconds() / 86400.0)
        # Recency half-life ~ 4 days
        recency_w = float(np.exp(-age_days / 5.5))
        score, label, matched = score_headline_bilingual(art["title"])

        scored_articles.append(
            {
                "title": art["title"],
                "source": art["source"],
                "origin": art["origin"],
                "link": art["link"],
                "date_str": pub_dt.strftime("%Y-%m-%d %H:%M"),
                "age_days": round(age_days, 1),
                "recency_weight": round(recency_w, 3),
                "score": score,
                "label": label,
                "keywords": ", ".join(matched) if matched else "-",
            }
        )

    scored_articles.sort(key=lambda x: x["age_days"])
    scored_articles = scored_articles[:25]

    if not scored_articles:
        return {
            "article_count": 0,
            "aggregate_score": 0.0,
            "confidence": 0.0,
            "overall_label": "Netral (Belum Ada Berita)",
            "badge_color": "gray",
            "bullish_count": 0,
            "neutral_count": 0,
            "bearish_count": 0,
            "engine_used": "Bilingual Lexicon",
            "ai_summary": "",
            "articles": [],
        }

    weights = np.array([a["recency_weight"] for a in scored_articles], dtype=float)
    scores = np.array([a["score"] for a in scored_articles], dtype=float)
    agg_score = float(np.sum(weights * scores) / max(np.sum(weights), 1e-6))

    bullish_cnt = sum(1 for a in scored_articles if a["label"] == "Bullish")
    bearish_cnt = sum(1 for a in scored_articles if a["label"] == "Bearish")
    neutral_cnt = len(scored_articles) - bullish_cnt - bearish_cnt

    confidence = float(np.clip(np.sum(weights) / 4.5, 0.2, 1.0))
    engine_used = "Bilingual Financial Lexicon (ID + EN)"
    ai_summary = ""

    if gemini_api_key.strip():
        g_sum, g_score = _call_gemini_summary(ticker, company_name, scored_articles, gemini_api_key.strip())
        if g_sum:
            ai_summary = g_sum
            engine_used = "Gemini 2.5 Flash + Bilingual Lexicon"
        if g_score is not None:
            agg_score = float(0.65 * g_score + 0.35 * agg_score)
            confidence = max(confidence, 0.80)

    agg_score = round(float(np.clip(agg_score, -1.0, 1.0)), 3)
    if agg_score >= 0.14:
        overall_label = "Bullish (Positif)"
        badge_color = "green"
    elif agg_score <= -0.14:
        overall_label = "Bearish (Negatif)"
        badge_color = "red"
    else:
        overall_label = "Netral / Campuran"
        badge_color = "gray"

    return {
        "article_count": len(scored_articles),
        "aggregate_score": agg_score,
        "confidence": round(confidence, 2),
        "overall_label": overall_label,
        "badge_color": badge_color,
        "bullish_count": bullish_cnt,
        "neutral_count": neutral_cnt,
        "bearish_count": bearish_cnt,
        "engine_used": engine_used,
        "ai_summary": ai_summary,
        "articles": scored_articles,
    }
