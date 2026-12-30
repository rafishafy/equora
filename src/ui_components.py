"""Shared Obscura 8-Bit Cloud-Paper UI kit, frameless pixel silhouettes, and layperson translators."""

from __future__ import annotations

import base64
from functools import lru_cache
import html
import re
import struct
from typing import Any
import zlib

import streamlit as st

from src.data_loader import format_currency

_OBSCURA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Jersey+10&family=Manrope:wght@400;500;600;700;800&display=swap');

/* Full-bleed Cloud Mist sky canvas while Streamlit base stays #FFFFFF so sparklines/charts never get blue boxes */
.stApp,
[data-testid="stAppViewContainer"] {
  background-color: #E3F1FE !important;
}

[data-testid="stHeader"] {
  background-color: rgba(227, 241, 254, 0.90) !important;
  backdrop-filter: blur(8px);
}

/* Centered Obscura reading width with generous Cloud Mist side margins */
[data-testid="stMainBlockContainer"] {
  max-width: 1220px;
  margin-left: auto;
  margin-right: auto;
}

/* Level 1: Paper-White elevated cards with generous internal padding */
[class*="st-key-card_"] {
  background-color: #FFFFFF !important;
  border: 1px solid #C6DDF2 !important;
  border-radius: 16px !important;
  padding: 20px 24px !important;
  margin-bottom: 6px;
  box-shadow:
    rgba(15, 34, 52, 0.01) 0px 27px 11px 0px,
    rgba(15, 34, 52, 0.02) 0px 15px 9px 0px,
    rgba(15, 34, 52, 0.04) 0px 7px 7px 0px,
    rgba(15, 34, 52, 0.05) 0px 2px 4px 0px !important;
}

/* Slightly more compact padding on 4-column KPI cards so values never truncate */
[class*="st-key-card_"][class*="_kpi_"] {
  padding: 16px 18px !important;
}

/* Level 2: Soft sky-washed inner panels (never stack shadows) */
[class*="st-key-subcard_"] {
  background-color: #EAF4FE !important;
  border: 1px solid #C5DEF5 !important;
  border-radius: 12px !important;
  padding: 14px 16px !important;
  box-shadow: none !important;
}

/* Ensure Vega SVG sparklines & Altair charts blend seamlessly on BOTH white cards and blue subcards */
[data-testid="stMetricChart"],
[data-testid="stVegaLiteChart"],
.vega-embed,
[data-testid="stMetricChart"] svg,
[data-testid="stMetricChart"] svg.marks,
[data-testid="stVegaLiteChart"] svg,
.vega-embed svg {
  background: transparent !important;
  background-color: transparent !important;
}

[data-testid="stMetricChart"] svg rect.background,
[data-testid="stMetricChart"] svg path.background,
[data-testid="stVegaLiteChart"] svg rect.background,
[data-testid="stVegaLiteChart"] svg path.background,
.vega-embed svg rect.background,
.vega-embed svg path.background {
  fill: transparent !important;
}

/* Semantic inline insight highlights for effortless scanning */
.equora-insight-p {
  font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;
  font-size: 15px;
  line-height: 1.68;
  color: #232629;
  margin: 6px 0 4px 0;
}

.equora-hl-green {
  color: #065F46;
  background: #ECFDF5;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 5px;
}

.equora-hl-red {
  color: #9F1239;
  background: #FFF1F2;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 5px;
}

.equora-hl-blue {
  color: #1E40AF;
  background: #EFF6FF;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 5px;
}

.equora-hl-orange {
  color: #B8370B;
  background: #FFF0EA;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 5px;
}

.equora-hl-ink {
  color: #101828;
  font-weight: 700;
}

.equora-title-green { color: #047857; }
.equora-title-red { color: #BE123C; }
.equora-title-blue { color: #1D4ED8; }
.equora-title-orange { color: #DF4712; }
.equora-title-gray { color: #475467; }

[data-testid="stMetricValue"] {
  font-variant-numeric: tabular-nums;
}

/* Uniform Jersey 10 pixel display headings (strictly weight 400 so pixels stay crisp) */
.equora-ticker-pixel {
  font-family: 'Jersey 10', ui-sans-serif, system-ui, sans-serif;
  font-size: 32px;
  line-height: 0.95;
  letter-spacing: 0.01em;
  color: #E04812;
  font-weight: 400;
}

.equora-display-h1 {
  font-family: 'Jersey 10', ui-sans-serif, system-ui, sans-serif;
  font-size: clamp(38px, 4vw, 48px);
  line-height: 0.96;
  letter-spacing: -0.015em;
  color: #232629;
  margin: 2px 0 6px 0;
  font-weight: 400;
}

.equora-section-h2 {
  font-family: 'Jersey 10', ui-sans-serif, system-ui, sans-serif;
  font-size: clamp(32px, 3vw, 38px);
  line-height: 1.02;
  letter-spacing: -0.015em;
  color: #232629;
  margin: 4px 0 4px 0;
  font-weight: 400;
}

.equora-orange {
  color: #E04812;
}

.equora-eyebrow {
  display: inline-block;
  font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #B8370B;
  background: #FFF0EA;
  border: 1px solid #FAD1C1;
  border-radius: 6px;
  padding: 2px 8px;
}

.equora-sub {
  font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;
  font-size: 14.5px;
  line-height: 1.55;
  color: #525860;
  margin: 0;
}

/* Clean card header (optional frameless pixel silhouette ONLY on primary highlight card) */
.equora-card-head {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 0 0 8px 0;
}

.equora-card-head-plain {
  margin: 0 0 8px 0;
}

.equora-card-icon {
  flex-shrink: 0;
}

.equora-card-title {
  font-family: 'Jersey 10', ui-sans-serif, system-ui, sans-serif;
  font-size: 30px;
  line-height: 1.02;
  letter-spacing: -0.01em;
  color: #232629;
  font-weight: 400;
  margin: 0;
}

.equora-card-sub {
  font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;
  font-size: 13.5px;
  line-height: 1.5;
  color: #5C6470;
  margin: 4px 0 0 0;
}

/* Sidebar 8-bit brand lockup */
.equora-sidebar-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 0 0 6px 0;
}

.equora-sidebar-name {
  font-family: 'Jersey 10', ui-sans-serif, system-ui, sans-serif;
  font-size: 30px;
  line-height: 0.95;
  color: #232629;
  font-weight: 400;
  margin: 0;
  white-space: nowrap;
}

/* Obscura macOS window chrome bar inside hero card */
.equora-winbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-bottom: 12px;
  margin-bottom: 14px;
  border-bottom: 1px solid #E5F0FA;
}

.equora-dots {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.equora-dot {
  width: 10px;
  height: 10px;
  border-radius: 999px;
  display: inline-block;
}

.equora-win-tag {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 11px;
  color: #525860;
  background: #F4F9FE;
  border: 1px solid #D5E6F6;
  border-radius: 6px;
  padding: 2px 8px;
}

.equora-hero-row {
  display: flex;
  align-items: flex-start;
  gap: 16px;
}

.equora-ticker-line {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: 2px;
}

/* Living-Page subtle CSS motion */
@keyframes equoraFloatCloud {
  0%, 100% { transform: translateY(0px) translateX(0px); }
  50% { transform: translateY(-4px) translateX(4px); }
}

@keyframes equoraBotBreath {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-3px); }
}

.equora-cloud-drift {
  display: inline-block;
  animation: equoraFloatCloud 9s ease-in-out infinite;
}

.equora-bot-bob {
  flex-shrink: 0;
  animation: equoraBotBreath 4.2s ease-in-out infinite;
}

.equora-cloud-divider {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 20px;
  padding: 8px 24px 4px 24px;
  user-select: none;
  pointer-events: none;
}

/* Grounded Ember Crust footer block */
.equora-footer {
  background-color: #6C3200;
  color: #FFF7F0;
  border-radius: 16px;
  padding: 24px 28px;
  margin-top: 26px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}

.equora-footer-brand {
  font-family: 'Jersey 10', ui-sans-serif, system-ui, sans-serif;
  font-size: 34px;
  line-height: 0.95;
  color: #FFF7F0;
  font-weight: 400;
  margin: 0 0 6px 0;
}

.equora-footer-note {
  font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;
  font-size: 13px;
  line-height: 1.55;
  color: #F2D5BE;
  margin: 0;
  max-width: 720px;
}

.equora-footer-pill {
  font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;
  font-size: 12px;
  font-weight: 600;
  color: #FFF7F0;
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.22);
  border-radius: 6px;
  padding: 6px 12px;
}

@media (prefers-reduced-motion: reduce) {
  .equora-cloud-drift,
  .equora-bot-bob {
    animation: none !important;
  }
}
</style>
"""


def inject_obscura_theme() -> None:
    """Inject Obscura 8-bit Cloud-Paper CSS with generous card margins and seamless white chart tokens."""
    st.html(_OBSCURA_CSS)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


@lru_cache(maxsize=64)
def _render_pixel_png_uri(
    grid: tuple[str, ...],
    palette_items: tuple[tuple[str, tuple[int, int, int, int]], ...],
    scale: int = 4,
) -> str:
    """Encode a flat 8-bit RGBA pixel grid into a crisp PNG data URI."""
    palette = dict(palette_items)
    h = len(grid)
    w = len(grid[0]) if h else 1
    out_w = w * scale
    out_h = h * scale

    raw_rows = bytearray()
    for row in grid:
        line = bytearray()
        for ch in row:
            rgba = palette.get(ch, (0, 0, 0, 0))
            line.extend(rgba * scale)
        for _ in range(scale):
            raw_rows.append(0)
            raw_rows.extend(line)

    ihdr = struct.pack(">IIBBBBB", out_w, out_h, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=9))
        + _png_chunk(b"IEND", b"")
    )
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


# Frameless transparent-background 8-bit pixel palette (zero square box borders)
_ICON_PALETTE: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    (".", (0, 0, 0, 0)),
    ("K", (35, 38, 41, 255)),       # #232629 Graphite Ink outline
    ("O", (255, 94, 36, 255)),      # #FF5E24 Signal Orange
    ("D", (201, 65, 16, 255)),      # #C94110 Deep Orange shade
    ("W", (255, 255, 255, 255)),    # #FFFFFF Specular highlight
    ("C", (215, 236, 253, 255)),    # #D7ECFD Soft sky tint
    ("S", (92, 96, 102, 255)),      # #5C6066 Slate Pencil
    ("G", (5, 150, 105, 255)),      # #059669 Deep Emerald
    ("E", (16, 185, 129, 255)),     # #10B981 Bright Emerald
    ("B", (29, 78, 216, 255)),      # #1D4ED8 Deep Cobalt
    ("Y", (245, 158, 11, 255)),     # #F59E0B Warm Gold
    ("A", (252, 211, 77, 255)),     # #FCD34D Bright Gold
)

# 7 pure frameless 16x16 free-silhouette pixel objects (no square box border)
_PIXEL_ICON_GRIDS: dict[str, tuple[str, ...]] = {
    "brand": (
        "............K...",
        "...........KGG..",
        "..........KGGK..",
        "......K...KGGK..",
        ".....KOK..KGGK..",
        ".....KOK..KGGK..",
        "..K..KOK..KGGK..",
        ".KGG.KOK..KGGK..",
        ".KGG.KOK..KGGK..",
        ".KGG.KOK..KGGK..",
        ".KGG.KDK..KGGK..",
        ".KGG..K....KK...",
        ".KGG............",
        "..KK............",
        ".KKKKKKKKKKKKKK.",
        "................",
    ),
    "bulb": (
        ".....KKKKKK.....",
        "...KKAAAAAAKK...",
        "..KAAWWAAAAYYK..",
        ".KAAWWAAAAAAYYK.",
        ".KAAAAAAAAAAYYK.",
        ".KAAAYYYYYYYYYK.",
        "..KAAYYYYYYYYK..",
        "...KKYYYYYYKK...",
        "....KYYYYYYK....",
        "....KKKKKKKK....",
        ".....KSSSSK.....",
        ".....KKKKKK.....",
        ".....KSSSSK.....",
        "......KKKK......",
        "................",
        "................",
    ),
    "shield": (
        "....KKKKKKKK....",
        "..KKGGGGGGGGKK..",
        ".KGGEEEEEEEEGGK.",
        ".KGGEWEEEEGGGGK.",
        ".KGGEEWWEEGGGGK.",
        ".KGGEEEWWGGGGGK.",
        ".KGGEEEEGGGGGGK.",
        "..KGGGGGGGGGGK..",
        "..KGGGGGGGGGGK..",
        "...KGGGGGGGGK...",
        "....KGGGGGGK....",
        ".....KGGGGK.....",
        "......KGGK......",
        ".......KK.......",
        "................",
        "................",
    ),
    "coin": (
        "....KKKKKKKK....",
        "..KKAAAAAAAAKK..",
        ".KAAWWAAAAAAYYK.",
        ".KAAWYYYYYYAYYK.",
        "KAAAYYAAAAGYYYYK",
        "KAAAYYAAYYYYYYYK",
        "KAAAYYYYYYYYYYYK",
        "KAAAYYAAYYYYYYYK",
        "KAAAYYAAYYYYYYYK",
        ".KAAYYYYYYYYYYK.",
        ".KAAYYYYYYYYYYK.",
        "..KKYYYYYYYYKK..",
        "....KKKKKKKK....",
        "................",
        "................",
        "................",
    ),
    "building": (
        "....KKKKKKKK....",
        "...KBBBBBBBBK...",
        "...KBCCBBCCBK...",
        "...KBCCBBCCBK...",
        "...KBBBBBBBBK...",
        "...KBCCBBCCBK...",
        "...KBCCBBCCBK...",
        "...KBBBBBBBBK...",
        "...KBCCBBCCBK...",
        "...KBCCBBCCBK...",
        "...KBBBOOBBBK...",
        "...KBBBOOBBBK...",
        "..KKKKKKKKKKKK..",
        "..KSSSSSSSSSSK..",
        "..KKKKKKKKKKKK..",
        "................",
    ),
    "trophy": (
        "...KKKKKKKKKK...",
        ".KKAAAAAAAAAAKK.",
        "KAAKAAWWAAAAYKAK",
        "KAAKAAAAAAAAYKAK",
        "KAAKAAYYYYYYYKAK",
        ".KKKAAYYYYYYKKK.",
        "...KAAYYYYYYK...",
        "....KKYYYYKK....",
        "......KYYK......",
        "......KYYK......",
        ".....KYYYYK.....",
        "....KYYYYYYK....",
        "...KKKKKKKKKK...",
        "...KSSSSSSSSK...",
        "...KKKKKKKKKK...",
        "................",
    ),
    "radar": (
        "....KKKKKK......",
        "..KKCCCCCCKK....",
        ".KCCWWCCCCCCK...",
        ".KCWWCCCCCCCCK..",
        ".KCCCCCOOCCCK...",
        ".KCCCCCOOCCCK...",
        ".KCCCCCCCCCCK...",
        "..KKCCCCCCKK....",
        "....KKKKKKK.....",
        ".........KOK....",
        "..........KOK...",
        "...........KOK..",
        "............KDK.",
        ".............KK.",
        "................",
        "................",
    ),
}

PIXEL_ICON_KEYS: tuple[str, ...] = tuple(_PIXEL_ICON_GRIDS.keys())


def pixel_icon_uri(icon_key: str) -> str:
    """Return cached base64 PNG data URI for a frameless 8-bit pixel silhouette."""
    grid = _PIXEL_ICON_GRIDS.get(icon_key, _PIXEL_ICON_GRIDS["brand"])
    return _render_pixel_png_uri(grid, _ICON_PALETTE, scale=3)


def pixel_icon_img(icon_key: str, size: int = 28) -> str:
    """Return crisp pixelated <img> tag for a frameless 8-bit silhouette."""
    uri = pixel_icon_uri(icon_key)
    return (
        f'<img src="{uri}" width="{size}" height="{size}" '
        'style="image-rendering:pixelated; display:block;" alt="" />'
    )


def _pixel_cloud_img(width: int = 84) -> str:
    """Pure flat 8-bit pixel cloud sprite rendered as crisp pixelated PNG data URI."""
    cloud_grid = (
        ".......OOOOOO.........",
        ".....OOWWWWWWOO.......",
        "....OWWWWWWWWWWO......",
        "..OOWWWWWWWWWWWWOOO...",
        ".OWWWWWWWWWWWWWWWWWO..",
        ".OWWWWWWWWWWWWWWWSSO..",
        ".OWWWWWWWWWWWWWWWSSO..",
        ".OSSSSSSSSSSSSSSSSSO..",
        "..OOOOOOOOOOOOOOOOO...",
    )
    palette = (
        (".", (0, 0, 0, 0)),
        ("O", (92, 96, 102, 255)),
        ("W", (255, 255, 255, 255)),
        ("S", (211, 234, 253, 255)),
    )
    uri = _render_pixel_png_uri(cloud_grid, palette, scale=4)
    height = max(22, int(round(width * len(cloud_grid) / len(cloud_grid[0]))))
    return (
        f'<img src="{uri}" width="{width}" height="{height}" '
        'style="image-rendering:pixelated; display:block;" alt="" />'
    )


def _living_ticker_bot_img(mood: str) -> str:
    """One Living Thing: 8-bit retro Ticker-Bot CRT mascot reacting live to stock verdict."""
    if mood == "bull":
        screen_rgba = (236, 253, 245, 255)
        accent_rgba = (5, 150, 105, 255)
        bot_grid = (
            "........OO........",
            "........KK........",
            "..KKKKKKKKKKKKKK..",
            ".KOOOOOOOOOOOOOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOBBKBKBBBGBOOK.",
            ".KOOBBBBBBBGGBOOK.",
            ".KOOBBBBBGGBBBOOK.",
            ".KOOBBBGGBBBBBOOK.",
            ".KOOBGGBBBBBBBOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOLLOOOOOOOGGOK.",
            ".KDDDDDDDDDDDDDDK.",
            "..KKKKKKKKKKKKKK..",
            ".......SSSS.......",
            ".....KKKKKKKK.....",
            ".....KSSSSSSK.....",
            ".....KKKKKKKK.....",
        )
    elif mood == "bear":
        screen_rgba = (255, 241, 242, 255)
        accent_rgba = (225, 29, 72, 255)
        bot_grid = (
            "........OO........",
            "........KK........",
            "..KKKKKKKKKKKKKK..",
            ".KOOOOOOOOOOOOOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOBKKBBKKBBBOOK.",
            ".KOOBGGBBBBBBBOOK.",
            ".KOOBBBGGBBBBBOOK.",
            ".KOOBBBBBGGBBBOOK.",
            ".KOOBBBBBBBGGBOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOLLOOOOOOOGGOK.",
            ".KDDDDDDDDDDDDDDK.",
            "..KKKKKKKKKKKKKK..",
            ".......SSSS.......",
            ".....KKKKKKKK.....",
            ".....KSSSSSSK.....",
            ".....KKKKKKKK.....",
        )
    else:
        screen_rgba = (239, 246, 255, 255)
        accent_rgba = (29, 78, 216, 255)
        bot_grid = (
            "........OO........",
            "........KK........",
            "..KKKKKKKKKKKKKK..",
            ".KOOOOOOOOOOOOOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOBBKBBBBKBBOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOBBBGGBBGGBOOK.",
            ".KOOBGGBBGGBBBOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOBBBBBBBBBBOOK.",
            ".KOOLLOOOOOOOGGOK.",
            ".KDDDDDDDDDDDDDDK.",
            "..KKKKKKKKKKKKKK..",
            ".......SSSS.......",
            ".....KKKKKKKK.....",
            ".....KSSSSSSK.....",
            ".....KKKKKKKK.....",
        )

    palette = (
        (".", (0, 0, 0, 0)),
        ("K", (35, 38, 41, 255)),
        ("O", (255, 94, 36, 255)),
        ("D", (201, 65, 16, 255)),
        ("L", (255, 240, 234, 255)),
        ("S", (92, 96, 102, 255)),
        ("B", screen_rgba),
        ("G", accent_rgba),
    )
    uri = _render_pixel_png_uri(bot_grid, palette, scale=4)
    return (
        '<div class="equora-bot-bob" title="Maskot status Equora Research">'
        f'<img src="{uri}" width="64" height="64" '
        'style="image-rendering:pixelated; display:block;" alt="" />'
        "</div>"
    )


def hl(text: str, tone: str = "ink") -> str:
    """Wrap a core insight phrase in a clean bold semantic highlight span."""
    valid_tone = tone if tone in ("green", "red", "blue", "orange", "ink") else "ink"
    return f'<span class="equora-hl-{valid_tone}">{html.escape(str(text))}</span>'


_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def format_insight_html(content: str) -> str:
    """Convert any inline Markdown **bold** markers into crisp HTML bold spans."""
    return _MD_BOLD_RE.sub(r'<span class="equora-hl-ink">\1</span>', content)


def escape_md_inline(text: str) -> str:
    """Escape raw text for HTML and convert any **bold** markers into bold spans."""
    return format_insight_html(html.escape(str(text)))


def render_insight_paragraph(html_content: str) -> None:
    """Render a clean Manrope insight paragraph containing semantic hl(...) spans."""
    st.html(f'<p class="equora-insight-p">{format_insight_html(html_content)}</p>')


def friendly_verdict(verdict: str) -> tuple[str, str]:
    """Translate technical swing verdicts into clear, everyday Indonesian advice (HTML-highlighted)."""
    mapping: dict[str, tuple[str, str]] = {
        "Layak Swing Buy": (
            "Layak Dibeli Bertahap",
            f"Sinyal prediksi, tren harga, dan risiko mendukung untuk {hl('mulai beli secara bertahap', 'green')} "
            f"dengan tetap memasang {hl('batas pengaman (Stop Loss)', 'ink')}.",
        ),
        "Accumulate on Weakness": (
            "Cicil Saat Harga Turun Sedikit",
            f"Prospeknya masih cukup baik, tetapi lebih aman {hl('menunggu harga turun mendekati lantai penahan', 'blue')} "
            "sebelum mulai mencicil beli.",
        ),
        "Wait & See (Waspada Pullback)": (
            "Tunggu Dulu (Rawan Turun Sebentar)",
            f"Arah jangka pendek masih berpeluang naik, namun harga {hl('rawan turun sementara (pullback)', 'orange')} "
            "karena posisi sudah cukup tinggi atau arus uang melemah.",
        ),
        "Wait & See (Netral)": (
            "Pantau Dulu (Belum Ada Arah Kuat)",
            f"Sinyal naik dan turun sedang seimbang, sehingga lebih tenang {hl('menunggu arah baru yang lebih jelas', 'orange')} "
            "sebelum masuk.",
        ),
        "Rawan Koreksi / Hindari": (
            "Sebaiknya Hindari Dulu (Rawan Turun)",
            f"Tekanan penurunan dan risiko jangka pendek lebih besar daripada peluang naiknya. "
            f"{hl('Prioritaskan melindungi modal Anda dulu.', 'red')}",
        ),
    }
    return mapping.get(
        verdict,
        (
            verdict,
            "Gunakan angka peluang, risiko, dan panduan titik harga di bawah sebagai bahan pertimbangan sebelum mengambil keputusan.",
        ),
    )


def friendly_regime_badges(res: dict[str, Any]) -> list[tuple[str, str]]:
    """Return 3 concise single-row status badges (label, color) in plain Indonesian."""
    hurst_info = res.get("hurst_info", {})
    seasonality = res["seasonality"]
    sentiment = res["sentiment_info"]

    badges: list[tuple[str, str]] = []

    raw_hurst = str(hurst_info.get("regime", "")).lower()
    if "mean" in raw_hurst:
        badges.append(("Gaya gerak: Suka memantul", "blue"))
    elif "trend" in raw_hurst:
        badges.append(("Gaya gerak: Ikuti tren", "green"))
    else:
        badges.append(("Gaya gerak: Campuran", "gray"))

    seas_label = str(seasonality.get("label", "Lemah"))
    badges.append((f"Pola bulanan: {seas_label}", seasonality.get("badge_color", "gray")))

    raw_sent = str(sentiment.get("overall_label", "Netral")).lower()
    if "bullish" in raw_sent or "positif" in raw_sent:
        badges.append(("Berita: Positif", "green"))
    elif "bearish" in raw_sent or "negatif" in raw_sent:
        badges.append(("Berita: Kurang baik", "red"))
    else:
        badges.append(("Berita: Netral", "gray"))

    return badges


def render_sidebar_brand() -> None:
    """Render frameless 8-bit candlestick silhouette + Jersey 10 Equora Research brand lockup."""
    st.html(
        f"""
        <div class="equora-sidebar-brand">
          {pixel_icon_img("brand", size=28)}
          <div class="equora-sidebar-name">Equora Research</div>
        </div>
        """
    )


def render_card_header(
    title: str,
    icon_key: str | None = None,
    subtitle: str | None = None,
    highlight: str | None = None,
    highlight_tone: str = "orange",
) -> None:
    """Render Jersey 10 card title with optional semantic highlight phrase and frameless pixel silhouette."""
    sub_html = f'<p class="equora-card-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    tone = highlight_tone if highlight_tone in ("green", "red", "blue", "orange", "gray") else "orange"
    hl_html = f' <span class="equora-title-{tone}">{html.escape(highlight)}</span>' if highlight else ""
    title_html = f"{html.escape(title)}{hl_html}"
    if icon_key:
        st.html(
            f"""
            <div class="equora-card-head">
              <div class="equora-card-icon">{pixel_icon_img(icon_key, size=28)}</div>
              <div>
                <div class="equora-card-title">{title_html}</div>
                {sub_html}
              </div>
            </div>
            """
        )
    else:
        st.html(
            f"""
            <div class="equora-card-head-plain">
              <div class="equora-card-title">{title_html}</div>
              {sub_html}
            </div>
            """
        )


def render_stock_header(res: dict[str, Any], eyebrow: str, plain_subtitle: str) -> None:
    """Obscura 8-bit Hero Banner with macOS bar, pixel cloud, living Ticker-Bot & stacked zero-em-dash title."""
    inject_obscura_theme()

    ticker = res["ticker"]
    fund = res["fundamentals"]
    curr = fund["currency"]
    last_px = res["last_price"]
    feat_df = res["feat_df"]
    decision = res.get("decision", {})

    prev_close = float(feat_df["Close"].iloc[-2]) if len(feat_df) >= 2 else last_px
    chg_1d = (last_px / max(prev_close, 1e-6) - 1.0) * 100.0
    spark_hist = feat_df["Close"].tail(30).round(2).astype(float).tolist()

    v_col = str(decision.get("verdict_color", "blue"))
    mood = "bull" if v_col == "green" else ("bear" if v_col == "red" else "neutral")

    market_tag = "IDX" if fund["is_idx"] else "US / Global"
    safe_ticker = html.escape(str(ticker))
    safe_company = html.escape(str(fund["company_name"]))
    safe_eyebrow = html.escape(str(eyebrow))
    safe_subtitle = html.escape(str(plain_subtitle))
    safe_date = html.escape(res["last_date"].strftime("%d %b %Y"))
    safe_sector = html.escape(str(fund["sector"]))

    with st.container(border=True, key="card_stock_hero"):
        st.html(
            f"""
            <div class="equora-winbar">
              <div class="equora-dots">
                <span class="equora-dot" style="background:#FF5F56;"></span>
                <span class="equora-dot" style="background:#FFBD2E;"></span>
                <span class="equora-dot" style="background:#27C93F;"></span>
                <span class="equora-win-tag">{safe_ticker} &bull; {market_tag} &bull; {safe_sector} &bull; Update {safe_date}</span>
              </div>
              <div class="equora-cloud-drift">{_pixel_cloud_img(66)}</div>
            </div>
            """
        )

        left_col, right_col = st.columns([3.0, 1.25], vertical_alignment="center")
        with left_col:
            st.html(
                f"""
                <div class="equora-hero-row">
                  {_living_ticker_bot_img(mood)}
                  <div>
                    <div class="equora-ticker-line">
                      <span class="equora-ticker-pixel">{safe_ticker}</span>
                      <span class="equora-eyebrow">{safe_eyebrow}</span>
                    </div>
                    <div class="equora-display-h1">{safe_company}</div>
                    <p class="equora-sub">{safe_subtitle}</p>
                  </div>
                </div>
                """
            )
            with st.container(horizontal=True):
                for label, color in friendly_regime_badges(res):
                    st.badge(label, color=color)

        with right_col:
            with st.container(border=True, key="subcard_hero_price"):
                st.metric(
                    "Harga pasar terakhir",
                    format_currency(last_px, curr),
                    delta=f"{chg_1d:+.2f}%",
                    delta_description="hari ini",
                    chart_data=spark_hist if len(spark_hist) >= 2 else None,
                    chart_type="line",
                    border=False,
                )


def render_section_intro(
    eyebrow: str,
    title_main: str,
    title_accent: str,
    subtitle: str,
    centered: bool = False,
) -> None:
    """Obscura Jersey 10 editorial heading paired with calm Manrope subtitle."""
    align = "center" if centered else "left"
    margin_sub = "margin: 4px auto 0 auto; max-width: 680px;" if centered else "margin: 4px 0 0 0; max-width: 780px;"
    accent_html = f' <span class="equora-orange">{html.escape(title_accent)}</span>' if title_accent else ""
    st.html(
        f"""
        <div style="text-align:{align}; padding: 10px 4px 6px 4px;">
          <span class="equora-eyebrow">{html.escape(eyebrow)}</span>
          <div class="equora-section-h2">{html.escape(title_main)}{accent_html}</div>
          <p class="equora-sub" style="{margin_sub}">{html.escape(subtitle)}</p>
        </div>
        """
    )


def render_pixel_cloud_divider() -> None:
    """Off-center 8-bit pixel cloud divider sitting cleanly in sky negative space."""
    st.html(
        f"""
        <div class="equora-cloud-divider">
          <div class="equora-cloud-drift">{_pixel_cloud_img(70)}</div>
          <div class="equora-cloud-drift" style="animation-delay: -3.5s;">{_pixel_cloud_img(50)}</div>
        </div>
        """
    )


def render_obscura_footer() -> None:
    """Grounded Ember Crust (#6C3200) footer block with Jersey 10 brand & 8-bit pixel cloud."""
    st.html(
        f"""
        <div class="equora-footer">
          <div>
            <div class="equora-footer-brand">Equora Research</div>
            <p class="equora-footer-note">
              Data harga, laporan keuangan, dan berita ditarik otomatis dari Yahoo Finance serta Google News RSS.
              Dashboard ini dibuat untuk membantu belajar saham, rencana swing trading, dan persiapan lomba Equity Research,
              bukan saran investasi berlisensi. Selalu sesuaikan keputusan dengan profil risiko Anda.
            </p>
          </div>
          <div style="display:flex; align-items:center; gap:12px;">
            <span class="equora-footer-pill">Data Otomatis &bull; Bahasa Mudah Dipahami</span>
            {_pixel_cloud_img(54)}
          </div>
        </div>
        """
    )
