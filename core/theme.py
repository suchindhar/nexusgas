# ============================================
# core/theme.py
# Design system for NexusGas — "trading terminal" identity.
# Deep navy surface, cyan gas-flame accent, monospace data type.
# Kept in one place so the visual language stays consistent
# and can be re-skinned without touching page logic.
# ============================================
import streamlit as st

FONTS = "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap"

FONT_HTML = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="{FONTS}" rel="stylesheet">
"""

CSS = f"""
<style>
:root {{
--bg: #0A0F1C;
--surface: #10192E;
--surface-2: #16223C;
--border: #1E2C4A;
--text: #E7ECF5;
--text-muted: #8A9BC0;
--flame: #22D3EE;
--flame-dim: rgba(34, 211, 238, 0.16);
--amber: #FBBF24;
--amber-dim: rgba(251, 191, 36, 0.14);
--coral: #FB7185;
--coral-dim: rgba(251, 113, 133, 0.14);
--font-display: 'Space Grotesk', sans-serif;
--font-body: 'Inter', sans-serif;
--font-mono: 'JetBrains Mono', monospace;
}}

html, body, [class*="css"] {{
font-family: var(--font-body);
color: var(--text);
}}
.stApp {{
background:
radial-gradient(circle at 15% 0%, rgba(34,211,238,0.06) 0%, transparent 40%),
radial-gradient(circle at 85% 100%, rgba(251,191,36,0.05) 0%, transparent 40%),
var(--bg);
}}
.block-container {{
padding: 1.2rem 2.2rem 3rem 2.2rem;
max-width: 1240px;
}}
#MainMenu, footer, header {{ visibility: hidden; }}

h1, h2, h3 {{ font-family: var(--font-display); color: var(--text); }}
h1.ng-title {{
font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em;
margin-bottom: 0.15rem;
}}
p.ng-subtitle {{
color: var(--text-muted); font-size: 0.95rem; margin-top: 0; margin-bottom: 1.6rem;
}}
.ng-eyebrow {{
font-family: var(--font-mono); font-size: 0.72rem; letter-spacing: 0.12em;
color: var(--flame); text-transform: uppercase; margin-bottom: 4px;
}}

/* ---- Ticker tape: the signature element ---- */
.ng-ticker-wrap {{
overflow: hidden; white-space: nowrap; background: var(--surface);
border: 1px solid var(--border); border-radius: 10px;
padding: 10px 0; margin-bottom: 1.6rem;
mask-image: linear-gradient(90deg, transparent, #000 6%, #000 94%, transparent);
}}
.ng-ticker-track {{
display: inline-block; animation: ng-scroll 32s linear infinite;
}}
.ng-ticker-wrap:hover .ng-ticker-track {{ animation-play-state: paused; }}
@keyframes ng-scroll {{
from {{ transform: translateX(0); }}
to   {{ transform: translateX(-50%); }}
}}
.ng-tick {{
display: inline-flex; align-items: baseline; gap: 8px;
font-family: var(--font-mono); font-size: 0.85rem;
padding: 0 26px; color: var(--text-muted);
border-right: 1px solid var(--border);
}}
.ng-tick b {{ color: var(--text); font-weight: 600; }}
.ng-tick.up {{ color: #6ee7b7; }}
.ng-tick.down {{ color: var(--coral); }}

/* ---- Cards ---- */
.ng-card {{
background: var(--surface); border: 1px solid var(--border);
border-radius: 14px; padding: 22px 24px; margin-bottom: 14px;
transition: border-color 0.2s ease;
}}
.ng-card:hover {{ border-color: #2A3D63; }}
.ng-card.accent-flame {{ border-left: 3px solid var(--flame); }}
.ng-card.accent-amber {{ border-left: 3px solid var(--amber); }}
.ng-card.accent-coral {{ border-left: 3px solid var(--coral); }}

.ng-stat {{ font-family: var(--font-mono); font-size: 2.1rem; font-weight: 600; color: var(--text); line-height: 1.1; }}
.ng-stat-label {{ font-size: 0.78rem; color: var(--text-muted); margin-top: 6px; letter-spacing: 0.02em; }}
.ng-delta-up {{ color: #6ee7b7; font-family: var(--font-mono); font-size: 0.85rem; }}
.ng-delta-down {{ color: var(--coral); font-family: var(--font-mono); font-size: 0.85rem; }}

.ng-badge {{
display: inline-block; padding: 5px 14px; border-radius: 20px;
font-size: 0.78rem; font-weight: 600; font-family: var(--font-mono);
}}
.ng-badge-up {{ background: rgba(110,231,183,0.12); color: #6ee7b7; }}
.ng-badge-down {{ background: var(--coral-dim); color: var(--coral); }}
.ng-badge-flat {{ background: var(--amber-dim); color: var(--amber); }}

.ng-explain {{ color: var(--text-muted); font-size: 0.88rem; line-height: 1.65; }}

/* Streamlit widget overrides */
div[data-testid="stMetric"] {{
background: var(--surface); border: 1px solid var(--border);
border-radius: 12px; padding: 14px 18px;
}}
div[data-testid="stMetricValue"] {{ font-family: var(--font-mono); }}

div[data-testid="stButton"] > button, .stDownloadButton > button {{
background: var(--flame); color: #05161C; border: none;
border-radius: 8px; font-weight: 600; padding: 0.55rem 1.4rem;
}}
div[data-testid="stButton"] > button:hover {{ background: #67e3f5; }}

/* Segmented control nav */
div[data-testid="stSegmentedControl"] label {{ font-family: var(--font-body) !important; }}

hr {{ border-color: var(--border); }}
</style>
"""


def inject_theme():
    st.html(FONT_HTML)
    st.markdown(CSS, unsafe_allow_html=True)


def render_ticker(items: list[dict]):
    """items: [{'label': str, 'value': str, 'direction': 'up'|'down'|'flat'}, ...]
    Duplicated once so the CSS scroll loop is seamless."""
    def _tick(i):
        cls = i.get("direction", "flat")
        arrow = "▲" if cls == "up" else "▼" if cls == "down" else "•"
        return f'<span class="ng-tick {cls}">{i["label"]} <b>{i["value"]}</b> {arrow}</span>'

    row = "".join(_tick(i) for i in items)
    html = f"""
    <div class="ng-ticker-wrap">
        <div class="ng-ticker-track">{row}{row}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def card_open(accent: str = ""):
    cls = f"ng-card accent-{accent}" if accent else "ng-card"
    st.markdown(f'<div class="{cls}">', unsafe_allow_html=True)


def card_close():
    st.markdown("</div>", unsafe_allow_html=True)


def stat_block(label: str, value: str, delta: str = None, delta_dir: str = "up"):
    delta_html = ""
    if delta is not None:
        cls = "ng-delta-up" if delta_dir == "up" else "ng-delta-down"
        delta_html = f'<div class="{cls}">{delta}</div>'
    st.markdown(
        f"""
        <div class="ng-stat">{value}</div>
        <div class="ng-stat-label">{label}</div>
        {delta_html}
        """,
        unsafe_allow_html=True,
    )