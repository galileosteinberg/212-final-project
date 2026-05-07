"""
Shared theme + small UI helpers used by the dashboard.

The palette is loosely modeled on NYT Upshot pieces (deeper, slightly desaturated
red/blue, warm cream background, generous serif headlines) and Connect 2 Congress
(party colors + a "highlight" green for filter+highlight queries).
"""

# ── Palette ──────────────────────────────────────────────────────────
DEM_BLUE        = "#3A6CA8"
DEM_BLUE_LIGHT  = "#A8C2DD"
REP_RED         = "#B43D3D"
REP_RED_LIGHT   = "#E0B0B0"
IND_YELLOW      = "#D6A33A"
NEUTRAL_TAN     = "#C8B68A"
HIGHLIGHT_GREEN = "#3A8A4F"

BG_COLOR        = "#FAF7F2"
CARD_BG         = "#FFFFFF"
RULE_COLOR      = "#E0DBD2"
TEXT_PRIMARY    = "#1F1F1F"
TEXT_SECONDARY  = "#666660"

PARTY_COLOR = {"R": REP_RED, "D": DEM_BLUE, "I": IND_YELLOW}
PARTY_LABEL = {"R": "Republican", "D": "Democrat", "I": "Independent"}


def party_badge(party: str) -> str:
    color = PARTY_COLOR.get(party, "#888")
    label = PARTY_LABEL.get(party, party)
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:3px;'
        f'background-color:{color};color:white;font-weight:600;font-size:0.85em;'
        f'letter-spacing:0.5px">{label}</span>'
    )


def party_color(party: str) -> str:
    return PARTY_COLOR.get(party, "#888")


# ── Streamlit-injected CSS ───────────────────────────────────────────
GLOBAL_CSS = f"""
<style>
    .stApp {{
        background-color: {BG_COLOR};
    }}
    /* Headlines — Upshot uses a serif for titles */
    h1, h2, h3 {{
        font-family: Georgia, "Times New Roman", serif;
        color: {TEXT_PRIMARY};
        letter-spacing: -0.3px;
    }}
    h1 {{ font-weight: 700; }}
    h2, h3 {{ font-weight: 600; }}
    /* Body */
    p, span, label, .stMarkdown, .stCaption {{ color: {TEXT_PRIMARY}; }}
    [data-testid="stCaptionContainer"] {{ color: {TEXT_SECONDARY}; }}
    /* Metric values are typeset as serif numerals */
    [data-testid="stMetricValue"] {{
        font-family: Georgia, "Times New Roman", serif;
        font-weight: 600;
    }}
    [data-testid="stMetricLabel"] {{
        text-transform: uppercase;
        letter-spacing: 0.6px;
        font-size: 0.72em !important;
        color: {TEXT_SECONDARY} !important;
    }}
    /* Cards / panels */
    .panel {{
        background: {CARD_BG};
        border: 1px solid {RULE_COLOR};
        border-radius: 4px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }}
    /* Hairline divider */
    .rule {{ border-top: 1px solid {RULE_COLOR}; margin: 1.4rem 0; }}
    .thin-rule {{ border-top: 1px solid {RULE_COLOR}; margin: 0.6rem 0; }}
    /* Eyebrow / kicker text */
    .kicker {{
        font-family: Inter, "Helvetica Neue", sans-serif;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-size: 0.72rem;
        color: {TEXT_SECONDARY};
        font-weight: 600;
    }}
    /* Tighter tabs */
    button[data-baseweb="tab"] {{
        font-family: Georgia, serif;
        font-weight: 600;
    }}
    /* Compact dataframe rows */
    [data-testid="stDataFrame"] td, [data-testid="stDataFrame"] th {{
        font-size: 0.86rem !important;
    }}
</style>
"""


# ── Plotly layout defaults ───────────────────────────────────────────
def upshot_layout(title: str | None = None, subtitle: str | None = None,
                  height: int = 360) -> dict:
    """Plotly layout dict matching the dashboard's Upshot-inspired styling."""
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=60 if title else 20, b=40),
        height=height,
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=TEXT_PRIMARY),
        xaxis=dict(gridcolor=RULE_COLOR, zerolinecolor=RULE_COLOR),
        yaxis=dict(gridcolor=RULE_COLOR, zerolinecolor=RULE_COLOR),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=""),
    )
    if title:
        layout["title"] = dict(
            text=f"<b>{title}</b>" + (f"<br><span style='font-size:0.78em;color:{TEXT_SECONDARY};font-family:Inter,sans-serif;font-weight:400'>{subtitle}</span>" if subtitle else ""),
            font=dict(family="Georgia, serif", size=15, color=TEXT_PRIMARY),
            x=0, xanchor="left",
        )
    return layout
