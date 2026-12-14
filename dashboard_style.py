"""Reusable AstroShield/Kombai theme and chart styling."""

PALETTE = {
    "void": "#000022", "abyss": "#01082B", "hull": "#001242",
    "hull-lit": "#001A57", "ink": "#F3F5F9", "ink-2": "#A9B6CE",
    "ink-3": "#7C89A8", "hairline": "#16264F", "hairline-strong": "#2B3C68",
    "cyan": "#00D1DA", "violet": "#9754ED", "sapphire": "#4E86FF",
    "amber": "#E8B04B", "ember": "#FF6A5E", "on-accent": "#04101C",
}

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Hanken+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--void:#000022;--abyss:#01082B;--hull:#001242;--hull-lit:#001A57;--ink:#F3F5F9;--ink-2:#A9B6CE;--ink-3:#7C89A8;--hairline:#16264F;--hairline-strong:#2B3C68;--line:rgba(122,158,255,.14);--line2:rgba(122,158,255,.26);--cyan:#00D1DA;--violet:#9754ED;--sapphire:#4E86FF;--amber:#E8B04B;--ember:#FF6A5E;--on-accent:#04101C;--space-xs:4px;--space-sm:8px;--space-md:12px;--space-lg:16px;--space-xl:24px;--space-xxl:32px;--space-xxxl:48px;--radius-control:4px;--radius-panel:8px;--radius-kpi:10px}
html,body,[class*="css"]{font-family:'Hanken Grotesk',system-ui,sans-serif}
.stApp{background-color:var(--void);background-image:radial-gradient(760px 320px at 78% -4%,rgba(0,209,218,.12),transparent 72%),radial-gradient(560px 300px at 22% -8%,rgba(151,84,237,.13),transparent 74%),radial-gradient(1px 1px at 42px 88px,rgba(214,232,255,.40),transparent),radial-gradient(1px 1px at 168px 214px,rgba(214,232,255,.25),transparent),radial-gradient(1px 1px at 286px 42px,rgba(214,232,255,.35),transparent);background-size:auto,auto,900px 720px,900px 720px,900px 720px;background-repeat:no-repeat,no-repeat,repeat,repeat,repeat;color:var(--ink)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbar"]{right:1rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#01082B 0%,#000022 100%);border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:var(--ink-2)}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.48rem .62rem;border-radius:4px;transition:background-color 150ms cubic-bezier(.2,0,0,1)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#001242;color:var(--ink)}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#001242;color:var(--ink)}
[data-testid="stVerticalBlockBorderWrapper"]>div{background:linear-gradient(180deg,rgba(0,26,87,.82),rgba(0,18,66,.92));border:1px solid var(--line);border-radius:8px;box-shadow:inset 0 1px 0 rgba(243,245,249,.035)}
h1,h2,h3{font-family:'Fraunces',Georgia,serif!important;color:var(--ink)!important;letter-spacing:-.01em}
h1{font-size:2.15rem!important;font-weight:600!important}
h2{font-size:1.55rem!important;font-weight:600!important}
h3{font-family:'Hanken Grotesk',sans-serif!important;font-size:1rem!important;font-weight:600!important}
p,li,.stMarkdown{color:var(--ink-2)}
[data-testid="stMetricValue"]{font-family:'Fraunces',Georgia,serif;color:var(--cyan);text-shadow:0 0 24px rgba(0,209,218,.18)}
[data-testid="stMetricLabel"]{color:var(--ink-3);font-size:.72rem;text-transform:uppercase;letter-spacing:.08em}
:is(.stButton button,.stFormSubmitButton button,[data-testid="stButton"] button,[data-testid="stFormSubmitButton"] button,button[data-testid="baseButton-primary"],button[data-testid="baseButton-secondary"]){color:#06102B!important;font-weight:700!important;opacity:1!important;text-shadow:none!important}
:is(.stButton button,.stFormSubmitButton button,[data-testid="stButton"] button,[data-testid="stFormSubmitButton"] button,button[data-testid="baseButton-primary"],button[data-testid="baseButton-secondary"]) *{color:#06102B!important;font-weight:700!important;opacity:1!important;text-shadow:none!important}
:is(button[kind="primary"],button[data-testid="baseButton-primary"]){background:var(--cyan)!important;border:1px solid var(--cyan)!important;border-radius:4px}
:is(button[kind="primary"],button[data-testid="baseButton-primary"]):hover{background:#35e3e8!important;border-color:#35e3e8!important}
:is(button[kind="primary"],button[data-testid="baseButton-primary"]):active{background:#72D7DC!important;border-color:#72D7DC!important}
:is(button[kind="secondary"],button[data-testid="baseButton-secondary"]){background:var(--sapphire)!important;border:1px solid var(--sapphire)!important;border-radius:4px}
:is(button[kind="secondary"],button[data-testid="baseButton-secondary"]):hover{background:#6B9AFF!important;border-color:#6B9AFF!important}
:is(button[kind="secondary"],button[data-testid="baseButton-secondary"]):active{background:#7AA5FF!important;border-color:#7AA5FF!important}
:is(button[kind="primary"],button[kind="secondary"],button[data-testid="baseButton-primary"],button[data-testid="baseButton-secondary"]):focus-visible{outline:2px solid var(--ink);outline-offset:2px}
:is(button[kind="primary"],button[data-testid="baseButton-primary"]):disabled{background:#72D7DC!important;border-color:#72D7DC!important;cursor:not-allowed}
:is(button[kind="secondary"],button[data-testid="baseButton-secondary"]):disabled{background:#A5C0F1!important;border-color:#A5C0F1!important;cursor:not-allowed}
input:not([type="checkbox"]):not([type="radio"]),textarea,[data-baseweb="select"]>div{background:var(--abyss)!important;border-color:var(--line2)!important;border-radius:4px!important;color:var(--ink)!important}
input:not([type="checkbox"]):not([type="radio"])::placeholder,textarea::placeholder{color:var(--ink-3)!important;opacity:1}
input:not([type="checkbox"]):not([type="radio"]):disabled,textarea:disabled,[data-baseweb="select"]>div[aria-disabled="true"]{background:var(--hull)!important;border-color:var(--hairline)!important;color:var(--ink-2)!important;opacity:1}
input:not([type="checkbox"]):not([type="radio"]):focus-visible,textarea:focus-visible,[data-baseweb="select"]>div:focus-within{outline:2px solid var(--sapphire);outline-offset:1px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px;overflow:hidden}
[data-testid="stProgressBar"]>div>div{background:var(--cyan)}
.eyebrow{font-family:'Hanken Grotesk',sans-serif;color:var(--cyan);font-size:.68rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;margin-bottom:.35rem}
.page-subtitle{color:var(--ink-2);font-size:.94rem;margin-top:-.7rem;margin-bottom:1.25rem;max-width:900px}
.panel-title{font-size:.72rem;color:var(--ink-3);text-transform:uppercase;letter-spacing:.12em;font-weight:700;margin:0 0 .7rem}
.mono{font-family:'JetBrains Mono',monospace;color:var(--ink);font-size:.86rem}
.status-ok{color:var(--cyan)}.status-partial{color:var(--amber)}.status-error{color:var(--ember)}
.state-well{border:1px dashed var(--line2);border-radius:8px;background:rgba(1,8,43,.55);padding:1rem 1.1rem;color:var(--ink-2)}
.state-well.warn{border-color:rgba(232,176,75,.45)}.state-well.error{border-color:rgba(255,106,94,.5)}
.cm-grid{display:grid;grid-template-columns:1.15fr 1fr 1fr;gap:5px;align-items:stretch;font-size:.75rem;text-align:center}
.cm-head,.cm-rowhead{color:var(--ink-3);padding:.55rem .35rem;font-size:.67rem}
.cm-cell{border:1px solid var(--line);border-radius:3px;background:#01082B;padding:.65rem .25rem;color:var(--ink);font:500 .88rem 'JetBrains Mono',monospace}
.cm-cell.fn{background:rgba(232,176,75,.12);border-color:rgba(232,176,75,.42);color:#F0C877}
.cm-cell.tp{background:rgba(151,84,237,.2);border-color:rgba(151,84,237,.55);color:#D8C2FA}
.footer{border-top:1px solid var(--line);margin-top:2rem;padding:1rem 0 .5rem;color:var(--ink-3);font:500 .68rem 'JetBrains Mono',monospace;letter-spacing:.08em}
div[data-testid="stCaptionContainer"] p{color:var(--ink-3)}
@media(max-width:768px){h1{font-size:1.8rem!important}.block-container{padding-left:1rem;padding-right:1rem}}
"""


def apply_theme(st) -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def plotly_layout(title: str | None = None) -> dict:
    return {
        "title": {"text": title, "font": {"family": "Fraunces", "size": 17, "color": PALETTE["ink"]}} if title else None,
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": PALETTE["abyss"],
        "font": {"family": "Hanken Grotesk", "color": PALETTE["ink-2"], "size": 12},
        "margin": {"l": 36, "r": 22, "t": 48 if title else 20, "b": 38},
        "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"color": PALETTE["ink-2"]}},
        "xaxis": {"gridcolor": "rgba(122,158,255,.12)", "zerolinecolor": "rgba(122,158,255,.22)"},
        "yaxis": {"gridcolor": "rgba(122,158,255,.12)", "zerolinecolor": "rgba(122,158,255,.22)"},
    }
