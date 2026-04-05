"""
CredLens Pro v4 — Credit Risk Intelligence Dashboard
★ No ML models — pure analytics
★ Ultra-colorful neon-on-dark theme
★ Glassmorphism · gradient cards · animated charts
★ 7 sections: Overview · Deep Analytics · Aggregations
             Correlation · Risk Predictor · Footprint · Chatbot
"""

import os, warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
CAT_COLS = ["person_home_ownership","loan_intent","loan_grade","cb_person_default_on_file"]
LABEL_MAPS = {
    "person_home_ownership":     ["MORTGAGE","OTHER","OWN","RENT"],
    "loan_intent":               ["DEBTCONSOLIDATION","EDUCATION","HOMEIMPROVEMENT",
                                   "MEDICAL","PERSONAL","VENTURE"],
    "loan_grade":                ["A","B","C","D","E","F","G"],
    "cb_person_default_on_file": ["N","Y"],
}
NUMERIC_FEATS = [
    "person_age","person_income","person_emp_length",
    "loan_amnt","loan_int_rate","loan_percent_income","cb_person_cred_hist_length",
]
LOG_FILE = "prediction_log.csv"
LOG_COLS = [
    "timestamp","institution","person_age","person_income",
    "person_home_ownership","person_emp_length","loan_intent",
    "loan_grade","loan_amnt","loan_int_rate","loan_percent_income",
    "cb_person_default_on_file","cb_person_cred_hist_length","risk_score","predicted_risk",
]

# ── Vibrant neon palette ─────────────────────────────────────────────────────
C_CYAN    = "#00F5FF"
C_MAGENTA = "#FF2D78"
C_LIME    = "#39FF14"
C_GOLD    = "#FFD700"
C_ORANGE  = "#FF6B35"
C_PURPLE  = "#BF5FFF"
C_PINK    = "#FF69B4"
C_TEAL    = "#00E5CC"
C_BLUE    = "#4D9FFF"
C_RED     = "#FF4455"
C_GREEN   = "#00E676"
C_AMBER   = "#FFAB40"

NEON_SEQ   = [C_CYAN, C_MAGENTA, C_LIME, C_GOLD, C_PURPLE, C_ORANGE, C_PINK, C_TEAL]
GRADE_CLR  = {"A":C_LIME,"B":C_TEAL,"C":C_GOLD,"D":C_AMBER,"E":C_ORANGE,"F":C_MAGENTA,"G":C_PURPLE}
INTENT_CLR = [C_CYAN, C_MAGENTA, C_LIME, C_GOLD, C_PURPLE, C_TEAL]

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CredLens Pro · Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — Neon-on-dark, glassmorphism, vivid gradients
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=Space+Mono:wght@400;700&display=swap');

:root{
  --bg:#06080F;
  --card:rgba(255,255,255,0.045);
  --border:rgba(255,255,255,0.08);
  --text:#E4EDF8;
  --muted:#556678;
}

html,body,[class*="css"],.stApp{
  background:var(--bg) !important;
  color:var(--text) !important;
  font-family:'Outfit',sans-serif !important;
}

/* layered cosmic background */
.stApp{
  background:
    radial-gradient(ellipse 60% 35% at 10%  5%,  rgba(0,245,255,0.06)  0%,transparent 55%),
    radial-gradient(ellipse 50% 30% at 90% 10%,  rgba(255,45,120,0.06)  0%,transparent 55%),
    radial-gradient(ellipse 45% 35% at 80% 95%,  rgba(191,95,255,0.06)  0%,transparent 55%),
    radial-gradient(ellipse 40% 30% at 20% 90%,  rgba(57,255,20,0.04)   0%,transparent 55%),
    radial-gradient(ellipse 30% 30% at 50% 50%,  rgba(255,215,0,0.03)   0%,transparent 60%),
    #06080F !important;
}

.block-container{
  max-width:1580px !important;
  padding:0.9rem 2rem 3rem !important;
}

/* ═══ SIDEBAR ═══════════════════════════════════════════════════════════════ */
section[data-testid="stSidebar"]{
  background:linear-gradient(175deg,#03050C 0%,#05080F 50%,#030609 100%) !important;
  border-right:1px solid rgba(0,245,255,0.12) !important;
  box-shadow:6px 0 48px rgba(0,0,0,0.8) !important;
}
section[data-testid="stSidebar"] *{color:#A8C0D8 !important;}
section[data-testid="stSidebar"] .stRadio label{
  font-size:0.89rem !important; font-weight:500 !important;
  padding:0.38rem 0.7rem !important; border-radius:10px !important;
  transition:all 0.2s !important; margin-bottom:2px !important;
}
section[data-testid="stSidebar"] .stRadio label:hover{
  background:rgba(0,245,255,0.08) !important; color:#00F5FF !important;
}

/* ═══ PAGE BANNER ════════════════════════════════════════════════════════════ */
.pg-banner{
  border-radius:22px; padding:1.6rem 2rem 1.5rem;
  margin-bottom:1.5rem; position:relative; overflow:hidden;
}
.pg-banner::before{
  content:''; position:absolute; inset:0; border-radius:22px;
  background:inherit; z-index:0;
}
.pg-banner-inner{position:relative;z-index:1;}
.pg-title{font-size:1.85rem;font-weight:800;color:#FFF;letter-spacing:-0.025em;margin:0 0 0.2rem;}
.pg-sub{font-size:0.88rem;color:rgba(255,255,255,0.55);margin:0;}

/* ═══ KPI CARDS ══════════════════════════════════════════════════════════════ */
.kpi{
  border-radius:20px;
  padding:1.2rem 1.25rem 1.1rem;
  position:relative; overflow:hidden;
  border:1px solid rgba(255,255,255,0.07);
  transition:transform .22s ease, box-shadow .22s ease;
  backdrop-filter:blur(14px);
}
.kpi:hover{transform:translateY(-5px);}
.kpi-shine{
  position:absolute; top:-40px; right:-40px;
  width:110px; height:110px; border-radius:50%;
  pointer-events:none;
}
.kpi-icon{font-size:1.55rem;margin-bottom:0.5rem;display:block;}
.kpi-lbl{
  font-size:0.6rem;font-weight:700;letter-spacing:0.18em;
  text-transform:uppercase;margin-bottom:0.5rem;opacity:0.65;
}
.kpi-val{
  font-size:1.95rem;font-weight:800;line-height:1.05;
  letter-spacing:-0.03em;font-family:'Space Mono',monospace;
}
.kpi-sub{font-size:0.74rem;margin-top:0.3rem;opacity:0.55;font-weight:500;}

/* ═══ SECTION LABEL ══════════════════════════════════════════════════════════ */
.sec{
  font-size:0.62rem;font-weight:700;letter-spacing:0.2em;text-transform:uppercase;
  padding-bottom:0.45rem;margin-bottom:0.95rem;
  border-bottom:1px solid;
}

/* ═══ INSIGHT BOX ════════════════════════════════════════════════════════════ */
.ib{border-radius:16px;padding:1.1rem 1.4rem;margin:0.8rem 0 1.2rem;border-left:3px solid;}
.ib-title{font-size:0.67rem;font-weight:700;letter-spacing:0.14em;text-transform:uppercase;margin-bottom:0.5rem;}
.ib ul{margin:0 0 0 1rem;padding:0;}
.ib li{font-size:0.875rem;margin:0.32rem 0;line-height:1.55;}

/* ═══ TABS ═══════════════════════════════════════════════════════════════════ */
[data-testid="stTabs"] button{
  font-size:0.86rem !important;font-weight:600 !important;
  color:#556678 !important;padding:0.58rem 1.05rem !important;
  border-radius:8px 8px 0 0 !important;transition:all .18s !important;
}
[data-testid="stTabs"] button:hover{color:#E4EDF8 !important;background:rgba(255,255,255,0.03) !important;}
[data-testid="stTabs"] button[aria-selected="true"]{
  color:#00F5FF !important;background:rgba(0,245,255,0.06) !important;
  border-bottom:2px solid #00F5FF !important;
}

/* ═══ INPUTS ═════════════════════════════════════════════════════════════════ */
label,
[data-testid="stSelectbox"] label,[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,[data-testid="stSlider"] label,
[data-testid="stRadio"]>label,[data-testid="stMultiSelect"] label{
  font-size:0.87rem !important;font-weight:600 !important;
  color:#9AB0C8 !important;letter-spacing:0.01em !important;
}
input,select,textarea{
  background:rgba(255,255,255,0.05) !important;
  border:1px solid rgba(255,255,255,0.1) !important;
  color:#E4EDF8 !important;border-radius:10px !important;
  font-size:0.92rem !important;
}
input:focus,select:focus{
  border-color:rgba(0,245,255,0.4) !important;
  box-shadow:0 0 0 2px rgba(0,245,255,0.1) !important;
}

/* ═══ BUTTONS ════════════════════════════════════════════════════════════════ */
[data-testid="stFormSubmitButton"] button,.stButton button{
  font-size:0.93rem !important;font-weight:800 !important;
  border-radius:12px !important;padding:0.72rem 2rem !important;
  background:linear-gradient(135deg,#00F5FF,#BF5FFF) !important;
  color:#06080F !important;border:none !important;
  box-shadow:0 8px 28px rgba(0,245,255,0.28) !important;
  letter-spacing:0.03em !important;transition:all .2s !important;
}
[data-testid="stFormSubmitButton"] button:hover,.stButton button:hover{
  transform:translateY(-2px) !important;
  box-shadow:0 14px 36px rgba(0,245,255,0.38) !important;
}

/* ═══ DATAFRAME ══════════════════════════════════════════════════════════════ */
[data-testid="stDataFrame"]{border-radius:14px !important;overflow:hidden !important;}
[data-testid="stDataFrame"] th{
  font-size:0.78rem !important;font-weight:700 !important;
  background:rgba(0,245,255,0.07) !important;color:#00F5FF !important;
  text-transform:uppercase !important;letter-spacing:0.08em !important;
}
[data-testid="stDataFrame"] td{color:#A8C0D8 !important;}

/* ═══ EXPANDER ═══════════════════════════════════════════════════════════════ */
[data-testid="stExpander"]{
  background:rgba(255,255,255,0.025) !important;
  border:1px solid rgba(255,255,255,0.07) !important;
  border-radius:16px !important;
}
[data-testid="stExpander"] summary{
  font-size:0.93rem !important;font-weight:600 !important;color:#9AB0C8 !important;
}

/* ═══ ALERTS ═════════════════════════════════════════════════════════════════ */
[data-testid="stAlert"]{border-radius:14px !important;}
[data-testid="stAlert"] p,[data-testid="stAlert"] div{
  font-size:0.9rem !important;color:#A8C0D8 !important;
}

/* ═══ CHAT ═══════════════════════════════════════════════════════════════════ */
[data-testid="stChatMessage"]{
  background:rgba(255,255,255,0.035) !important;
  border:1px solid rgba(255,255,255,0.065) !important;
  border-radius:16px !important;margin-bottom:0.6rem !important;
}
[data-testid="stChatInputContainer"]{
  background:rgba(255,255,255,0.04) !important;
  border:1px solid rgba(0,245,255,0.18) !important;
  border-radius:14px !important;
}

/* ═══ MULTISELECT TAGS ═══════════════════════════════════════════════════════ */
[data-testid="stMultiSelect"] span[data-baseweb="tag"]{
  background:rgba(0,245,255,0.13) !important;color:#00F5FF !important;
  border:1px solid rgba(0,245,255,0.22) !important;
  font-size:0.8rem !important;border-radius:999px !important;
}

/* ═══ DOWNLOAD BUTTON ════════════════════════════════════════════════════════ */
[data-testid="stDownloadButton"] button{
  background:rgba(255,255,255,0.06) !important;
  color:#9AB0C8 !important;
  border:1px solid rgba(255,255,255,0.1) !important;
  box-shadow:none !important;
}
[data-testid="stDownloadButton"] button:hover{
  background:rgba(0,245,255,0.1) !important;
  border-color:rgba(0,245,255,0.3) !important;
  color:#00F5FF !important;transform:translateY(-1px) !important;
}

/* ═══ DIVIDER ════════════════════════════════════════════════════════════════ */
hr{border-color:rgba(255,255,255,0.06) !important;margin:1.2rem 0 !important;}

/* ═══ SCROLLBAR ══════════════════════════════════════════════════════════════ */
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:rgba(0,245,255,0.22);border-radius:3px;}
::-webkit-scrollbar-thumb:hover{background:rgba(0,245,255,0.4);}

/* ═══ CAPTION ════════════════════════════════════════════════════════════════ */
[data-testid="stCaptionContainer"],.stCaption{
  font-size:0.83rem !important;color:#556678 !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────
def kpi(label, value, sub="", color=C_CYAN, icon=""):
    glow = color + "22"
    text_color = "#06080F" if color in [C_LIME, C_GOLD, C_AMBER] else "#FFFFFF"
    bg = f"linear-gradient(145deg, {color}18 0%, {color}08 100%)"
    st.markdown(f"""
    <div class="kpi" style="background:{bg};border-top:2px solid {color};
         box-shadow:0 8px 32px {glow},inset 0 1px 0 rgba(255,255,255,0.05);">
      <div class="kpi-shine" style="background:radial-gradient(circle,{color}22 0%,transparent 70%);"></div>
      {"<span class='kpi-icon'>"+icon+"</span>" if icon else ""}
      <div class="kpi-lbl" style="color:{color};">{label}</div>
      <div class="kpi-val" style="color:{color};">{value}</div>
      <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


def sec(text, color=C_CYAN):
    st.markdown(f'<p class="sec" style="color:{color};border-color:{color}44;">{text}</p>',
                unsafe_allow_html=True)


def page_banner(title, subtitle, gradient, emoji=""):
    st.markdown(f"""
    <div class="pg-banner" style="background:{gradient};
         box-shadow:0 4px 40px rgba(0,0,0,0.5);">
      <div class="pg-banner-inner" style="display:flex;align-items:center;gap:1rem;">
        {"<span style='font-size:2.2rem;filter:drop-shadow(0 0 10px rgba(255,255,255,0.3));'>"+emoji+"</span>" if emoji else ""}
        <div>
          <div class="pg-title">{title}</div>
          <p class="pg-sub">{subtitle}</p>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)


def insight_box(title, bullets, bg, border, title_color):
    items = "".join(f"<li>{b}</li>" for b in bullets)
    st.markdown(f"""
    <div class="ib" style="background:{bg};border-color:{border};">
      <div class="ib-title" style="color:{title_color};">{title}</div>
      <ul style="color:#BFD0E4;">{items}</ul>
    </div>""", unsafe_allow_html=True)


def chart_theme(h=400):
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.018)",
        font=dict(family="Outfit,sans-serif", size=12, color="#9AB0C8"),
        margin=dict(t=50, b=46, l=18, r=18),
        legend=dict(font=dict(size=11,color="#9AB0C8"), bgcolor="rgba(0,0,0,0)"),
        height=h,
    )


AX = dict(
    gridcolor="rgba(255,255,255,0.045)",
    linecolor="rgba(255,255,255,0.07)",
    tickfont=dict(size=10, color="#556678"),
    title_font=dict(size=11, color="#9AB0C8"),
    showgrid=True, zeroline=False,
)


def ax(fig, xt="", yt="", xr=None, yr=None):
    xu = dict(**AX, title=xt); yu = dict(**AX, title=yt)
    if xr: xu["range"] = xr
    if yr: yu["range"] = yr
    fig.update_xaxes(**xu); fig.update_yaxes(**yu)
    return fig


def load_log():
    if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
        try: return pd.read_csv(LOG_FILE)
        except: pass
    return pd.DataFrame(columns=LOG_COLS)


def append_log(rec):
    d = load_log()
    d = pd.concat([d, pd.DataFrame([rec])], ignore_index=True)
    d.to_csv(LOG_FILE, index=False)


def risk_score_simple(row):
    """Heuristic 0-100 risk score — no ML."""
    score = 0
    score += min(row["loan_int_rate"] * 2.2, 30)
    score += min(row["loan_percent_income"] * 55, 25)
    grade_penalty = {"A":0,"B":4,"C":9,"D":15,"E":22,"F":28,"G":35}
    score += grade_penalty.get(row["loan_grade"], 15)
    if row["cb_person_default_on_file"] == "Y": score += 18
    score -= min(row["cb_person_cred_hist_length"] * 0.5, 8)
    score -= min(row["person_emp_length"] * 0.4, 6)
    return round(min(max(score, 0), 100), 1)


# ─────────────────────────────────────────────────────────────────────────────
# CHATBOT
# ─────────────────────────────────────────────────────────────────────────────
def build_system(df, log_df):
    tot = len(df); defs = int(df["loan_status"].sum()); dr = defs/tot*100
    gs = df.groupby("loan_grade",observed=True)["loan_status"].mean().mul(100).round(2).to_dict()
    ins = df.groupby("loan_intent",observed=True)["loan_status"].mean().mul(100).round(2).to_dict()
    li = f"Footprint DB: {len(log_df)} records." if not log_df.empty else "Footprint DB: empty."
    return f"""You are CredLens AI — a concise credit-risk analytics assistant.

DATASET: {tot:,} borrowers · {defs:,} defaults · {dr:.2f}% default rate
Avg loan: ${df['loan_amnt'].mean():,.0f} · Avg rate: {df['loan_int_rate'].mean():.2f}%
Grade default rates: {gs}
Intent default rates: {ins}
{li}

Rules: Be concise and factual. No financial advice. Use data above only.
Format with bold numbers and bullet points where helpful."""


def chatbot_reply(q, df, log_df):
    try:
        import anthropic
        msgs = [{"role":m["role"],"content":m["content"]}
                for m in st.session_state.get("chat_history",[])[1:]]
        msgs.append({"role":"user","content":q})
        r = anthropic.Anthropic().messages.create(
            model="claude-sonnet-4-5", max_tokens=500,
            system=build_system(df, log_df), messages=msgs)
        return r.content[0].text
    except:
        return fallback_reply(q, df, log_df)


def fallback_reply(q, df, log_df):
    ql = q.lower()
    tot=len(df); defs=int(df["loan_status"].sum()); dr=defs/tot*100
    if any(k in ql for k in ["overview","summary","how many","total","portfolio"]):
        return (f"**Portfolio Overview**\n\n- Borrowers: **{tot:,}**\n"
                f"- Defaults: **{defs:,}** ({dr:.2f}%)\n"
                f"- Avg loan: **${df['loan_amnt'].mean():,.0f}** · Avg rate: **{df['loan_int_rate'].mean():.2f}%**")
    if "grade" in ql and "risk" in ql or "riskiest grade" in ql:
        gs=df.groupby("loan_grade",observed=True)["loan_status"].mean().mul(100).sort_values(ascending=False)
        return f"Riskiest grade: **{gs.index[0]}** at **{gs.iloc[0]:.2f}%** default rate."
    if "intent" in ql or "purpose" in ql:
        ins=df.groupby("loan_intent",observed=True)["loan_status"].mean().mul(100).sort_values(ascending=False)
        lines="\n".join(f"- {i}: **{r:.2f}%**" for i,r in ins.items())
        return f"**Default Rate by Intent**\n\n{lines}"
    if "footprint" in ql or "record" in ql or "database" in ql:
        if log_df.empty: return "Footprint Database is empty — run the Risk Scorer first."
        hi=int(log_df["predicted_risk"].eq("HIGH").sum()) if "predicted_risk" in log_df.columns else 0
        return f"Footprint DB: **{len(log_df):,}** records · **{hi}** high-risk · **{len(log_df)-hi}** low-risk."
    if "reduce" in ql or "improve" in ql:
        return ("**Risk Reduction Tips**\n\n- Lower loan-to-income ratio\n"
                "- Build longer credit history\n- Avoid prior defaults\n"
                "- Apply for grade A–C loans\n- Longer employment history helps.")
    return ("I can help with: **portfolio summary**, **grade/intent risk**, **footprint records**.\n\n"
            "Try: *'What is the default rate?'* or *'Which grade is riskiest?'*")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.5rem 0 0.8rem;'>
      <div style='font-size:2.8rem;
           filter:drop-shadow(0 0 16px rgba(0,245,255,0.5))
                  drop-shadow(0 0 32px rgba(191,95,255,0.3));'>🏦</div>
      <div style='font-size:1.3rem;font-weight:800;color:#FFFFFF;
           letter-spacing:-0.01em;margin-top:0.5rem;
           background:linear-gradient(90deg,#00F5FF,#BF5FFF);
           -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
        CredLens Pro
      </div>
      <div style='font-size:0.65rem;margin-top:0.25rem;font-weight:700;
           letter-spacing:0.22em;text-transform:uppercase;
           background:linear-gradient(90deg,#FFD700,#FF6B35);
           -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
        Risk Intelligence v4
      </div>
    </div>""", unsafe_allow_html=True)

    st.divider()
    uploaded = st.file_uploader("📂  Upload CSV", type=["csv"])
    st.divider()

    st.markdown("""<p style='font-size:0.62rem;font-weight:700;letter-spacing:0.2em;
    color:#00F5FF;text-transform:uppercase;margin-bottom:0.5rem;'>Navigation</p>""",
    unsafe_allow_html=True)

    NAV = ["📊  Overview","🔍  Deep Analytics","📈  Aggregations",
           "🔗  Correlation","🎯  Risk Scorer","🗄️  Footprint","💬  Chatbot"]
    nav = st.radio("", NAV, label_visibility="collapsed")

    st.divider()
    st.markdown("""
    <div style='background:linear-gradient(135deg,rgba(0,245,255,0.07),rgba(191,95,255,0.07));
         border:1px solid rgba(0,245,255,0.14);border-radius:14px;
         padding:0.85rem 1rem;text-align:center;'>
      <div style='font-size:0.6rem;color:#00F5FF;font-weight:700;
           letter-spacing:0.16em;text-transform:uppercase;margin-bottom:0.5rem;'>
        Analytics Mode
      </div>
      <div style='font-size:0.82rem;color:#9AB0C8;line-height:1.9;'>
        Pure Analytics<br>
        <span style='color:#00E676;font-weight:700;'>● No ML Required</span><br>
        <span style='font-size:0.68rem;opacity:0.45;'>v4.0 · CredLens Pro</span>
      </div>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="🔄 Loading data…")
def load_raw(src):
    if src is None:
        for p in ["credit_risk_Modelling.csv","credit_risk_modelling_dataset.csv",
                  "data/credit_risk_Modelling.csv","data/credit_risk_modelling_dataset.csv"]:
            if os.path.exists(p):
                df = pd.read_csv(p)
                return df.loc[:, ~df.columns.astype(str).str.contains(r"^Unnamed",case=False)]
        return None
    df = pd.read_csv(src)
    return df.loc[:, ~df.columns.astype(str).str.contains(r"^Unnamed",case=False)]


@st.cache_data(show_spinner="⚙️ Building features…")
def pipeline(raw):
    req = ["person_age","person_income","person_home_ownership","person_emp_length",
           "loan_intent","loan_grade","loan_amnt","loan_int_rate","loan_status",
           "loan_percent_income","cb_person_default_on_file","cb_person_cred_hist_length"]
    miss = [c for c in req if c not in raw.columns]
    if miss: raise ValueError(f"Missing: {', '.join(miss)}")
    df = raw.copy()
    df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].mean())
    df["loan_int_rate"]     = df["loan_int_rate"].fillna(df["loan_int_rate"].mean())
    df = df[(df["person_age"]>=18)&(df["person_age"]<=100)].copy()
    df["risk_segment"]     = df["loan_status"].map({1:"High Risk",0:"Low Risk"})
    df["income_group"]     = pd.cut(df["person_income"],
        bins=[-np.inf,29999,69999,np.inf],labels=["Low","Middle","High"])
    df["employment_group"] = pd.cut(df["person_emp_length"],
        bins=[-np.inf,1.999,4.999,np.inf],labels=["New","Mid","Experienced"])
    df["risk_score"]       = df.apply(risk_score_simple, axis=1)
    df["risk_band"]        = pd.cut(df["risk_score"],
        bins=[0,33,66,100],labels=["Low Risk","Medium Risk","High Risk"],include_lowest=True)
    return df


raw_df = load_raw(uploaded)
if raw_df is None:
    st.markdown("""
    <div style='background:linear-gradient(135deg,rgba(0,245,255,0.06),rgba(191,95,255,0.05));
         border:1px solid rgba(0,245,255,0.14);border-radius:22px;
         padding:4rem;text-align:center;margin-top:3rem;'>
      <div style='font-size:4.5rem;margin-bottom:1rem;
           filter:drop-shadow(0 0 20px rgba(0,245,255,0.3));'>📂</div>
      <h2 style='color:#FFFFFF;font-size:1.8rem;margin-bottom:0.8rem;'>No Data Loaded</h2>
      <p style='font-size:1rem;color:#556678;max-width:460px;margin:0 auto;'>
        Upload <strong style='color:#00F5FF;'>credit_risk_modelling_dataset.csv</strong>
        using the sidebar uploader, or place it in the same folder as this script.
      </p>
    </div>""", unsafe_allow_html=True)
    st.stop()

try:
    df = pipeline(raw_df)
except Exception as e:
    st.error(f"Dataset error: {e}"); st.stop()


@st.cache_data
def agg_all(df):
    def _a(g): return df.groupby(g, observed=True).agg(
        total=("loan_status","count"),
        default_rate=("loan_status", lambda x: round(x.mean()*100,2)),
        avg_loan=("loan_amnt", lambda x: round(x.mean(),2)),
        avg_rate=("loan_int_rate", lambda x: round(x.mean(),2)),
    ).reset_index()
    return (_a("loan_grade").sort_values("loan_grade"),
            _a("loan_intent").sort_values("default_rate",ascending=False),
            _a("cb_person_default_on_file"),
            _a("income_group").sort_values("default_rate",ascending=False),
            _a("person_home_ownership").sort_values("default_rate",ascending=False),
            _a("employment_group").sort_values("default_rate",ascending=False))

grade_df, intent_df, hist_df, income_df, home_df, emp_df = agg_all(df)


# ═══════════════════════════════════════════════════════════════════════════
# 1 · OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════
if nav == "📊  Overview":
    page_banner("Credit Risk Overview",
        f"{len(raw_df):,} raw rows · {raw_df.shape[1]} cols → {len(df):,} clean records",
        "linear-gradient(135deg,rgba(0,245,255,0.12) 0%,rgba(191,95,255,0.08) 50%,rgba(57,255,20,0.06) 100%)",
        "📊")

    total=len(df); deflt=int(df["loan_status"].sum()); safe=total-deflt
    dr=deflt/total*100; avgl=df["loan_amnt"].mean(); avgr=df["loan_int_rate"].mean()
    hi_risk=int((df["risk_band"]=="High Risk").sum())

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: kpi("Total Borrowers",  f"{total:,}",    "in dataset",       C_CYAN,    "👥")
    with c2: kpi("Defaulted",        f"{deflt:,}",    f"{dr:.1f}% rate",  C_MAGENTA, "⚠️")
    with c3: kpi("Safe Loans",       f"{safe:,}",     f"{100-dr:.1f}%",   C_LIME,    "✅")
    with c4: kpi("Avg Loan",         f"${avgl:,.0f}", "per borrower",     C_GOLD,    "💰")
    with c5: kpi("Avg Rate",         f"{avgr:.2f}%",  "portfolio avg",    C_ORANGE,  "📈")
    with c6: kpi("High Risk Score",  f"{hi_risk:,}",  "score > 66",       C_PURPLE,  "🔴")

    insight_box("Portfolio at a Glance", [
        f"Default rate: {dr:.2f}% ({deflt:,} of {total:,}) — portfolio is imbalanced with a significant risky segment.",
        f"Average loan is ${avgl:,.0f} at {avgr:.2f}% interest — use the Aggregations tab to drill deeper.",
        f"Heuristic risk scoring flags {hi_risk:,} borrowers ({hi_risk/total*100:.1f}%) as high risk.",
    ], "rgba(0,245,255,0.05)", C_CYAN, C_CYAN)

    st.markdown("<br>", unsafe_allow_html=True)
    r1, r2, r3 = st.columns([1, 1.65, 1.65])

    # Donut
    with r1:
        sec("Risk Distribution", C_CYAN)
        rc = df["risk_segment"].value_counts().reset_index()
        rc.columns = ["Segment","Count"]
        fig = px.pie(rc, names="Segment", values="Count", hole=0.62,
                     color="Segment",
                     color_discrete_map={"High Risk":C_MAGENTA,"Low Risk":C_LIME})
        fig.update_traces(textinfo="percent+label", textfont=dict(size=12,color="white"),
                          marker=dict(line=dict(color="#06080F",width=3)))
        fig.update_layout(**chart_theme(330), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Grade bars
    with r2:
        sec("Default Rate by Loan Grade", C_GOLD)
        fig = go.Figure(go.Bar(
            x=grade_df["loan_grade"], y=grade_df["default_rate"],
            marker=dict(color=[GRADE_CLR.get(g,"#888") for g in grade_df["loan_grade"]],
                        line=dict(color="#06080F",width=1.5)),
            text=[f"{v}%" for v in grade_df["default_rate"]],
            textposition="outside", textfont=dict(size=11,color="#9AB0C8"),
            width=0.58,
        ))
        fig.update_layout(**chart_theme(330))
        ax(fig, xt="Loan Grade", yt="Default Rate (%)", yr=[0,115])
        st.plotly_chart(fig, use_container_width=True)

    # Home ownership
    with r3:
        sec("Avg Loan by Home Ownership", C_PURPLE)
        hl = df.groupby("person_home_ownership")["loan_amnt"].mean().reset_index().sort_values("loan_amnt")
        bar_colors = [C_PURPLE, C_TEAL, C_CYAN, C_MAGENTA][:len(hl)]
        fig = go.Figure(go.Bar(
            x=hl["loan_amnt"], y=hl["person_home_ownership"],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(color="#06080F",width=1)),
            text=hl["loan_amnt"].apply(lambda x: f"${x:,.0f}"),
            textposition="outside", textfont=dict(size=11,color="#9AB0C8"),
        ))
        fig.update_layout(**chart_theme(330))
        ax(fig, xt="Avg Loan Amount ($)", yt="")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    r4, r5 = st.columns(2)

    with r4:
        sec("Loan Amount Distribution by Risk", C_ORANGE)
        fig = px.histogram(df, x="loan_amnt", color="risk_segment",
                           nbins=60, barmode="overlay", opacity=0.72,
                           color_discrete_map={"High Risk":C_MAGENTA,"Low Risk":C_LIME})
        fig.update_layout(**chart_theme(340))
        fig.update_layout(legend=dict(font=dict(size=11),orientation="h",y=1.08))
        ax(fig, xt="Loan Amount ($)", yt="Count")
        st.plotly_chart(fig, use_container_width=True)

    with r5:
        sec("Loan Intent Volume", C_TEAL)
        ic = df["loan_intent"].value_counts().reset_index(); ic.columns=["Intent","Count"]
        fig = go.Figure(go.Bar(
            x=ic["Intent"], y=ic["Count"],
            marker=dict(color=INTENT_CLR[:len(ic)], line=dict(color="#06080F",width=1)),
            text=ic["Count"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(size=10,color="#9AB0C8"),
        ))
        fig.update_layout(**chart_theme(340))
        ax(fig, xt="Loan Intent", yt="Count")
        fig.update_xaxes(tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    r6, r7 = st.columns(2)

    with r6:
        sec("Risk Score Distribution", C_MAGENTA)
        fig = px.histogram(df, x="risk_score", color="risk_segment",
                           nbins=50, barmode="overlay", opacity=0.75,
                           color_discrete_map={"High Risk":C_MAGENTA,"Low Risk":C_LIME})
        fig.update_layout(**chart_theme(320))
        ax(fig, xt="Heuristic Risk Score", yt="Count")
        st.plotly_chart(fig, use_container_width=True)

    with r7:
        sec("Income Group vs Risk Band", C_LIME)
        igrb = df.groupby(["income_group","risk_band"],observed=True).size().reset_index(name="Count")
        igrb["income_group"] = igrb["income_group"].astype(str)
        igrb["risk_band"]    = igrb["risk_band"].astype(str)
        fig = px.bar(igrb, x="income_group", y="Count", color="risk_band",
                     barmode="group",
                     color_discrete_map={"Low Risk":C_LIME,"Medium Risk":C_GOLD,"High Risk":C_MAGENTA})
        fig.update_layout(**chart_theme(320))
        ax(fig, xt="Income Group", yt="Count")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# 2 · DEEP ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════
elif nav == "🔍  Deep Analytics":
    page_banner("Deep Analytics",
        "Interactive filters · box plots · violin charts · scatter matrix · sunburst",
        "linear-gradient(135deg,rgba(255,45,120,0.1),rgba(0,180,216,0.07))", "🔍")

    with st.expander("🎛️  Filters", expanded=True):
        f1,f2,f3,f4 = st.columns(4)
        with f1: g_f = st.multiselect("Loan Grade", sorted(df["loan_grade"].unique()), sorted(df["loan_grade"].unique()))
        with f2: i_f = st.multiselect("Loan Intent", sorted(df["loan_intent"].unique()), sorted(df["loan_intent"].unique()))
        with f3: h_f = st.multiselect("Home Ownership", sorted(df["person_home_ownership"].unique()), sorted(df["person_home_ownership"].unique()))
        with f4: s_f = st.multiselect("Risk Segment", ["High Risk","Low Risk"], ["High Risk","Low Risk"])
        age_r = st.slider("Age Range", int(df["person_age"].min()), int(df["person_age"].max()),
                          (int(df["person_age"].min()), int(df["person_age"].max())))

    dff = df[df["loan_grade"].isin(g_f)&df["loan_intent"].isin(i_f)&
             df["person_home_ownership"].isin(h_f)&df["risk_segment"].isin(s_f)&
             df["person_age"].between(*age_r)]

    st.markdown(f"<p style='font-size:0.88rem;font-weight:700;color:{C_CYAN};padding:0.3rem 0;'>"
                f"✦ {len(dff):,} rows match filters</p>", unsafe_allow_html=True)
    st.divider()

    t1,t2,t3,t4 = st.tabs(["📦  Box Plots","🎻  Violin Plots","🔵  Scatter Matrix","🌞  Sunburst"])

    with t1:
        st.markdown("<br>",unsafe_allow_html=True)
        bc1,bc2 = st.columns(2)
        with bc1: feat_b = st.selectbox("Feature", NUMERIC_FEATS, index=NUMERIC_FEATS.index("loan_int_rate"), key="bf")
        with bc2: grp_b  = st.radio("Group By", ["risk_segment","loan_grade","income_group","employment_group"], horizontal=True, key="bg")
        fig = px.box(dff, x=grp_b, y=feat_b, color=grp_b,
                     color_discrete_sequence=NEON_SEQ, points="outliers")
        fig.update_traces(marker=dict(size=3,opacity=0.4))
        fig.update_layout(**chart_theme(430))
        ax(fig, xt=grp_b.replace("_"," ").title(), yt=feat_b.replace("_"," ").title())
        st.plotly_chart(fig, use_container_width=True)

    with t2:
        st.markdown("<br>",unsafe_allow_html=True)
        vc1,vc2 = st.columns(2)
        with vc1: feat_v = st.selectbox("Feature", NUMERIC_FEATS, key="vf")
        with vc2: grp_v  = st.radio("Group By", ["risk_segment","loan_grade","income_group"], horizontal=True, key="vg")
        fig = px.violin(dff, x=grp_v, y=feat_v, color=grp_v,
                        color_discrete_sequence=NEON_SEQ, box=True, points=False)
        fig.update_layout(**chart_theme(430))
        ax(fig, xt=grp_v.replace("_"," ").title(), yt=feat_v.replace("_"," ").title())
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        st.markdown("<br>",unsafe_allow_html=True)
        sm_f = st.multiselect("Features", NUMERIC_FEATS,
                              default=["loan_int_rate","loan_percent_income","loan_amnt"])
        if len(sm_f) >= 2:
            samp = dff.sample(min(3000,len(dff)), random_state=42)
            fig = px.scatter_matrix(samp, dimensions=sm_f, color="risk_segment",
                                    color_discrete_map={"High Risk":C_MAGENTA,"Low Risk":C_LIME},
                                    opacity=0.38)
            fig.update_traces(diagonal_visible=False, showupperhalf=False,
                              marker=dict(size=3))
            fig.update_layout(**chart_theme(600))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Select at least 2 features.")

    with t4:
        st.markdown("<br>",unsafe_allow_html=True)
        ss = dff.sample(min(10000,len(dff)), random_state=1)
        fig = px.sunburst(ss, path=["income_group","loan_grade","risk_segment"],
                          color="loan_grade",
                          color_discrete_map={**GRADE_CLR,"(?)":"#333"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(size=12,color="#E4EDF8"),
                          height=520, margin=dict(t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# 3 · AGGREGATIONS
# ═══════════════════════════════════════════════════════════════════════════
elif nav == "📈  Aggregations":
    page_banner("Aggregations & Drill-Downs",
        "Compare default rates, volumes, and averages across all dimensions",
        "linear-gradient(135deg,rgba(255,215,0,0.1),rgba(57,255,20,0.06))", "📈")

    drill = st.multiselect("🔎  Filter by Loan Grade (all tabs)",
                           sorted(df["loan_grade"].unique()), sorted(df["loan_grade"].unique()))
    dff = df[df["loan_grade"].isin(drill)]
    gd, ind, hid, ind2, hmd, epd = agg_all(dff)

    def dual_chart(df_a, xcol, bar_color_list):
        fig = make_subplots(specs=[[{"secondary_y":True}]])
        fig.add_trace(go.Bar(
            x=df_a[xcol], y=df_a["total"], name="Total Loans",
            marker=dict(color=bar_color_list, opacity=0.85,
                        line=dict(color="#06080F",width=1)),
            text=df_a["total"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(size=10,color="#9AB0C8"),
        ), secondary_y=False)
        fig.add_trace(go.Scatter(
            x=df_a[xcol], y=df_a["default_rate"],
            name="Default Rate (%)", mode="lines+markers",
            line=dict(color=C_MAGENTA,width=2.5),
            marker=dict(size=8,color=C_MAGENTA,
                        symbol="diamond",line=dict(color="#06080F",width=2)),
        ), secondary_y=True)
        fig.update_yaxes(title_text="Total Loans",
                         title_font=dict(size=11,color="#9AB0C8"),
                         tickfont=dict(size=10,color="#556678"),
                         gridcolor="rgba(255,255,255,0.04)", secondary_y=False)
        fig.update_yaxes(title_text="Default Rate (%)",
                         title_font=dict(size=11,color=C_MAGENTA),
                         tickfont=dict(size=10,color=C_MAGENTA),
                         gridcolor="rgba(0,0,0,0)", secondary_y=True)
        fig.update_xaxes(tickfont=dict(size=11,color="#556678"))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(255,255,255,0.018)",
                          font=dict(size=12,color="#9AB0C8"),
                          legend=dict(font=dict(size=11),orientation="h",y=1.12,
                                      bgcolor="rgba(0,0,0,0)"),
                          height=400)
        return fig

    t1,t2,t3,t4,t5,t6 = st.tabs([
        "🏅 Loan Grade","🎯 Intent","📜 Default History",
        "💵 Income","🏠 Home","💼 Employment"])

    with t1:
        st.markdown("<br>",unsafe_allow_html=True)
        grade_bar_colors = [GRADE_CLR.get(g,C_CYAN) for g in gd["loan_grade"]]
        st.plotly_chart(dual_chart(gd,"loan_grade",grade_bar_colors), use_container_width=True)
        st.dataframe(gd, hide_index=True, use_container_width=True)

    with t2:
        st.markdown("<br>",unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=ind["default_rate"], y=ind["loan_intent"], orientation="h",
            marker=dict(color=INTENT_CLR[:len(ind)],
                        line=dict(color="#06080F",width=1)),
            text=ind["default_rate"].apply(lambda x: f"{x}%"),
            textposition="outside", textfont=dict(size=11,color="#9AB0C8"),
        ))
        fig.update_layout(**chart_theme(380))
        ax(fig, xt="Default Rate (%)", yt="")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(ind, hide_index=True, use_container_width=True)

    with t3:
        st.markdown("<br>",unsafe_allow_html=True)
        hid["label"] = hid["cb_person_default_on_file"].map(
            {"Y":"Prior Default (Y)","N":"No Prior Default (N)"})
        fig = go.Figure(go.Bar(
            x=hid["label"], y=hid["default_rate"],
            marker=dict(color=[C_MAGENTA,C_LIME][:len(hid)],
                        line=dict(color="#06080F",width=1)),
            text=hid["default_rate"].apply(lambda x: f"{x}%"),
            textposition="outside", textfont=dict(size=14,color="#9AB0C8"), width=0.45,
        ))
        fig.update_layout(**chart_theme(380), showlegend=False)
        ax(fig, xt="Prior Default History", yt="Default Rate (%)", yr=[0,52])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(hid, hide_index=True, use_container_width=True)

    with t4:
        st.markdown("<br>",unsafe_allow_html=True)
        ig_c = {"Low":C_MAGENTA,"Middle":C_GOLD,"High":C_LIME}
        colors_i = [ig_c.get(str(r["income_group"]).split()[0], C_CYAN) for _,r in ind2.iterrows()]
        fig = go.Figure([
            go.Bar(x=[row["income_group"]], y=[row["default_rate"]],
                   name=str(row["income_group"]),
                   marker=dict(color=colors_i[i],line=dict(color="#06080F",width=1)),
                   text=[f"{row['default_rate']}%"],
                   textposition="outside", textfont=dict(size=14,color="#9AB0C8"), width=0.45)
            for i,(_,row) in enumerate(ind2.iterrows())
        ])
        fig.update_layout(**chart_theme(380), showlegend=False)
        ax(fig, xt="Income Group", yt="Default Rate (%)", yr=[0,60])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(ind2, hide_index=True, use_container_width=True)

    with t5:
        st.markdown("<br>",unsafe_allow_html=True)
        hm_colors = [C_CYAN,C_TEAL,C_PURPLE,C_MAGENTA][:len(hmd)]
        fig = go.Figure(go.Bar(
            x=hmd["person_home_ownership"], y=hmd["default_rate"],
            marker=dict(color=hm_colors,line=dict(color="#06080F",width=1)),
            text=hmd["default_rate"].apply(lambda x: f"{x}%"),
            textposition="outside", textfont=dict(size=12,color="#9AB0C8"),
        ))
        fig.update_layout(**chart_theme(380))
        ax(fig, xt="Home Ownership", yt="Default Rate (%)", yr=[0,42])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(hmd, hide_index=True, use_container_width=True)

    with t6:
        st.markdown("<br>",unsafe_allow_html=True)
        ep_c = [C_MAGENTA, C_GOLD, C_LIME]
        fig = go.Figure([
            go.Bar(x=[row["employment_group"]], y=[row["default_rate"]],
                   name=str(row["employment_group"]),
                   marker=dict(color=ep_c[i%len(ep_c)],line=dict(color="#06080F",width=1)),
                   text=[f"{row['default_rate']}%"],
                   textposition="outside", textfont=dict(size=13,color="#9AB0C8"), width=0.45)
            for i,(_,row) in enumerate(epd.iterrows())
        ])
        fig.update_layout(**chart_theme(380), showlegend=False)
        ax(fig, xt="Employment Group", yt="Default Rate (%)", yr=[0,40])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(epd, hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# 4 · CORRELATION
# ═══════════════════════════════════════════════════════════════════════════
elif nav == "🔗  Correlation":
    page_banner("Correlation & Heatmap",
        "Pearson correlation between numeric features and loan default status",
        "linear-gradient(135deg,rgba(0,229,204,0.1),rgba(77,159,255,0.07))", "🔗")

    num_df = df[NUMERIC_FEATS+["loan_status"]].copy()
    cm_mat = num_df.corr(); cols=cm_mat.columns.tolist(); z=cm_mat.values.round(3)

    sec("Full Correlation Heatmap", C_TEAL)
    # Build custom colorscale: green → dark → magenta
    cscale = [[0,C_LIME],[0.35,"#0D2A20"],[0.5,"#0A0F18"],[0.65,"#2A0D1A"],[1,C_MAGENTA]]
    fig = go.Figure(go.Heatmap(
        z=z, x=cols, y=cols, colorscale=cscale,
        zmid=0, zmin=-1, zmax=1,
        text=z, texttemplate="<b>%{text:.2f}</b>",
        textfont=dict(size=10,color="#E4EDF8"),
        hovertemplate="%{x} × %{y}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=11,color="#9AB0C8"), height=520,
                      margin=dict(t=20,b=65,l=20,r=20))
    fig.update_xaxes(tickfont=dict(size=9,color="#556678"), tickangle=-30)
    fig.update_yaxes(tickfont=dict(size=9,color="#556678"))
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    sec("Feature Correlation with loan_status (target)", C_GOLD)
    corr_ls = (cm_mat["loan_status"].drop("loan_status").reset_index()
               .rename(columns={"index":"Feature","loan_status":"Correlation"})
               .sort_values("Correlation"))
    bar_cols = [C_LIME if v < 0 else C_MAGENTA for v in corr_ls["Correlation"]]
    fig = go.Figure(go.Bar(
        x=corr_ls["Correlation"], y=corr_ls["Feature"], orientation="h",
        marker=dict(color=bar_cols,line=dict(color="#06080F",width=1)),
        text=corr_ls["Correlation"].apply(lambda x: f"{x:+.4f}"),
        textposition="outside", textfont=dict(size=11,color="#9AB0C8"), width=0.65,
    ))
    fig.add_vline(x=0,line_dash="dash",line_color="rgba(255,255,255,0.15)",line_width=1.5)
    fig.update_layout(**chart_theme(420))
    ax(fig, xt="Pearson r with loan_status", yt="")
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    sec("Key Scatter Relationships", C_PURPLE)
    sc1,sc2 = st.columns(2); samp=df.sample(min(5000,len(df)),random_state=42)

    with sc1:
        fig = px.scatter(samp, x="loan_percent_income", y="loan_int_rate",
                         color="risk_segment", opacity=0.38,
                         color_discrete_map={"High Risk":C_MAGENTA,"Low Risk":C_LIME})
        fig.update_layout(**chart_theme(380),
                          title=dict(text="Loan % Income vs Interest Rate",
                                     font=dict(size=13,color="#E4EDF8")))
        ax(fig, xt="Loan % of Income", yt="Interest Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    with sc2:
        fig = px.scatter(samp, x="person_income", y="loan_amnt",
                         color="risk_segment", opacity=0.38,
                         color_discrete_map={"High Risk":C_MAGENTA,"Low Risk":C_LIME})
        fig.update_layout(**chart_theme(380),
                          title=dict(text="Annual Income vs Loan Amount",
                                     font=dict(size=13,color="#E4EDF8")))
        ax(fig, xt="Annual Income ($)", yt="Loan Amount ($)")
        st.plotly_chart(fig, use_container_width=True)

    # Treemap bonus
    st.divider()
    sec("Loan Grade Treemap — Volume & Default Rate", C_ORANGE)
    grade_df2 = grade_df.copy()
    grade_df2["label"] = grade_df2.apply(
        lambda r: f"Grade {r['loan_grade']}<br>{r['total']:,} loans<br>{r['default_rate']}% default", axis=1)
    fig = go.Figure(go.Treemap(
        labels=grade_df2["label"],
        parents=[""] * len(grade_df2),
        values=grade_df2["total"],
        marker=dict(colors=[GRADE_CLR.get(g,"#888") for g in grade_df2["loan_grade"]],
                    line=dict(color="#06080F",width=2)),
        textfont=dict(size=14,color="#FFFFFF"),
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=360,
                      font=dict(color="#E4EDF8"), margin=dict(t=20,b=10))
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# 5 · RISK SCORER (replaces ML predictor)
# ═══════════════════════════════════════════════════════════════════════════
elif nav == "🎯  Risk Scorer":
    page_banner("Heuristic Risk Scorer",
        "Fill applicant details for an instant analytics-based risk score — no ML required",
        "linear-gradient(135deg,rgba(255,45,120,0.1),rgba(255,215,0,0.07))", "🎯")

    with st.form("score_form"):
        st.markdown("""
        <div style='background:linear-gradient(135deg,rgba(0,245,255,0.08),rgba(191,95,255,0.06));
             border-radius:14px;padding:0.9rem 1.4rem;border-left:3px solid #00F5FF;
             margin-bottom:1.5rem;'>
          <p style='font-size:0.85rem;font-weight:700;color:#00F5FF;margin:0;letter-spacing:0.06em;'>
            🏢  INSTITUTION &amp; APPLICANT DETAILS
          </p>
        </div>""", unsafe_allow_html=True)

        tc1,tc2 = st.columns([1,3])
        with tc1: institution = st.text_input("Institution Name", value="Bank A")

        st.markdown("<br>",unsafe_allow_html=True)
        pc1,pc2,pc3 = st.columns(3)

        with pc1:
            st.markdown(f"<p style='color:{C_CYAN};font-weight:700;font-size:0.92rem;'>👤 Personal Info</p>",unsafe_allow_html=True)
            p_age  = st.number_input("Age (years)", 18, 100, 30)
            p_inc  = st.number_input("Annual Income ($)", 1000, 5_000_000, 55000, step=1000)
            p_home = st.selectbox("Home Ownership", LABEL_MAPS["person_home_ownership"])
            p_emp  = st.number_input("Employment Length (yrs)", 0.0, 50.0, 4.0, step=0.5)

        with pc2:
            st.markdown(f"<p style='color:{C_GOLD};font-weight:700;font-size:0.92rem;'>📋 Loan Details</p>",unsafe_allow_html=True)
            l_int  = st.selectbox("Loan Intent",  LABEL_MAPS["loan_intent"])
            l_grd  = st.selectbox("Loan Grade",   LABEL_MAPS["loan_grade"])
            l_amt  = st.number_input("Loan Amount ($)", 500, 500_000, 10000, step=500)
            l_rate = st.number_input("Interest Rate (%)", 1.0, 35.0, 11.0, step=0.1)

        with pc3:
            st.markdown(f"<p style='color:{C_PURPLE};font-weight:700;font-size:0.92rem;'>🏦 Credit Profile</p>",unsafe_allow_html=True)
            l_pct  = st.number_input("Loan % of Income", 0.01, 1.0, 0.18, step=0.01)
            l_dfl  = st.selectbox("Prior Default on File", LABEL_MAPS["cb_person_default_on_file"],
                                   format_func=lambda x:"Yes (Y)" if x=="Y" else "No (N)")
            l_crd  = st.number_input("Credit History (yrs)", 1, 50, 5)

        st.markdown("<br>",unsafe_allow_html=True)
        submitted = st.form_submit_button("⚡  Calculate Risk Score", use_container_width=True)

    if submitted:
        row = {
            "loan_int_rate":l_rate, "loan_percent_income":l_pct,
            "loan_grade":l_grd, "cb_person_default_on_file":l_dfl,
            "cb_person_cred_hist_length":l_crd, "person_emp_length":p_emp,
        }
        score = risk_score_simple(row)
        band  = "HIGH" if score > 66 else ("MEDIUM" if score > 33 else "LOW")

        # Contrib breakdown
        int_contrib    = min(l_rate * 2.2, 30)
        pct_contrib    = min(l_pct * 55, 25)
        grade_pen      = {"A":0,"B":4,"C":9,"D":15,"E":22,"F":28,"G":35}
        grade_contrib  = grade_pen.get(l_grd, 15)
        default_contrib = 18 if l_dfl == "Y" else 0
        hist_bonus     = -min(l_crd * 0.5, 8)
        emp_bonus      = -min(p_emp * 0.4, 6)

        st.divider()

        BAND_CFG = {
            "HIGH":   (C_MAGENTA, "rgba(255,45,120,0.09)", "⛔", "HIGH DEFAULT RISK"),
            "MEDIUM": (C_GOLD,    "rgba(255,215,0,0.09)",  "⚠️", "MEDIUM DEFAULT RISK"),
            "LOW":    (C_LIME,    "rgba(57,255,20,0.08)",  "✅", "LOW DEFAULT RISK"),
        }
        c, bg, em, lbl = BAND_CFG[band]
        st.markdown(f"""
        <div style='background:{bg};border:2px solid {c};border-radius:20px;
             padding:2.2rem;text-align:center;
             box-shadow:0 0 50px {c}33;'>
          <div style='font-size:3.2rem;margin-bottom:0.5rem;
               filter:drop-shadow(0 0 12px {c});'>{em}</div>
          <div style='font-size:1.9rem;font-weight:800;color:{c};
               letter-spacing:-0.02em;margin-bottom:0.4rem;
               font-family:"Space Mono",monospace;'>{lbl}</div>
          <div style='font-size:1.1rem;color:rgba(255,255,255,0.6);'>
            Risk score: <strong style='color:{c};font-family:"Space Mono",monospace;
            font-size:1.4rem;'>{score}</strong> / 100
          </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>",unsafe_allow_html=True)

        # Score breakdown bar chart
        factors = ["Interest Rate","Loan/Income %","Loan Grade","Prior Default","Credit History","Employment"]
        values  = [int_contrib, pct_contrib, grade_contrib, default_contrib, hist_bonus, emp_bonus]
        bar_c   = [C_MAGENTA if v > 0 else C_LIME for v in values]

        sec("Score Breakdown by Factor", C_CYAN)
        fig = go.Figure(go.Bar(
            x=factors, y=values,
            marker=dict(color=bar_c, line=dict(color="#06080F",width=1)),
            text=[f"+{v:.1f}" if v>=0 else f"{v:.1f}" for v in values],
            textposition="outside", textfont=dict(size=12,color="#9AB0C8"),
        ))
        fig.add_hline(y=0, line_color="rgba(255,255,255,0.15)", line_width=1)
        fig.update_layout(**chart_theme(340), showlegend=False)
        ax(fig, xt="Risk Factor", yt="Score Contribution")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>",unsafe_allow_html=True)
        k1,k2,k3,k4 = st.columns(4)
        with k1: kpi("Risk Score",      f"{score}",  "out of 100",         c,       em)
        with k2: kpi("Interest Rate",   f"{l_rate}%","rate factor",        C_ORANGE,"📈")
        with k3: kpi("Loan Grade",      l_grd,       "grade factor",       GRADE_CLR.get(l_grd,C_CYAN),"🏅")
        with k4: kpi("Loan/Income",     f"{l_pct:.0%}","income coverage",  C_TEAL,  "💰")

        insight_box("Score Interpretation", [
            f"Score {score}/100 → {band} risk band (0–33 = Low, 34–66 = Medium, 67–100 = High).",
            f"Main drivers: interest rate ({int_contrib:.1f} pts), loan/income ratio ({pct_contrib:.1f} pts), grade ({grade_contrib:.1f} pts).",
            "This is a heuristic signal, not a credit approval decision.",
        ], f"rgba(255,255,255,0.03)", c, c)

        # Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            number={"font":{"size":46,"color":"#FFFFFF","family":"Space Mono"}},
            title={"text":"<b>Risk Score</b>","font":{"size":14,"color":"#9AB0C8"}},
            gauge={
                "axis":{"range":[0,100],"tickfont":{"size":11,"color":"#556678"},
                        "tickwidth":1,"tickcolor":"#2A3A4A"},
                "bar":{"color":c,"thickness":0.24},
                "bgcolor":"rgba(0,0,0,0)","borderwidth":0,
                "steps":[
                    {"range":[0,33],  "color":"rgba(57,255,20,0.1)"},
                    {"range":[33,66], "color":"rgba(255,215,0,0.09)"},
                    {"range":[66,100],"color":"rgba(255,45,120,0.1)"},
                ],
                "threshold":{"line":{"color":"#FFFFFF","width":2},"thickness":0.75,"value":score},
            },
        ))
        fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="Outfit,sans-serif",color="#9AB0C8"),
                          margin=dict(t=50,b=20))
        st.plotly_chart(fig, use_container_width=True)

        append_log({
            "timestamp":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "institution": institution,
            "person_age":  p_age,  "person_income": p_inc,
            "person_home_ownership": p_home,
            "person_emp_length": p_emp, "loan_intent": l_int,
            "loan_grade":  l_grd, "loan_amnt": l_amt,
            "loan_int_rate": l_rate, "loan_percent_income": l_pct,
            "cb_person_default_on_file": l_dfl,
            "cb_person_cred_hist_length": l_crd,
            "risk_score":  score, "predicted_risk": band,
        })
        st.success("✅  Score saved to Footprint Database.")


# ═══════════════════════════════════════════════════════════════════════════
# 6 · FOOTPRINT DATABASE
# ═══════════════════════════════════════════════════════════════════════════
elif nav == "🗄️  Footprint":
    page_banner("Footprint Database",
        "Every applicant scored through the Risk Scorer is stored here permanently",
        "linear-gradient(135deg,rgba(0,229,204,0.09),rgba(77,159,255,0.07))", "🗄️")

    log_df = load_log()

    if log_df.empty:
        st.markdown(f"""
        <div style='background:rgba(0,245,255,0.04);border:1px solid rgba(0,245,255,0.14);
             border-radius:20px;padding:4rem;text-align:center;margin-top:2rem;'>
          <div style='font-size:4.5rem;filter:drop-shadow(0 0 16px rgba(0,245,255,0.3));'>🗄️</div>
          <h2 style='color:#FFFFFF;margin:1rem 0 0.8rem;'>No Records Yet</h2>
          <p style='color:#556678;max-width:440px;margin:0 auto;'>
            Go to <strong style='color:{C_CYAN};'>🎯 Risk Scorer</strong> and assess an applicant.
          </p>
        </div>""", unsafe_allow_html=True)
        st.stop()

    tot  = len(log_df)
    hi   = int((log_df.get("predicted_risk","") == "HIGH").sum()) if "predicted_risk" in log_df.columns else 0
    med  = int((log_df.get("predicted_risk","") == "MEDIUM").sum()) if "predicted_risk" in log_df.columns else 0
    lo   = tot - hi - med
    rate = hi / tot * 100 if tot else 0

    k1,k2,k3,k4,k5 = st.columns(5)
    with k1: kpi("Total Assessed", f"{tot:,}",    "all time",      C_CYAN,    "📋")
    with k2: kpi("High Risk",      f"{hi:,}",     "score > 66",    C_MAGENTA, "⛔")
    with k3: kpi("Medium Risk",    f"{med:,}",    "score 34–66",   C_GOLD,    "⚠️")
    with k4: kpi("Low Risk",       f"{lo:,}",     "score ≤ 33",    C_LIME,    "✅")
    with k5: kpi("High Risk Rate", f"{rate:.1f}%","of assessed",   C_ORANGE,  "📊")

    if tot >= 2:
        st.divider()
        fa1, fa2 = st.columns(2)
        with fa1:
            sec("Risk Band Distribution", C_CYAN)
            if "predicted_risk" in log_df.columns:
                rc = log_df["predicted_risk"].value_counts().reset_index()
                rc.columns = ["Band","Count"]
                fig = px.pie(rc, names="Band", values="Count", hole=0.55,
                             color="Band",
                             color_discrete_map={"HIGH":C_MAGENTA,"MEDIUM":C_GOLD,"LOW":C_LIME})
                fig.update_traces(textfont=dict(size=13,color="white"),
                                  marker=dict(line=dict(color="#06080F",width=3)))
                fig.update_layout(**chart_theme(320))
                st.plotly_chart(fig, use_container_width=True)

        with fa2:
            sec("Assessments Over Time", C_GOLD)
            if "timestamp" in log_df.columns:
                log_df["date"] = pd.to_datetime(log_df["timestamp"]).dt.date
                tl = log_df.groupby("date").size().reset_index(name="Assessments")
                fig = px.area(tl, x="date", y="Assessments",
                               color_discrete_sequence=[C_CYAN], markers=True)
                fig.update_traces(line=dict(width=2.5),
                                  fillcolor="rgba(0,245,255,0.08)")
                fig.update_layout(**chart_theme(320))
                ax(fig, xt="Date", yt="Assessments")
                st.plotly_chart(fig, use_container_width=True)

        if "risk_score" in log_df.columns and tot >= 3:
            sec("Risk Score Distribution — Assessed Applicants", C_PURPLE)
            fig = px.histogram(log_df, x="risk_score", nbins=20,
                               color_discrete_sequence=[C_PURPLE])
            fig.update_traces(opacity=0.82)
            fig.update_layout(**chart_theme(300))
            ax(fig, xt="Risk Score", yt="Count")
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    sec("All Assessment Records", C_TEAL)

    view = log_df.copy()
    vf1,vf2 = st.columns([2,1])
    with vf1:
        if "institution" in log_df.columns:
            opts = sorted(log_df["institution"].dropna().unique())
            sel  = st.multiselect("Filter by Institution", opts, default=opts)
            view = view[view["institution"].isin(sel)]
    with vf2:
        if "predicted_risk" in log_df.columns:
            rb_f = st.multiselect("Risk Band", ["HIGH","MEDIUM","LOW"],
                                   default=["HIGH","MEDIUM","LOW"])
            view = view[view["predicted_risk"].isin(rb_f)]

    st.dataframe(view.reset_index(drop=True), use_container_width=True, height=420)
    st.download_button("⬇️  Export CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="credlens_footprint.csv", mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════
# 7 · CHATBOT
# ═══════════════════════════════════════════════════════════════════════════
elif nav == "💬  Chatbot":
    page_banner("Risk Intelligence Chatbot",
        "Ask analytical questions about portfolio risk, grades, intents, and scores",
        "linear-gradient(135deg,rgba(191,95,255,0.1),rgba(0,245,255,0.07))", "💬")

    # Prompt cards
    st.markdown(f"""
    <div style='display:grid;grid-template-columns:1fr 1fr 1fr;gap:0.75rem;margin-bottom:1.5rem;'>
      <div style='background:linear-gradient(135deg,rgba(0,245,255,0.07),rgba(0,245,255,0.03));
           border:1px solid rgba(0,245,255,0.13);border-radius:14px;padding:0.9rem 1rem;'>
        <div style='font-size:0.62rem;font-weight:700;color:{C_CYAN};letter-spacing:0.15em;
             text-transform:uppercase;margin-bottom:0.5rem;'>Try asking</div>
        <div style='font-size:0.83rem;color:#9AB0C8;line-height:1.75;'>
          What is the default rate?<br>Which grade is riskiest?
        </div>
      </div>
      <div style='background:linear-gradient(135deg,rgba(255,215,0,0.07),rgba(255,215,0,0.03));
           border:1px solid rgba(255,215,0,0.13);border-radius:14px;padding:0.9rem 1rem;'>
        <div style='font-size:0.62rem;font-weight:700;color:{C_GOLD};letter-spacing:0.15em;
             text-transform:uppercase;margin-bottom:0.5rem;'>Analytics</div>
        <div style='font-size:0.83rem;color:#9AB0C8;line-height:1.75;'>
          Which intent defaults most?<br>Summarize the portfolio.
        </div>
      </div>
      <div style='background:linear-gradient(135deg,rgba(191,95,255,0.07),rgba(191,95,255,0.03));
           border:1px solid rgba(191,95,255,0.13);border-radius:14px;padding:0.9rem 1rem;'>
        <div style='font-size:0.62rem;font-weight:700;color:{C_PURPLE};letter-spacing:0.15em;
             text-transform:uppercase;margin-bottom:0.5rem;'>Operational</div>
        <div style='font-size:0.83rem;color:#9AB0C8;line-height:1.75;'>
          How many footprint records?<br>How can I reduce risk?
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

    # Starter buttons
    b1,b2,b3 = st.columns(3)
    with b1:
        if st.button("📊 What is the default rate?", use_container_width=True):
            st.session_state["sq"] = "What is the default rate?"
    with b2:
        if st.button("🏅 Which grade is riskiest?", use_container_width=True):
            st.session_state["sq"] = "Which loan grade is riskiest?"
    with b3:
        if st.button("🎯 Which intent defaults most?", use_container_width=True):
            st.session_state["sq"] = "Which loan intent has the highest default rate?"

    st.divider()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [{
            "role":"assistant",
            "content": (
                "Hello! I'm the CredLens AI Risk Assistant. "
                "I can summarize the portfolio, explain grade and intent risk, "
                "and review your scored records. What would you like to explore? 🎯"
            ),
        }]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    log_df = load_log()
    user_prompt = st.chat_input(st.session_state.pop("sq","Ask about credit risk analytics…"))
    if user_prompt:
        st.session_state.chat_history.append({"role":"user","content":user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)
        with st.spinner("Analyzing…"):
            reply = chatbot_reply(user_prompt, df, log_df)
        st.session_state.chat_history.append({"role":"assistant","content":reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

    st.divider()
    st.info("🔒 Analytics-grounded chatbot — answers based on the current uploaded dataset only.")
