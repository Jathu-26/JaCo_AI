from __future__ import annotations
import html
import streamlit as st

NAVIGATION = {
    'Image Tools': [('◫', 'Image Processing')],
    'Overview': [('⌂', 'Home'), ('▦', 'Dashboard'), ('◉', 'Research Overview')],
    'Data and Training': [('▣', 'Dataset Studio'), ('▤', 'Dataset Management'), ('◫', 'Dataset Splitting'), ('⚙', 'Model Training'), ('◈', 'Trained Models'), ('▥', 'Dataset Explorer'), ('◎', 'Leakage Review')],
    'Evaluation': [('◉', 'Disease Detection'), ('▶', 'Automated Testing'), ('◎', 'Model Evaluation'), ('◐', 'H1 — Robustness'), ('✦', 'H2 — Explainability'), ('◌', 'H3 — Calibration')],
    'Analysis': [('▧', 'Individual Image Results'), ('⇄', 'Model Comparison'), ('∑', 'Statistical Analysis')],
    'Reports': [('⚙', 'Settings'), ('⇩', 'Export Reports'), ('◷', 'Experiment History'), ('⇣', 'Export Results')],
}


def design_system(dark: bool) -> None:
    bg, surface, text, muted, border = ('#071c17','#0d3025','#eefbf3','#a9c9b9','#24533e') if dark else ('#f4faf7','#ffffff','#102a20','#587266','#d7e9de')
    control_bg = '#103b2c' if dark else '#ffffff'
    control_hover = '#174c38' if dark else '#e8f6ed'
    accent = '#65db86' if dark else '#087c48'
    st.markdown(f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html,body,[class*="css"],.stApp {{font-family:Inter,system-ui,sans-serif;color:{text};}}
    .stApp {{background:{bg};color:{text};color-scheme:{'dark' if dark else 'light'};}}
    [data-testid="stMain"] {{color:{text};}}
    [data-testid="stMain"] label,
    [data-testid="stMain"] label p,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{color:{text}!important;}}
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{color:{muted}!important;}}
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] * {{color:{muted}!important;}}
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="select"] > div {{background:{control_bg}!important;color:{text}!important;border-color:{border}!important;}}
    [data-testid="stMain"] input::placeholder,
    [data-testid="stMain"] textarea::placeholder {{color:{muted}!important;opacity:1;}}
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {{background:{control_bg}!important;border:2px dashed {accent}!important;}}
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] button {{background:{control_hover}!important;color:{text}!important;border:1px solid {accent}!important;}}
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] button * {{color:{text}!important;}}
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] span {{color:{muted}!important;}}
    [data-testid="stMain"] [data-baseweb="tag"] {{background:{control_hover}!important;color:{text}!important;}}
    [data-testid="stMain"] [data-baseweb="tag"] span {{color:{text}!important;}}
    [data-testid="stMain"] [data-testid="stTabs"] button {{color:{muted}!important;}}
    [data-testid="stMain"] [data-testid="stTabs"] button[aria-selected="true"] {{color:{accent}!important;border-bottom:3px solid {accent}!important;background:{control_hover};}}
    [data-testid="stMain"] [data-testid="stTabs"] button p {{color:inherit!important;}}
    [data-testid="stMain"] [role="tab"] {{color:{muted}!important;}}
    [data-testid="stMain"] [role="tab"][aria-selected="true"] {{color:{accent}!important;border-bottom:3px solid {accent}!important;background:{control_hover};}}
    [data-testid="stMain"] [role="tab"] * {{color:inherit!important;}}
    [data-testid="stMain"] div.stButton > button[kind="secondary"],
    [data-testid="stMain"] div.stDownloadButton > button {{background:{control_bg};color:{text};}}
    [data-testid="stMain"] div.stButton > button[kind="secondary"] *,
    [data-testid="stMain"] div.stDownloadButton > button * {{color:{text}!important;}}
    [data-testid="stSidebar"] {{background:linear-gradient(180deg,#003d2d 0%,#00503a 55%,#003325 100%);border-right:1px solid #1e7552;}}
    [data-testid="stSidebar"] * {{color:#effff4;}}
    [data-testid="stSidebar"] [data-baseweb="select"] > div {{background:#f2fff7!important;border:1px solid #80c9a0!important;}}
    [data-testid="stSidebar"] [data-baseweb="select"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] svg {{color:#073b2b!important;fill:#073b2b!important;}}
    [data-testid="stSidebar"] .react-aria-ComboBox [role="group"] {{background:#f2fff7!important;border:1px solid #80c9a0!important;}}
    [data-testid="stSidebar"] .react-aria-ComboBox input[role="combobox"] {{color:#073b2b!important;background:transparent!important;-webkit-text-fill-color:#073b2b!important;}}
    [data-testid="stSidebar"] .react-aria-ComboBox button,
    [data-testid="stSidebar"] .react-aria-ComboBox button svg {{color:#073b2b!important;fill:#073b2b!important;}}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{color:#b8e5c9!important;}}
    [data-testid="stSidebar"] div.stButton > button {{justify-content:flex-start;text-align:left;border:1px solid transparent;background:transparent;color:#effff4;}}
    [data-testid="stSidebar"] div.stButton > button:hover {{background:#126b48;border-color:#53d76a;}}
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {{background:linear-gradient(110deg,#21d65b,#087c48);color:white;border-color:#48e57c;box-shadow:0 8px 24px #001e1670;}}
    .block-container {{max-width:1800px;padding-top:1rem;padding-bottom:3rem;}}
    h1,h2,h3 {{letter-spacing:-.035em;color:{text};}}
    h1 {{font-weight:800;font-size:2rem;}}
    h2 {{font-weight:700;font-size:1.45rem;margin-top:1.4rem;}}
    div[data-testid="stMetric"] {{background:{surface};border:1px solid {border};border-radius:16px;padding:1rem 1.2rem;min-height:110px;}}
    div[data-testid="stMetricLabel"] {{color:{muted};font-weight:600;}}
    div[data-testid="stMetricValue"] {{color:{text};font-weight:750;}}
    div[data-testid="stVerticalBlockBorderWrapper"] > div {{border-radius:16px;}}
    div.stButton > button[kind="primary"] {{background:linear-gradient(110deg,#88f46d,#38d858);border:1px solid #44c95c;color:#07341e;border-radius:11px;font-weight:700;}}
    div.stButton > button[kind="secondary"],div.stDownloadButton > button {{border-radius:10px;font-weight:650;border-color:#2b8a4f;color:#075332;}}
    [data-testid="stFileUploader"] {{border-radius:14px;}}
    .research-header {{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.9rem 1.3rem;margin-bottom:1.1rem;background:linear-gradient(105deg,#003d2d,#00623e 70%,#003b2e);border:1px solid #297d4f;border-radius:16px;flex-wrap:wrap;box-shadow:0 10px 25px #073e2419;}}
    .research-header-title {{font-size:1.4rem;font-weight:800;color:#fff;}}
    .research-header-meta {{font-size:.82rem;color:#d8f7de;}}
    .research-kicker {{font-size:.76rem;text-transform:uppercase;letter-spacing:.1em;font-weight:800;color:#91f075;}}
    .research-status {{display:inline-block;border-radius:999px;padding:.24rem .65rem;background:#d9ffe4;color:#075b36;font-size:.77rem;font-weight:700;}}
    .research-card {{background:{surface};border:1px solid {border};border-radius:16px;padding:1rem;min-height:100px;}}
    .research-card-title {{color:{muted};font-size:.82rem;font-weight:600;}}
    .research-card-value {{color:{text};font-size:1.55rem;font-weight:800;line-height:1.4;}}
    .research-card-icon {{color:#14934c;font-size:1.1rem;}}
    .jaco-hero {{position:relative;overflow:hidden;display:grid;grid-template-columns:minmax(0,1.1fr) minmax(240px,.9fr);gap:2rem;align-items:center;min-height:350px;padding:2.8rem 3rem;border-radius:22px;background:radial-gradient(circle at 78% 25%,#187549 0%,#05452f 35%,#002f24 76%);color:#fff;box-shadow:0 20px 45px #073e2428;}}
    .jaco-hero:after {{content:'';position:absolute;right:-70px;bottom:-175px;width:600px;height:320px;border:2px solid #7ef7694d;border-radius:50%;transform:rotate(-20deg);}}
    .jaco-hero h1 {{font-size:clamp(2rem,4vw,3.7rem);line-height:1.06;color:#fff;margin:.3rem 0 1rem;max-width:800px;}}
    .jaco-hero h1 span {{color:#91f66b;}}
    .jaco-hero p {{font-size:1.05rem;color:#e1f4e7;max-width:620px;}}
    .jaco-hero-kicker {{font-weight:800;color:#92f571;letter-spacing:.11em;text-transform:uppercase;}}
    .jaco-hero-art {{position:relative;z-index:1;border:2px solid #84eb78;border-radius:26px;min-height:260px;background:linear-gradient(135deg,#96db6c55,#00392388),var(--hero-image,linear-gradient(130deg,#27884b,#013e2b));background-size:cover;background-position:center;box-shadow:0 18px 40px #001e20aa;}}
    .jaco-hero-art span {{position:absolute;left:18px;bottom:18px;padding:.65rem .9rem;border:1px solid #a9f58b;border-radius:12px;background:#003b30cf;color:white;font-weight:700;}}
    .jaco-feature {{background:{surface};border:1px solid {border};border-left:4px solid #19b554;border-radius:17px;padding:1.3rem;min-height:145px;box-shadow:0 12px 25px #0b4f2310;}}
    .jaco-feature strong {{display:block;font-size:1.12rem;color:{text};margin:.3rem 0;}}
    .jaco-feature span {{font-size:1.5rem;}}
    .jaco-feature p {{color:{muted};font-size:.9rem;margin:.25rem 0 0;}}
    .jaco-workspace-title {{background:linear-gradient(90deg,#d9f3e5,#f4faf7);border-left:5px solid #16a453;border-radius:14px;padding:.8rem 1rem;margin-bottom:1rem;}}
    .jaco-workspace-title strong {{font-size:1.3rem;color:#063d2b;}}
    .jaco-workspace-title span {{display:block;color:#486b58;}}
    .jaco-image-label {{height:3.1rem;display:flex;align-items:center;justify-content:center;text-align:center;font-weight:700;color:{text};line-height:1.15;overflow:hidden;}}
    div[data-testid="stVerticalBlockBorderWrapper"] {{background:{surface};border-color:{border};box-shadow:0 8px 20px #0d462216;}}
    @media(max-width:800px) {{.block-container {{padding-left:1rem;padding-right:1rem;}}.research-header {{align-items:flex-start;}}.jaco-hero {{grid-template-columns:1fr;padding:1.8rem;}}}}
    </style>""", unsafe_allow_html=True)


def header(page: str, model: str, dataset: str, status: str) -> None:
    st.markdown(f'<div class="research-header"><div><div class="research-kicker">Coconut AI Research Platform</div><div class="research-header-title">{html.escape(page)}</div></div><div class="research-header-meta">Model: {html.escape(model)} &nbsp; · &nbsp; Dataset: {html.escape(dataset)} &nbsp; · &nbsp; <span class="research-status">{html.escape(status)}</span></div></div>', unsafe_allow_html=True)


def section(title: str, caption: str | None = None) -> None:
    st.subheader(title)
    if caption: st.caption(caption)


def metric_card(icon: str, title: str, value: str, help_text: str) -> None:
    st.markdown(f'<div class="research-card" title="{html.escape(help_text,quote=True)}"><div class="research-card-icon">{html.escape(icon)}</div><div class="research-card-title">{html.escape(title)}</div><div class="research-card-value">{html.escape(str(value))}</div></div>', unsafe_allow_html=True)


def status_badge(status: str) -> None:
    colors={'PASS':'green','FAIL':'red','REVIEW':'orange','NOT EVALUATED':'gray'}
    st.badge(status,color=colors.get(status,'blue'))
