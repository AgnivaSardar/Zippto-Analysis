import os
import re
import time

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st
from google import genai

st.set_page_config(
    page_title="Zippto Night Owl — Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

is_dark = st.session_state.dark_mode

ALL_BANDS = ["00:00-01:00", "01:00-02:00", "02:00-03:00", "03:00-04:00", "06:00-22:00", "22:00-24:00"]
NIGHT_BANDS = ["00:00-01:00", "01:00-02:00", "02:00-03:00", "03:00-04:00"]
DAY_BANDS = ["06:00-22:00", "22:00-24:00"]
STORE_NIGHT_COST = 2300.0
PROFIT_COLOR = "#34D399" if is_dark else "#059669"
LOSS_COLOR = "#FB7185" if is_dark else "#E11D48"
PRIMARY_BLUE = "#6366F1" if is_dark else "#4F46E5"
ACCENT_CYAN = "#22D3EE" if is_dark else "#0891B2"
ACCENT_AMBER = "#FBBF24" if is_dark else "#D97706"
ACCENT_VIOLET = "#A78BFA" if is_dark else "#7C3AED"
SLATE_GRAY = "#94A3B8" if is_dark else "#64748B"
TEXT_COLOR = "#F8FAFC" if is_dark else "#0F172A"
MUTED_COLOR = "#CBD5E1" if is_dark else "#334155"
GRID_COLOR = "#1E293B" if is_dark else "#CBD5E1"
AXIS_LINE_COLOR = "#334155" if is_dark else "#94A3B8"
PLOTLY_TEMPLATE = "plotly_dark" if is_dark else "plotly_white"
CITY_COLORS = {
    "Bengaluru": "#6366F1" if is_dark else "#4F46E5",
    "Mumbai": "#22D3EE" if is_dark else "#0891B2",
    "Gurugram": "#FBBF24" if is_dark else "#D97706",
    "Hyderabad": "#F472B6" if is_dark else "#DB2777",
}
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash"]
FORBIDDEN_SQL_RE = re.compile(r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|COPY)\b", re.IGNORECASE)


def apply_theme_css(dark: bool) -> None:
    """Inject clean Day (Light-Gray) or Night (Dark) CSS while keeping Streamlit toolbar options hidden."""
    if dark:
        theme_css = """
        :root, .stApp {
            --background-color: #070B14;
            --secondary-background-color: #111827;
            --text-color: #F8FAFC;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background: radial-gradient(circle at top right, #111B33 0%, #070B14 55%) !important;
            color: #F8FAFC !important;
        }
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
            background: linear-gradient(180deg, #0D1424 0%, #090E1A 100%) !important;
            border-right: 1px solid #1E293B;
            color: #F8FAFC !important;
        }
        h1, h2, h3, h4,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stSlider"] label,
        [data-testid="stRadio"] label,
        [data-testid="stRadio"] p,
        [data-testid="stRadio"] span,
        label[data-baseweb="checkbox"] span,
        label[data-baseweb="checkbox"] div {
            color: #F1F5F9 !important;
        }
        [data-testid="stMarkdownContainer"] code {
            background-color: #1E293B !important;
            color: #F1F5F9 !important;
        }
        button[data-baseweb="tab"] p { color: #94A3B8 !important; }
        button[data-baseweb="tab"][aria-selected="true"] p { color: #60A5FA !important; }
        .stApp [data-testid="stSelectbox"] .react-aria-ComboBox,
        .stApp [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
        .stApp [data-testid="stSelectbox"] div[role="group"],
        .stApp [data-testid="stSelectbox"] input[role="combobox"],
        .stApp [data-testid="stSelectbox"] button[aria-label="Open"],
        .stApp [data-testid="stSelectbox"] [data-baseweb="select"],
        .stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        .stApp [data-testid="stSelectbox"] [data-baseweb="select"] div,
        .stApp [data-testid="stSelectbox"] [data-baseweb="select"] input,
        .stApp [data-baseweb="select"] > div,
        [data-baseweb="select"],
        [data-baseweb="select"] > div,
        [data-baseweb="select"] > div > div,
        [data-baseweb="input"],
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        [data-baseweb="base-input"] > div,
        [data-baseweb="base-input"] input,
        [data-testid="stTextInput"] > div > div,
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] > div > div,
        [data-testid="stChatInput"] textarea {
            background-color: #161B22 !important;
            color: #F1F5F9 !important;
            border-color: #334155 !important;
        }
        [data-testid="stSelectbox"] input[role="combobox"],
        [data-testid="stSelectbox"] [data-baseweb="select"] span,
        [data-testid="stSelectbox"] [data-baseweb="select"] div,
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="input"] input,
        [data-testid="stChatInput"] textarea::placeholder {
            color: #F1F5F9 !important;
            -webkit-text-fill-color: #F1F5F9 !important;
        }
        [data-testid="stSelectbox"] button[aria-label="Open"] svg,
        [data-testid="stTabs"] button svg,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"] button {
            background-color: transparent !important;
            color: #F1F5F9 !important;
            fill: #F1F5F9 !important;
        }
        [data-baseweb="select"] svg {
            fill: #F1F5F9 !important;
            color: #F1F5F9 !important;
        }
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="popover"] ul,
        [data-baseweb="popover"] li,
        [data-baseweb="menu"],
        [data-baseweb="menu"] div,
        ul[role="listbox"],
        ul[role="listbox"] li,
        [role="option"] {
            background-color: #161B22 !important;
            color: #F1F5F9 !important;
        }
        [role="option"]:hover,
        ul[role="listbox"] li:hover {
            background-color: #1E293B !important;
        }
        [data-testid="stBaseButton-pills"],
        [data-testid="stBaseButton-segmented_control"],
        [data-testid="stButtonGroup"] button,
        [data-testid="stBaseButton-secondary"] {
            background-color: #1E293B !important;
            color: #E2E8F0 !important;
            border: 1px solid #334155 !important;
        }
        [data-testid="stBaseButton-pills"] p,
        [data-testid="stBaseButton-segmented_control"] p,
        [data-testid="stButtonGroup"] button p,
        [data-testid="stBaseButton-secondary"] p {
            color: #E2E8F0 !important;
        }
        [data-testid="stBaseButton-pillsActive"],
        [data-testid="stBaseButton-segmented_controlActive"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"] {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: 1px solid #3B82F6 !important;
        }
        [data-testid="stBaseButton-pillsActive"] p,
        [data-testid="stBaseButton-segmented_controlActive"] p,
        [data-testid="stButtonGroup"] button[aria-checked="true"] p,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] p {
            color: #FFFFFF !important;
        }
        div[data-testid="stMetric"],
        div[data-testid="metric-container"] {
            background: linear-gradient(180deg, #131C31 0%, #0F172A 100%) !important;
            border: 1px solid rgba(99, 102, 241, 0.28) !important;
            border-top: 3px solid #6366F1 !important;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.42);
            padding: 12px 16px;
            border-radius: 12px;
        }
        div[data-testid="stMetricValue"] { font-size: 1.42rem; font-weight: 700; color: #F8FAFC !important; }
        div[data-testid="stMetricLabel"] p { font-size: 0.85rem; color: #CBD5E1 !important; }
        div[data-testid="stMetricDelta"] {
            background-color: #1E293B !important;
            color: #93C5FD !important;
            border: 1px solid #4F46E5;
            padding: 2px 9px;
            border-radius: 999px;
        }
        div[data-testid="stMetricDelta"] *,
        div[data-testid="stMetricDelta"] div {
            color: #93C5FD !important;
            -webkit-text-fill-color: #93C5FD !important;
        }
        div[data-testid="stMetricDelta"] svg {
            fill: #93C5FD !important;
            stroke: #93C5FD !important;
        }
        [data-testid="stDataFrame"] {
            filter: invert(0.91) hue-rotate(180deg);
            border-radius: 8px;
        }
        [data-testid="stTable"] table,
        [data-testid="stTable"] th,
        [data-testid="stTable"] td {
            background-color: #161B22 !important;
            color: #F1F5F9 !important;
            border-color: #30363D !important;
        }
        [data-testid="stChatMessage"] {
            background-color: #161B22 !important;
            border: 1px solid #30363D;
            border-radius: 10px;
        }
        [data-testid="stChatInput"] button svg {
            fill: #93C5FD !important;
            color: #93C5FD !important;
        }
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stThumbValue"] {
            color: #CBD5E1 !important;
        }
        [data-testid="stExpander"],
        [data-testid="stCodeBlock"] pre {
            background-color: #161B22 !important;
            color: #F1F5F9 !important;
            border-color: #30363D !important;
        }
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="stExpandSidebarButton"] svg {
            fill: #F1F5F9 !important;
            color: #F1F5F9 !important;
        }
        .gist-note {
            background: linear-gradient(90deg, #162038 0%, #0F172A 100%);
            border-left: 4px solid #6366F1;
            border-top: 1px solid rgba(99, 102, 241, 0.22);
            color: #E2E8F0;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 0.83rem;
            line-height: 1.44;
            margin: 4px 0 14px 0;
        }
        """
    else:
        theme_css = """
        .stApp, [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #EEF2FF 0%, #F1F5F9 45%, #ECFEFF 100%) !important;
            color: #0F172A;
        }
        [data-testid="stHeader"] {
            background-color: transparent !important;
        }
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
            background: linear-gradient(180deg, #E2E8F0 0%, #EDF2F7 100%) !important;
            border-right: 1px solid #CBD5E1;
            color: #0F172A;
        }
        h1, h2, h3, h4,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stSlider"] label,
        label[data-baseweb="checkbox"] span,
        label[data-baseweb="checkbox"] div {
            color: #0F172A !important;
        }
        [data-testid="stMarkdownContainer"] code {
            background-color: #CBD5E1 !important;
            color: #0F172A !important;
            padding: 1px 5px;
            border-radius: 4px;
        }
        button[data-baseweb="tab"] p { color: #475569 !important; }
        button[data-baseweb="tab"][aria-selected="true"] p { color: #2563EB !important; }
        [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
        [data-testid="stSelectbox"] input[role="combobox"],
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] > div {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-testid="stBaseButton-pills"],
        [data-testid="stBaseButton-segmented_control"],
        [data-testid="stButtonGroup"] button,
        [data-testid="stBaseButton-secondary"] {
            background-color: #F1F5F9 !important;
            color: #1E293B !important;
            border: 1px solid #CBD5E1 !important;
        }
        [data-testid="stBaseButton-pills"] p,
        [data-testid="stBaseButton-segmented_control"] p,
        [data-testid="stButtonGroup"] button p,
        [data-testid="stBaseButton-secondary"] p {
            color: #1E293B !important;
        }
        [data-testid="stBaseButton-pillsActive"],
        [data-testid="stBaseButton-segmented_controlActive"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"] {
            background: linear-gradient(90deg, #4F46E5 0%, #2563EB 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid #4338CA !important;
            box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
        }
        [data-testid="stBaseButton-pillsActive"] p,
        [data-testid="stBaseButton-segmented_controlActive"] p,
        [data-testid="stButtonGroup"] button[aria-checked="true"] p,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] p {
            color: #FFFFFF !important;
        }
        div[data-testid="stMetric"],
        div[data-testid="metric-container"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-top: 3px solid #4F46E5 !important;
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.06);
            padding: 12px 16px;
            border-radius: 12px;
        }
        div[data-testid="stMetricValue"] { font-size: 1.42rem; font-weight: 700; color: #0F172A !important; }
        div[data-testid="stMetricLabel"] p { font-size: 0.85rem; color: #334155 !important; }
        div[data-testid="stMetricDelta"] {
            background-color: #E0E7FF !important;
            color: #3730A3 !important;
            border: 1px solid #C7D2FE;
            padding: 2px 9px;
            border-radius: 999px;
        }
        div[data-testid="stMetricDelta"] * { color: #3730A3 !important; }
        div[data-testid="stMetricDelta"] svg { fill: #3730A3 !important; }
        [data-testid="stTable"] table,
        [data-testid="stTable"] th,
        [data-testid="stTable"] td {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-testid="stChatMessage"] {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
        }
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="stExpandSidebarButton"] svg {
            fill: #0F172A !important;
            color: #0F172A !important;
        }
        .gist-note {
            background: linear-gradient(90deg, #EEF2FF 0%, #FFFFFF 100%);
            border-left: 4px solid #4F46E5;
            border-top: 1px solid #E0E7FF;
            color: #1E293B;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 0.83rem;
            line-height: 1.44;
            margin: 4px 0 14px 0;
        }
        """

    toggle_css = """
    label[data-baseweb="checkbox"] {
        background-color: rgba(148, 163, 184, 0.22);
        border: 1px solid rgba(100, 116, 139, 0.45);
        padding: 6px 12px;
        border-radius: 999px;
    }
    label[data-baseweb="checkbox"] > div:first-child {
        background-color: #64748B !important;
        border: 1px solid #475569 !important;
    }
    label[data-baseweb="checkbox"][aria-checked="true"] > div:first-child,
    label[data-baseweb="checkbox"] input:checked + div {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
    }
    """

    st.markdown(
        f"""
        <style>
        [data-testid="stToolbarActions"],
        [data-testid="stMainMenu"],
        [data-testid="stStatusWidget"],
        [data-testid="stDecoration"],
        #MainMenu,
        .stDeployButton,
        footer {{
            display: none !important;
            visibility: hidden !important;
        }}
        .block-container {{ padding-top: 3.1rem; padding-bottom: 2rem; }}
        section[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
        {theme_css}
        {toggle_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_theme_css(is_dark)


def render_gist(text: str) -> None:
    """Render a concise 2-3 line inference gist directly below a chart or table."""
    st.markdown(f"<div class='gist-note'>{text}</div>", unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 370, show_legend: bool = True) -> go.Figure:
    """Apply consistent Day/Night styling across all Plotly charts."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=TEXT_COLOR),
        margin=dict(t=42, b=32, l=56, r=24),
        showlegend=show_legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0,
            title_text="", font=dict(color=TEXT_COLOR),
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS_LINE_COLOR, tickfont=dict(color=MUTED_COLOR), title_font=dict(color=TEXT_COLOR))
    fig.update_yaxes(gridcolor=GRID_COLOR, gridwidth=1, zerolinecolor=SLATE_GRAY, tickfont=dict(color=MUTED_COLOR), title_font=dict(color=TEXT_COLOR))
    return fig


def style_3d_fig(
    fig: go.Figure,
    x_title: str,
    y_title: str,
    z_title: str,
    height: int = 440,
    eye: dict | None = None,
    aspect: dict | None = None,
) -> go.Figure:
    """Apply consistent high-contrast Day/Night 3D scene styling."""
    wall_bg = "rgba(17, 24, 39, 0.72)" if is_dark else "rgba(226, 232, 240, 0.60)"
    scene_grid = "#334155" if is_dark else "#CBD5E1"
    axis_base = dict(
        showbackground=True,
        backgroundcolor=wall_bg,
        gridcolor=scene_grid,
        zerolinecolor=SLATE_GRAY,
        linecolor=AXIS_LINE_COLOR,
        tickfont=dict(color=MUTED_COLOR, size=10),
        title=dict(font=dict(color=TEXT_COLOR, size=11)),
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        dragmode="turntable",
        font=dict(family="Inter, Segoe UI, sans-serif", size=11, color=TEXT_COLOR),
        margin=dict(t=32, b=12, l=8, r=8),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0,
            title_text="", font=dict(color=TEXT_COLOR),
        ),
        scene=dict(
            xaxis=dict(**axis_base, title_text=x_title),
            yaxis=dict(**axis_base, title_text=y_title),
            zaxis=dict(**axis_base, title_text=z_title),
            aspectmode="manual",
            aspectratio=aspect or dict(x=1.35, y=1.0, z=0.82),
            camera=dict(eye=eye or dict(x=1.45, y=-1.65, z=1.05)),
        ),
    )
    return fig


@st.cache_data
def load_data():
    """Load cleaned delivered orders (memory-optimized), stores, experiment assignments, and store-night spine."""
    orders = pd.read_parquet("cleaned_data/orders_delivered.parquet")
    for col in ["city", "store_id", "rider_id", "hour_band", "experiment_group", "promo_code", "date_ist"]:
        orders[col] = orders[col].astype("category")
    for col in ["hour_ist", "week_num", "promised_minutes"]:
        orders[col] = orders[col].astype("int16")
    for col in ["discount", "delivery_fee", "delivered_minutes", "rider_cost_per_order", "packaging_cost"]:
        orders[col] = orders[col].astype("float32")

    stores = pd.read_csv("cleaned_data/stores.csv")
    exp = pd.read_csv("cleaned_data/experiment_assignment.csv")

    sl_dates = sorted(orders.loc[orders["since_launch"], "date_ist"].unique())
    night_stores = stores[stores["night_enabled"] == True][["store_id", "city"]].copy()
    store_nights = night_stores.merge(pd.DataFrame({"date_ist": sl_dates}), how="cross")
    store_nights["night_store_cost"] = STORE_NIGHT_COST

    sn_agg = (
        orders.loc[orders["since_launch"] & orders["is_night"]]
        .groupby(["store_id", "date_ist"], as_index=False, observed=True)
        .agg(
            night_orders=("order_id", "count"),
            night_gmv=("gmv", "sum"),
            night_var_margin=("var_margin", "sum"),
        )
    )
    store_nights = store_nights.merge(sn_agg, on=["store_id", "date_ist"], how="left").fillna(0)
    store_nights["night_cm"] = store_nights["night_var_margin"] - store_nights["night_store_cost"]
    store_nights["week_num"] = (
        (pd.to_datetime(store_nights["date_ist"]) - pd.Timestamp("2026-08-03")).dt.days // 7
    ) + 1
    return orders, stores, exp, store_nights


def compute_fixed_store_cost(
    stores_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    cities: list[str],
    hour_bands: list[str],
    weeks: list[int],
    exp_groups: list[str],
    period: str,
) -> float:
    """Allocate ₹2,300 per night-enabled store per night across active cities, weeks, night hours, and experiment share."""
    if period == "Pre-Launch (Weeks 1–8)":
        return 0.0
    post_weeks = [w for w in weeks if w >= 9]
    selected_night_bands = [b for b in hour_bands if b in NIGHT_BANDS]
    if not post_weeks or not selected_night_bands or not cities or not exp_groups:
        return 0.0
    n_night_stores = int(stores_df[stores_df["city"].isin(cities)]["night_enabled"].sum())
    exp_share = exp_df["experiment_group"].isin(exp_groups).mean()
    return n_night_stores * (len(post_weeks) * 7) * (STORE_NIGHT_COST / 4.0) * len(selected_night_bands) * float(exp_share)


def generate_sql_with_fallback(client: genai.Client, prompt: str) -> str:
    """Call Gemini with model fallback, dynamic model discovery, and backoff on transient errors."""
    candidates = list(GEMINI_MODELS)
    try:
        discovered = []
        for m in client.models.list():
            name = getattr(m, "name", "")
            short = name.replace("models/", "")
            methods = getattr(m, "supported_generation_methods", None) or getattr(m, "supported_actions", None) or []
            if "gemini" in short and "flash" in short and (not methods or "generateContent" in methods):
                if short not in candidates and "2.0" not in short and "2.5-flash-lite" not in short:
                    discovered.append(short)
        candidates.extend(discovered[:4])
    except Exception:
        pass

    last_err = None
    for model_name in candidates:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                return resp.text or ""
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                break
    raise RuntimeError(f"All Gemini models failed ({last_err})")


AI_COLUMN_LABELS = {
    "city": "City",
    "store_id": "Store ID",
    "customer_id": "Customer ID",
    "rider_id": "Rider ID",
    "order_id": "Order ID",
    "week_num": "Week Number",
    "hour_ist": "Hour (IST)",
    "hour_band": "Hour Band (IST)",
    "date_ist": "Date (IST)",
    "experiment_group": "Experiment Group",
    "night_enabled": "Night Enabled",
    "is_night": "Night Order",
    "since_launch": "Since Launch",
    "orders": "Orders",
    "total_orders": "Total Orders",
    "night_orders": "Night Orders",
    "gmv": "GMV (₹)",
    "total_gmv": "Total GMV (₹)",
    "night_gmv": "Night GMV (₹)",
    "total_night_gmv": "Total Night GMV (₹)",
    "net_gmv": "Net GMV (₹)",
    "aov": "Average Order Value (₹)",
    "night_aov": "Night Average Order Value (₹)",
    "day_aov": "Day Average Order Value (₹)",
    "avg_order_value": "Average Order Value (₹)",
    "on_time_pct": "On-Time %",
    "ontime_pct": "On-Time %",
    "refund_amt": "Refund Amount (₹)",
    "refund_rate": "Refund Rate (%)",
    "refund_rate_pct": "Refund Rate (%)",
    "refund_pct": "Refund Rate (%)",
    "discount": "Discount (₹)",
    "avg_discount": "Average Discount (₹)",
    "delivery_fee": "Delivery Fee (₹)",
    "net_revenue": "Net Revenue (₹)",
    "packaging_cost": "Packaging Cost (₹)",
    "rider_cost_per_order": "Rider Cost per Order (₹)",
    "var_margin": "Variable Margin (₹)",
    "night_var_margin": "Night Variable Margin (₹)",
    "night_store_cost": "Night Store Cost (₹)",
    "night_cm": "Night Contribution Margin (₹)",
    "cm_per_order": "Contribution Margin per Order (₹)",
    "repeat_rate": "Repeat Rate (%)",
    "repeat_pct": "Repeat Rate (%)",
    "orders_per_user": "Orders per User",
}

_TOKEN_EXPANSIONS = {
    "aov": "Average Order Value",
    "gmv": "GMV",
    "cm": "Contribution Margin",
    "var": "Variable",
    "rev": "Revenue",
    "pct": "%",
    "avg": "Average",
    "tot": "Total",
    "amt": "Amount",
    "num": "Number",
    "id": "ID",
    "ist": "IST",
    "po": "per Order",
    "disc": "Discount",
    "deliv": "Delivery",
    "on-time": "On-Time",
}


def format_ai_table_headers(res_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw snake_case SQL column names into exact, human-readable business headers."""
    renamed = {}
    for col in res_df.columns:
        key = str(col).strip()
        low = key.lower()
        if low in AI_COLUMN_LABELS:
            renamed[col] = AI_COLUMN_LABELS[low]
        elif "_" in key or key.islower():
            parts = low.replace("on_time", "on-time").split("_")
            words = [_TOKEN_EXPANSIONS.get(p, p.capitalize()) for p in parts if p]
            label = " ".join(words).replace(" %", " (%)")
            renamed[col] = label
    return res_df.rename(columns=renamed)


@st.cache_data
def run_ab_suite(_orders_df: pd.DataFrame, _exp_df: pd.DataFrame):
    """Compute randomisation checks, ITT experiment metrics with 95% CIs, weekly novelty lift, and daytime halo DiD."""
    orders_df = _orders_df
    exp_df = _exp_df
    grp_counts = exp_df["experiment_group"].value_counts()
    chi2_srm, p_srm = stats.chisquare([grp_counts["free_delivery"], grp_counts["control"]])

    pre = (
        orders_df[~orders_df["since_launch"]]
        .groupby("customer_id", as_index=False)
        .agg(pre_orders=("order_id", "count"), pre_gmv=("gmv", "sum"))
    )
    u_pre = exp_df.merge(pre, on="customer_id", how="left").fillna(0)
    t_pre = u_pre[u_pre["experiment_group"] == "free_delivery"]
    c_pre = u_pre[u_pre["experiment_group"] == "control"]
    _, p_pre_ord = stats.ttest_ind(t_pre["pre_orders"], c_pre["pre_orders"], equal_var=False)
    _, p_pre_gmv = stats.ttest_ind(t_pre["pre_gmv"], c_pre["pre_gmv"], equal_var=False)

    sl = orders_df[orders_df["since_launch"]]
    sl_night = sl[sl["is_night"]]
    post_night = sl_night.groupby("customer_id", as_index=False).agg(
        night_orders=("order_id", "count"),
        night_gmv=("gmv", "sum"),
        night_var_margin=("var_margin", "sum"),
    )
    u_post = exp_df.merge(post_night, on="customer_id", how="left").fillna(0)
    u_post["converted"] = (u_post["night_orders"] > 0).astype(int)

    def row_stats(col: str, frame: pd.DataFrame, label: str, fmt: str = "num"):
        t = frame.loc[frame["experiment_group"] == "free_delivery", col]
        c = frame.loc[frame["experiment_group"] == "control", col]
        diff = t.mean() - c.mean()
        se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
        ci_low, ci_high = diff - 1.96 * se, diff + 1.96 * se
        _, p_val = stats.ttest_ind(t, c, equal_var=False)
        lift_pct = 100.0 * diff / c.mean()
        return {
            "Metric": label,
            "Control": round(float(c.mean()), 4),
            "Free Delivery": round(float(t.mean()), 4),
            "Absolute Difference": round(float(diff), 4),
            "Lift (%)": round(float(lift_pct), 2),
            "95% Confidence Interval": f"[{ci_low:.4f}, {ci_high:.4f}]" if fmt == "num" else f"[₹{ci_low:.2f}, ₹{ci_high:.2f}]",
            "p-value": round(float(p_val), 4),
        }

    itt_df = pd.DataFrame([
        row_stats("converted", u_post, "Night Conversion Rate"),
        row_stats("night_orders", u_post, "Night Orders per Assigned User"),
        row_stats("night_var_margin", u_post, "Night Variable Margin per Assigned User (₹)", "inr"),
        row_stats("gmv", sl_night, "Night Average Order Value (₹)", "inr"),
        row_stats("var_margin", sl_night, "Night Variable Margin per Order (₹)", "inr"),
    ])

    wk = (
        sl_night.groupby(["week_num", "experiment_group"], as_index=False, observed=True)["order_id"]
        .count()
        .rename(columns={"order_id": "night_orders"})
    )
    wk["assigned_users"] = wk["experiment_group"].map(grp_counts).astype(float)
    wk["orders_per_user"] = wk["night_orders"] / wk["assigned_users"]
    wk_piv = wk.pivot(index="week_num", columns="experiment_group", values="orders_per_user").reset_index()
    wk_piv["lift_pct"] = 100.0 * (wk_piv["free_delivery"] - wk_piv["control"]) / wk_piv["control"]

    pre_day = orders_df[(~orders_df["since_launch"]) & (~orders_df["is_night"])].groupby("customer_id")["order_id"].count().rename("pre_day")
    post_day = orders_df[(orders_df["since_launch"]) & (~orders_df["is_night"])].groupby("customer_id")["order_id"].count().rename("post_day")
    halo = exp_df.merge(pre_day, on="customer_id", how="left").merge(post_day, on="customer_id", how="left").fillna(0)
    halo["did"] = halo["post_day"] - halo["pre_day"]
    t_pre_day = halo.loc[halo["experiment_group"] == "free_delivery", "pre_day"].mean()
    t_post_day = halo.loc[halo["experiment_group"] == "free_delivery", "post_day"].mean()
    c_pre_day = halo.loc[halo["experiment_group"] == "control", "pre_day"].mean()
    c_post_day = halo.loc[halo["experiment_group"] == "control", "post_day"].mean()
    t_did = halo.loc[halo["experiment_group"] == "free_delivery", "did"]
    c_did = halo.loc[halo["experiment_group"] == "control", "did"]
    _, p_halo = stats.ttest_ind(t_did, c_did, equal_var=False)

    halo_summary = pd.DataFrame([{
        "Control Pre-Launch": round(float(c_pre_day), 4),
        "Control Post-Launch": round(float(c_post_day), 4),
        "Control Change": round(float(c_did.mean()), 4),
        "Free Delivery Pre-Launch": round(float(t_pre_day), 4),
        "Free Delivery Post-Launch": round(float(t_post_day), 4),
        "Free Delivery Change": round(float(t_did.mean()), 4),
        "Difference-in-Differences": round(float(t_did.mean() - c_did.mean()), 4),
        "p-value": round(float(p_halo), 4),
    }])
    halo_plot = pd.DataFrame([
        {"Experiment Group": "Control", "Period": "Pre-Launch (Weeks 1–8)", "Daytime Orders per User": c_pre_day},
        {"Experiment Group": "Control", "Period": "Post-Launch (Weeks 9–16)", "Daytime Orders per User": c_post_day},
        {"Experiment Group": "Free Delivery", "Period": "Pre-Launch (Weeks 1–8)", "Daytime Orders per User": t_pre_day},
        {"Experiment Group": "Free Delivery", "Period": "Post-Launch (Weeks 9–16)", "Daytime Orders per User": t_post_day},
    ])

    _, p_mw = stats.mannwhitneyu(
        u_post.loc[u_post["experiment_group"] == "free_delivery", "night_orders"],
        u_post.loc[u_post["experiment_group"] == "control", "night_orders"],
        alternative="two-sided",
    )
    fd_fee = float(sl_night.loc[sl_night["experiment_group"] == "free_delivery", "delivery_fee"].mean())
    ctrl_fee = float(sl_night.loc[sl_night["experiment_group"] == "control", "delivery_fee"].mean())
    fd_ot = float(100.0 * sl_night.loc[sl_night["experiment_group"] == "free_delivery", "on_time"].mean())
    ctrl_ot = float(100.0 * sl_night.loc[sl_night["experiment_group"] == "control", "on_time"].mean())
    city_arm = sl.groupby(["city", "experiment_group"], observed=True)["customer_id"].nunique().unstack(fill_value=0)
    city_fd_share = 100.0 * city_arm["free_delivery"] / (city_arm["free_delivery"] + city_arm["control"])

    u_city_cnt = (
        orders_df.drop_duplicates("customer_id")[["customer_id", "city"]]
        .merge(exp_df, on="customer_id", how="inner")
        .groupby(["city", "experiment_group"], observed=True)["customer_id"]
        .count()
        .rename("users")
    )
    cw = (
        sl_night.groupby(["city", "week_num", "experiment_group"], as_index=False, observed=True)["order_id"]
        .count()
        .rename(columns={"order_id": "n"})
        .merge(u_city_cnt, on=["city", "experiment_group"], how="left")
    )
    cw["opu"] = cw["n"] / cw["users"]
    cw_piv = cw.pivot(index=["city", "week_num"], columns="experiment_group", values="opu").reset_index()
    cw_piv["lift_pct"] = 100.0 * (cw_piv["free_delivery"] - cw_piv["control"]) / cw_piv["control"]

    return {
        "srm": (int(grp_counts["free_delivery"]), int(grp_counts["control"]), float(chi2_srm), float(p_srm)),
        "pre_balance": (float(p_pre_ord), float(p_pre_gmv)),
        "diagnostics": (float(p_mw), fd_fee, ctrl_fee, fd_ot, ctrl_ot, float(city_fd_share.min()), float(city_fd_share.max())),
        "itt": itt_df,
        "weekly": wk_piv,
        "city_weekly": cw_piv,
        "halo_summary": halo_summary,
        "halo_plot": halo_plot,
    }


orders, stores, exp, store_nights = load_data()
ALL_CITIES = sorted(orders["city"].unique())

# --- MODERN SIDEBAR FILTERS ---
with st.sidebar:
    st.markdown("### Filters")
    period = st.segmented_control(
        "Period",
        ["Since Launch", "All 16 Weeks", "Pre-Launch"],
        default="Since Launch",
    ) or "Since Launch"

    window_focus = st.segmented_control(
        "Time Window",
        ["All Hours", "Night (00–04)", "Day (04–24)"],
        default="All Hours",
    ) or "All Hours"

    chart_mode = st.segmented_control(
        "Chart View",
        ["2D", "3D"],
        default="2D",
    ) or "2D"

    st.divider()
    cities = st.pills(
        "Cities",
        ALL_CITIES,
        selection_mode="multi",
        default=ALL_CITIES,
    )

    default_bands = NIGHT_BANDS if window_focus == "Night (00–04)" else (
        DAY_BANDS if window_focus == "Day (04–24)" else ALL_BANDS
    )
    hour_bands = st.pills(
        "Hour Bands (IST)",
        ALL_BANDS,
        selection_mode="multi",
        default=default_bands,
        key=f"hb_{window_focus}",
    )

    default_wk_range = (9, 16) if period == "Since Launch" else ((1, 8) if period == "Pre-Launch" else (1, 16))
    wk_start, wk_end = st.slider(
        "Week Range",
        min_value=1,
        max_value=16,
        value=default_wk_range,
        key=f"wk_{period}",
    )
    weeks = list(range(wk_start, wk_end + 1))

    exp_groups = st.pills(
        "Experiment Group",
        ["free_delivery", "control"],
        selection_mode="multi",
        default=["free_delivery", "control"],
        format_func=lambda g: "Free Delivery" if g == "free_delivery" else "Control",
    )

period_internal = "Since Launch (Weeks 9–16)" if period == "Since Launch" else (
    "Pre-Launch (Weeks 1–8)" if period == "Pre-Launch" else "All 16 Weeks"
)

mask = (
    orders["city"].isin(cities)
    & orders["hour_band"].isin(hour_bands)
    & orders["week_num"].isin(weeks)
    & orders["experiment_group"].isin(exp_groups)
)
if period == "Since Launch":
    mask &= orders["since_launch"]
elif period == "Pre-Launch":
    mask &= ~orders["since_launch"]

df = orders.loc[mask]

st.sidebar.divider()
st.sidebar.metric("Filtered Orders", f"{len(df):,}", f"of {len(orders):,} total")

fixed_store_cost = compute_fixed_store_cost(stores, exp, cities, hour_bands, weeks, exp_groups, period_internal)
post_weeks = [w for w in weeks if w >= 9] if period != "Pre-Launch" else []
selected_night_bands = [b for b in hour_bands if b in NIGHT_BANDS]
exp_share = float(exp["experiment_group"].isin(exp_groups).mean()) if exp_groups else 0.0

hdr_l, hdr_r = st.columns([4.9, 1.9], vertical_alignment="center")
with hdr_l:
    st.title("Zippto Night Owl Analytics")
with hdr_r:
    st.toggle("🌙 Night Mode" if is_dark else "☀️ Day Mode", key="dark_mode")

tab_overview, tab_exp, tab_forecast, tab_chat = st.tabs([
    "Overview & Unit Economics",
    "Experiment Analysis",
    "4-Week Night Demand Forecast",
    "Ask the Data",
])

# ==============================================================================
# TAB 1: OVERVIEW & UNIT ECONOMICS
# ==============================================================================
with tab_overview:
    total_orders = len(df)
    total_gmv = float(df["gmv"].sum())
    total_net_gmv = float(df["net_gmv"].sum())
    total_refund = float(df["refund_amt"].sum())
    refund_rate_pct = (100.0 * total_refund / total_gmv) if total_gmv else 0.0
    night_share_pct = (100.0 * df["is_night"].mean()) if total_orders else 0.0
    aov = float(df["gmv"].mean()) if total_orders else 0.0
    on_time_pct = (100.0 * float(df["on_time"].mean())) if total_orders else 0.0
    cust_cnt = df.groupby("customer_id")["order_id"].count()
    repeat_rate = (100.0 * float((cust_cnt >= 2).mean())) if len(cust_cnt) else 0.0
    cm_per_order = (float(df["var_margin"].sum()) - fixed_store_cost) / total_orders if total_orders else 0.0
    cm_after_refund_po = (float(df["var_margin"].sum()) - 0.22 * total_refund - fixed_store_cost) / total_orders if total_orders else 0.0

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    r1_c1.metric("Orders", f"{total_orders:,}", f"Night Share: {night_share_pct:.2f}%")
    r1_c2.metric("Net GMV (GMV − Refunds)", f"₹{total_net_gmv / 1e6:.2f}M", f"Gross ₹{total_gmv / 1e6:.2f}M · Refund {refund_rate_pct:.2f}%")
    r1_c3.metric("Average Order Value", f"₹{aov:.2f}")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric("Contribution Margin / Order", f"₹{cm_per_order:.2f}", f"Incl. 22% Refund COGS: ₹{cm_after_refund_po:.2f}")
    r2_c2.metric("Repeat Rate", f"{repeat_rate:.2f}%")
    r2_c3.metric("On-Time %", f"{on_time_pct:.2f}%")

    st.divider()

    if total_orders == 0:
        st.warning("No orders match the current filter selection.")
    else:
        col_l, col_r = st.columns(2)
        n_night_stores = int(stores[stores["city"].isin(cities)]["night_enabled"].sum())
        store_cost_per_band = n_night_stores * (len(post_weeks) * 7) * (STORE_NIGHT_COST / 4.0) * exp_share

        with col_l:
            st.subheader("Unit Economics Build-Up per Order")
            merch_gm_po = 0.22 * (df["gmv"] - df["discount"]).mean()
            deliv_fee_po = df["delivery_fee"].mean()
            rider_po = df["rider_cost_per_order"].mean()
            pack_po = df["packaging_cost"].mean()
            store_po = fixed_store_cost / total_orders

            fig_wf = go.Figure(go.Waterfall(
                orientation="v",
                measure=["relative", "relative", "relative", "relative", "relative", "total"],
                x=["Goods Margin (22%)", "Delivery Fee", "Rider Cost", "Packaging Cost", "Night Store Cost", "Contribution Margin"],
                y=[merch_gm_po, deliv_fee_po, -rider_po, -pack_po, -store_po, 0],
                text=[
                    f"+₹{merch_gm_po:.1f}",
                    f"+₹{deliv_fee_po:.1f}",
                    f"-₹{rider_po:.1f}",
                    f"-₹{pack_po:.1f}",
                    f"-₹{store_po:.1f}",
                    f"₹{cm_per_order:.1f}",
                ],
                textposition="outside",
                textfont=dict(color=TEXT_COLOR, size=11),
                connector=dict(line=dict(color=AXIS_LINE_COLOR, width=1.5, dash="dot")),
                increasing=dict(marker=dict(color=PROFIT_COLOR)),
                decreasing=dict(marker=dict(color=LOSS_COLOR)),
                totals=dict(marker=dict(color=PROFIT_COLOR if cm_per_order >= 0 else LOSS_COLOR)),
            ))
            fig_wf.add_hline(y=0, line_dash="dash", line_color="#64748B", line_width=1)
            y_vals = [0, merch_gm_po, merch_gm_po + deliv_fee_po, cm_per_order]
            fig_wf.update_yaxes(range=[min(y_vals) - 28, max(y_vals) + 32], title_text="₹ / Order")
            style_fig(fig_wf, height=370, show_legend=False)
            st.plotly_chart(fig_wf, use_container_width=True)
            render_gist(
                f"Goods margin (₹{merch_gm_po:.1f}) plus delivery fee (₹{deliv_fee_po:.1f}) generate ₹{merch_gm_po + deliv_fee_po:.1f}/order in net revenue. "
                f"Deducting rider (₹{rider_po:.1f}), packaging (₹{pack_po:.1f}), and fixed night store overhead (₹{store_po:.1f}) yields ₹{cm_per_order:.1f}/order contribution margin."
            )

        with col_r:
            st.subheader("Hour-Band Margin vs. Order Volume")
            hb = df.groupby("hour_band", as_index=False, observed=True).agg(
                orders=("order_id", "count"),
                var_margin_tot=("var_margin", "sum"),
            )
            hb["store_cost"] = np.where(hb["hour_band"].isin(NIGHT_BANDS), store_cost_per_band, 0.0)
            hb["cm_per_order"] = (hb["var_margin_tot"] - hb["store_cost"]) / hb["orders"]
            hb["hour_band"] = pd.Categorical(hb["hour_band"], categories=ALL_BANDS, ordered=True)
            hb = hb.sort_values("hour_band")
            hb_colors = [PROFIT_COLOR if v >= 0 else LOSS_COLOR for v in hb["cm_per_order"]]

            fig_hb = make_subplots(specs=[[{"secondary_y": True}]])
            fig_hb.add_trace(
                go.Bar(
                    x=hb["hour_band"].astype(str),
                    y=hb["cm_per_order"],
                    name="CM / Order (₹)",
                    marker=dict(color=hb_colors, line=dict(width=0)),
                    text=[f"₹{v:.1f}" for v in hb["cm_per_order"]],
                    textposition="outside",
                    textfont=dict(color=TEXT_COLOR, size=10.5),
                    cliponaxis=False,
                    customdata=np.stack([hb["orders"], hb["var_margin_tot"] - hb["store_cost"]], axis=-1),
                    hovertemplate="<b>%{x}</b><br>CM / Order: ₹%{y:.2f}<br>Orders: %{customdata[0]:,}<br>Total CM: ₹%{customdata[1]:,.0f}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_hb.add_trace(
                go.Scatter(
                    x=hb["hour_band"].astype(str),
                    y=hb["orders"],
                    name="Order Volume",
                    mode="lines+markers",
                    line=dict(color=ACCENT_CYAN, width=2.8, shape="spline"),
                    marker=dict(size=7, symbol="diamond", color=ACCENT_CYAN, line=dict(color=TEXT_COLOR, width=1)),
                    hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra>Volume</extra>",
                ),
                secondary_y=True,
            )
            fig_hb.add_hline(y=0, line_dash="dash", line_color=SLATE_GRAY, line_width=1)
            hb_min, hb_max = hb["cm_per_order"].min(), hb["cm_per_order"].max()
            hb_span = max(abs(hb_max - hb_min), 30.0)
            fig_hb.update_yaxes(
                range=[min(0.0, hb_min) - 0.25 * hb_span, max(0.0, hb_max) + 0.26 * hb_span],
                title_text="CM / Order (₹)",
                secondary_y=False,
            )
            fig_hb.update_yaxes(
                title_text="Orders", showgrid=False, tickfont=dict(color=ACCENT_CYAN),
                title_font=dict(color=ACCENT_CYAN), secondary_y=True,
            )
            style_fig(fig_hb, height=370, show_legend=True)
            st.plotly_chart(fig_hb, use_container_width=True)
            best_hb_row = hb.sort_values("cm_per_order", ascending=False).iloc[0]
            worst_hb_row = hb.sort_values("cm_per_order", ascending=True).iloc[0]
            render_gist(
                f"Margins track order volume closely: {best_hb_row['hour_band']} earns +₹{best_hb_row['cm_per_order']:.1f}/order ({int(best_hb_row['orders']):,} orders), "
                f"whereas collapsing volume after 01:00 IST sends {worst_hb_row['hour_band']} down to ₹{worst_hb_row['cm_per_order']:.1f}/order."
            )

        col_c1, col_c2 = st.columns(2)
        city_stores = stores.groupby("city")["night_enabled"].sum()

        with col_c1:
            st.subheader("Contribution Margin per Order by City")
            by_city = df.groupby("city", as_index=False, observed=True).agg(
                orders=("order_id", "count"),
                gmv_tot=("gmv", "sum"),
                net_gmv_tot=("net_gmv", "sum"),
                var_margin_tot=("var_margin", "sum"),
            )
            by_city["store_cost"] = (
                by_city["city"].map(city_stores).astype(float)
                * (len(post_weeks) * 7)
                * (STORE_NIGHT_COST / 4.0)
                * len(selected_night_bands)
                * exp_share
            )
            by_city["cm_per_order"] = (by_city["var_margin_tot"] - by_city["store_cost"]) / by_city["orders"]
            by_city = by_city.sort_values("cm_per_order")
            city_colors = [PROFIT_COLOR if v >= 0 else LOSS_COLOR for v in by_city["cm_per_order"]]

            min_v, max_v = by_city["cm_per_order"].min(), by_city["cm_per_order"].max()
            span = max(abs(max_v - min_v), 25.0)
            x_min = min(0.0, min_v) - 0.35 * span
            x_max = max(0.0, max_v) + 0.32 * span

            fig_city = go.Figure(go.Bar(
                x=by_city["cm_per_order"],
                y=by_city["city"],
                orientation="h",
                marker_color=city_colors,
                text=[f"₹{v:.2f}" for v in by_city["cm_per_order"]],
                textposition="auto",
                textfont=dict(color=TEXT_COLOR, size=11),
                cliponaxis=False,
                customdata=by_city["orders"],
                hovertemplate="<b>%{y}</b><br>CM / Order: ₹%{x:.2f}<br>Orders: %{customdata:,}<extra></extra>",
            ))
            fig_city.add_vline(x=0, line_dash="dash", line_color="#64748B", line_width=1)
            fig_city.update_xaxes(range=[x_min, x_max], title_text="₹ / Order")
            fig_city.update_yaxes(automargin=True)
            style_fig(fig_city, height=340, show_legend=False)
            st.plotly_chart(fig_city, use_container_width=True)
            best_c = by_city.iloc[-1]
            worst_c = by_city.iloc[0]
            render_gist(
                f"{best_c['city']} leads unit economics at ₹{best_c['cm_per_order']:.2f}/order ({int(best_c['orders']):,} orders), "
                f"while {worst_c['city']} trails at ₹{worst_c['cm_per_order']:.2f}/order because lower order volume fails to amortize fixed dark-store overhead."
            )

        with col_c2:
            st.subheader("Interactive Net GMV Hierarchy (Click to Zoom)")
            donut_df = by_city.sort_values("net_gmv_tot", ascending=False)
            sb_agg = df.groupby(["city", "is_night"], as_index=False, observed=True).agg(
                net_gmv=("net_gmv", "sum"), orders=("order_id", "count")
            )
            ids, labels, parents, values, cols, custom_ord = [], [], [], [], [], []
            total_root = float(donut_df["net_gmv_tot"].sum())
            ids.append("All"); labels.append("All Cities"); parents.append(""); values.append(total_root)
            cols.append(PRIMARY_BLUE); custom_ord.append(total_orders)
            for _, cr in donut_df.iterrows():
                c_name = cr["city"]
                ids.append(c_name); labels.append(c_name); parents.append("All")
                values.append(float(cr["net_gmv_tot"])); cols.append(CITY_COLORS.get(c_name, PRIMARY_BLUE))
                custom_ord.append(int(cr["orders"]))
            for _, sr in sb_agg.iterrows():
                c_name = sr["city"]
                seg_lbl = "Night (00–04)" if sr["is_night"] else "Day (04–24)"
                ids.append(f"{c_name}|{seg_lbl}"); labels.append(seg_lbl); parents.append(c_name)
                values.append(float(sr["net_gmv"]))
                cols.append(ACCENT_VIOLET if sr["is_night"] else CITY_COLORS.get(c_name, ACCENT_CYAN))
                custom_ord.append(int(sr["orders"]))

            fig_sb = go.Figure(go.Sunburst(
                ids=ids, labels=labels, parents=parents, values=values,
                branchvalues="total",
                marker=dict(colors=cols, line=dict(color="#070B14" if is_dark else "#FFFFFF", width=1.8)),
                insidetextorientation="radial",
                textinfo="label+percent parent",
                customdata=custom_ord,
                hovertemplate="<b>%{label}</b><br>Net GMV: ₹%{value:,.0f} (%{percentRoot:.1%})<br>Orders: %{customdata:,}<extra></extra>",
            ))
            style_fig(fig_sb, height=340, show_legend=False)
            fig_sb.update_layout(margin=dict(t=12, b=12, l=12, r=12))
            st.plotly_chart(fig_sb, use_container_width=True)
            rank_txt = ", ".join(f"{i + 1}. {r['city']} (₹{r['net_gmv_tot'] / 1e6:.2f}M)" for i, (_, r) in enumerate(donut_df.iterrows()))
            top1 = donut_df.iloc[0]
            top2 = donut_df.iloc[1] if len(donut_df) > 1 else top1
            top2_share = 100.0 * (top1["net_gmv_tot"] + (top2["net_gmv_tot"] if len(donut_df) > 1 else 0.0)) / donut_df["net_gmv_tot"].sum()
            render_gist(
                f"Ranked Net GMV (click any city slice to zoom Night vs. Day): {rank_txt}. "
                f"Top {'two hubs' if len(donut_df) > 1 else 'hub'} capture {top2_share:.1f}% of net sales."
            )

        hm_hdr_l, hm_hdr_r = st.columns([4.8, 1.2], vertical_alignment="center")
        with hm_hdr_l:
            st.subheader("Contribution Margin Landscape (City × Hour Band)")
        with hm_hdr_r:
            hm_view = st.segmented_control(
                "View", ["2D", "3D"], default=chart_mode,
                label_visibility="collapsed", key=f"hm_view_{chart_mode}",
            ) or chart_mode

        hm = df.groupby(["city", "hour_band"], as_index=False, observed=True).agg(
            orders=("order_id", "count"),
            var_margin_tot=("var_margin", "sum"),
        )
        hm["store_cost"] = np.where(
            hm["hour_band"].isin(NIGHT_BANDS),
            hm["city"].map(city_stores).astype(float) * (len(post_weeks) * 7) * (STORE_NIGHT_COST / 4.0) * exp_share,
            0.0,
        )
        hm["cm_per_order"] = (hm["var_margin_tot"] - hm["store_cost"]) / hm["orders"]
        active_bands = [b for b in ALL_BANDS if b in hm["hour_band"].unique()]
        hm_piv = hm.pivot(index="city", columns="hour_band", values="cm_per_order").reindex(columns=active_bands)

        if hm_view == "3D":
            fig_3d = go.Figure()
            x_idx = np.arange(len(hm_piv.columns))
            y_idx = np.arange(len(hm_piv.index))
            z_vals = np.nan_to_num(hm_piv.values, nan=0.0)
            if len(y_idx) >= 2 and len(x_idx) >= 2:
                fig_3d.add_trace(go.Surface(
                    x=x_idx, y=y_idx, z=z_vals,
                    colorscale=[[0.0, "#9F1239"], [0.35, "#F43F5E"], [0.5, "#475569"], [0.68, "#10B981"], [1.0, "#047857"]],
                    cmid=0,
                    opacity=0.88,
                    contours=dict(z=dict(show=True, usecolormap=False, color="#E2E8F0", project_z=True)),
                    colorbar=dict(title=dict(text="₹ / Order", font=dict(color=TEXT_COLOR)), tickfont=dict(color=MUTED_COLOR), thickness=12, len=0.72),
                    hoverinfo="skip",
                    showscale=True,
                ))
                fig_3d.add_trace(go.Surface(
                    x=x_idx, y=y_idx, z=np.zeros_like(z_vals),
                    colorscale=[[0, "#64748B"], [1, "#64748B"]],
                    opacity=0.20, showscale=False, hoverinfo="skip", name="Break-Even (₹0)",
                ))
            fig_3d.add_trace(go.Scatter3d(
                x=[list(hm_piv.columns).index(r["hour_band"]) for _, r in hm.iterrows()],
                y=[list(hm_piv.index).index(r["city"]) for _, r in hm.iterrows()],
                z=hm["cm_per_order"],
                mode="markers",
                marker=dict(
                    size=6,
                    color=[PROFIT_COLOR if v >= 0 else LOSS_COLOR for v in hm["cm_per_order"]],
                    line=dict(color=TEXT_COLOR, width=1),
                ),
                customdata=np.stack([hm["city"], hm["hour_band"], hm["orders"]], axis=-1),
                hovertemplate="<b>%{customdata[0]} · %{customdata[1]}</b><br>CM / Order: ₹%{z:.2f}<br>Orders: %{customdata[2]:,}<extra></extra>",
                showlegend=False,
            ))
            style_3d_fig(fig_3d, "Hour Band (IST)", "City", "CM / Order (₹)", height=440, eye=dict(x=1.50, y=-1.60, z=1.08))
            fig_3d.update_layout(scene=dict(
                xaxis=dict(tickvals=list(range(len(hm_piv.columns))), ticktext=list(hm_piv.columns)),
                yaxis=dict(tickvals=list(range(len(hm_piv.index))), ticktext=list(hm_piv.index)),
            ))
            st.plotly_chart(fig_3d, use_container_width=True)
        else:
            fig_hm = go.Figure(go.Heatmap(
                z=hm_piv.values,
                x=list(hm_piv.columns),
                y=list(hm_piv.index),
                colorscale=[[0.0, "#881337"], [0.42, "#E11D48"], [0.5, "#334155"], [0.58, "#10B981"], [1.0, "#064E3B"]],
                zmid=0,
                text=np.where(np.isnan(hm_piv.values), "", np.vectorize(lambda v: f"₹{v:.0f}")(np.nan_to_num(hm_piv.values))),
                texttemplate="%{text}",
                textfont=dict(size=12, color="#F8FAFC"),
                hovertemplate="<b>%{y} · %{x}</b><br>CM / Order: ₹%{z:.2f}<extra></extra>",
                colorbar=dict(title=dict(text="₹ / Order", font=dict(color=TEXT_COLOR)), tickfont=dict(color=MUTED_COLOR), thickness=12),
            ))
            style_fig(fig_hm, height=320, show_legend=False)
            st.plotly_chart(fig_hm, use_container_width=True)

        hm_best = hm.sort_values("cm_per_order", ascending=False).iloc[0]
        hm_worst = hm.sort_values("cm_per_order", ascending=True).iloc[0]
        render_gist(
            f"Daytime windows remain uniformly profitable (peaking at ₹{hm_best['cm_per_order']:.0f}/order in {hm_best['city']} {hm_best['hour_band']}), "
            f"whereas losses intensify after 01:00 IST across every city—bottoming out at ₹{hm_worst['cm_per_order']:.0f}/order in {hm_worst['city']} {hm_worst['hour_band']}."
        )

        st.subheader("Unit Economics Margin Waterfall")
        seg_rep = {bool(seg): 100.0 * float((sub.groupby("customer_id")["order_id"].count() >= 2).mean()) for seg, sub in df.groupby("is_night")}
        wf = df.groupby("is_night", as_index=False).agg(
            orders=("order_id", "count"),
            gmv_tot=("gmv", "sum"),
            net_gmv_tot=("net_gmv", "sum"),
            refund_tot=("refund_amt", "sum"),
            gmv_po=("gmv", "mean"),
            discount_po=("discount", "mean"),
            fee_po=("delivery_fee", "mean"),
            net_rev_po=("net_revenue", "mean"),
            rider_po=("rider_cost_per_order", "mean"),
            pack_po=("packaging_cost", "mean"),
            on_time_pct=("on_time", lambda s: 100.0 * float(s.mean())),
            var_margin_tot=("var_margin", "sum"),
        )
        wf["Segment"] = wf["is_night"].map({True: "Night (00:00–04:00 IST)", False: "Day (04:00–24:00 IST)"})
        wf["order_share_pct"] = 100.0 * wf["orders"] / total_orders
        wf["refund_rate_pct"] = 100.0 * wf["refund_tot"] / wf["gmv_tot"]
        wf["repeat_rate_pct"] = wf["is_night"].map(seg_rep)
        wf["store_cost_tot"] = np.where(wf["is_night"], fixed_store_cost, 0.0)
        wf["store_cost_po"] = wf["store_cost_tot"] / wf["orders"]
        wf["cm_per_order"] = (wf["var_margin_tot"] - wf["store_cost_tot"]) / wf["orders"]
        wf["cm_after_refund_po"] = (wf["var_margin_tot"] - 0.22 * wf["refund_tot"] - wf["store_cost_tot"]) / wf["orders"]
        wf["total_cm"] = wf["var_margin_tot"] - wf["store_cost_tot"]

        wf_disp = wf[[
            "Segment", "orders", "order_share_pct", "gmv_po", "net_gmv_tot", "refund_rate_pct",
            "on_time_pct", "repeat_rate_pct", "net_rev_po", "rider_po", "pack_po",
            "store_cost_po", "cm_per_order", "cm_after_refund_po", "total_cm"
        ]].rename(columns={
            "orders": "Orders",
            "order_share_pct": "Order Share (%)",
            "gmv_po": "Average Order Value (₹)",
            "net_gmv_tot": "Net GMV (₹)",
            "refund_rate_pct": "Refund Rate (%)",
            "on_time_pct": "On-Time %",
            "repeat_rate_pct": "Repeat Rate (%)",
            "net_rev_po": "Net Revenue per Order (₹)",
            "rider_po": "Rider Cost (₹)",
            "pack_po": "Packaging Cost (₹)",
            "store_cost_po": "Night Store Cost (₹)",
            "cm_per_order": "Contribution Margin per Order (₹)",
            "cm_after_refund_po": "CM per Order incl. Refund COGS (₹)",
            "total_cm": "Total Contribution Margin (₹)",
        })
        st.dataframe(wf_disp.round(2), use_container_width=True, hide_index=True)
        wf_n = wf[wf["is_night"] == True]
        wf_d = wf[wf["is_night"] == False]
        if len(wf_n) and len(wf_d):
            rn, rd = wf_n.iloc[0], wf_d.iloc[0]
            render_gist(
                f"Night orders ({rn['order_share_pct']:.2f}% share) deliver higher On-Time % ({rn['on_time_pct']:.2f}% vs {rd['on_time_pct']:.2f}%) and {rn['repeat_rate_pct']:.2f}% repeat rate, "
                f"but fixed store cost (₹{rn['store_cost_po']:.2f}/order), ₹{rn['rider_po']:.2f} rider pay, and {rn['refund_rate_pct']:.2f}% refund rate pull margin to ₹{rn['cm_per_order']:.2f}/order (₹{rn['cm_after_refund_po']:.2f} incl. 22% refund COGS)."
            )
        else:
            only_row = wf.iloc[0]
            render_gist(
                f"{only_row['Segment']} spans {int(only_row['orders']):,} orders ({only_row['refund_rate_pct']:.2f}% refund rate, {only_row['on_time_pct']:.2f}% on-time), "
                f"delivering ₹{only_row['cm_per_order']:.2f} contribution margin per order (₹{only_row['total_cm']:,.0f} total)."
            )

        st.subheader("City → Store Performance Drill-Down")
        drill_city = st.selectbox("City", sorted(df["city"].unique()))
        city_store_base = stores[stores["city"] == drill_city][["store_id", "night_enabled"]].copy()
        store_agg = (
            df[df["city"] == drill_city]
            .groupby("store_id", as_index=False, observed=True)
            .agg(
                orders=("order_id", "count"),
                gmv_tot=("gmv", "sum"),
                aov=("gmv", "mean"),
                on_time_pct=("on_time", lambda s: 100.0 * float(s.mean())),
                var_margin_tot=("var_margin", "sum"),
                var_margin_po=("var_margin", "mean"),
            )
        )
        store_df = city_store_base.merge(store_agg, on="store_id", how="left").fillna(
            {"orders": 0, "gmv_tot": 0.0, "aov": 0.0, "on_time_pct": 0.0, "var_margin_tot": 0.0, "var_margin_po": 0.0}
        )
        per_store_night_cost = (len(post_weeks) * 7) * (STORE_NIGHT_COST / 4.0) * len(selected_night_bands) * exp_share
        store_df["store_cost"] = np.where(store_df["night_enabled"], per_store_night_cost, 0.0)
        store_df["cm_per_order"] = np.where(
            store_df["orders"] > 0,
            (store_df["var_margin_tot"] - store_df["store_cost"]) / store_df["orders"],
            -store_df["store_cost"],
        )
        store_df = store_df.sort_values("cm_per_order", ascending=False)

        store_ord = store_df.sort_values("cm_per_order", ascending=True)
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            s1_l, s1_r = st.columns([4.0, 1.3], vertical_alignment="center")
            with s1_r:
                store_view = st.segmented_control(
                    "View", ["2D", "3D"], default=chart_mode,
                    label_visibility="collapsed", key=f"store_view_{chart_mode}",
                ) or chart_mode
            if store_view == "3D":
                with s1_l:
                    st.markdown("**Store Operations Matrix (Orders × On-Time % × CM/Order)**")
                fig_s_ord = go.Figure()
                for enabled, label, col in [(True, "Night-Enabled", PRIMARY_BLUE), (False, "Day-Only", ACCENT_CYAN)]:
                    sub_s = store_ord[store_ord["night_enabled"] == enabled]
                    if len(sub_s):
                        stem_x, stem_y, stem_z = [], [], []
                        for _, sr in sub_s.iterrows():
                            stem_x.extend([sr["orders"], sr["orders"], None])
                            stem_y.extend([sr["on_time_pct"], sr["on_time_pct"], None])
                            stem_z.extend([0.0, sr["cm_per_order"], None])
                        fig_s_ord.add_trace(go.Scatter3d(
                            x=stem_x, y=stem_y, z=stem_z, mode="lines",
                            line=dict(color=col, width=2), opacity=0.45, showlegend=False, hoverinfo="skip",
                        ))
                        max_gmv = max(float(store_ord["gmv_tot"].max()), 1.0)
                        sz = np.clip(10 + 14 * (sub_s["gmv_tot"] / max_gmv), 9, 24)
                        fig_s_ord.add_trace(go.Scatter3d(
                            x=sub_s["orders"], y=sub_s["on_time_pct"], z=sub_s["cm_per_order"],
                            mode="markers+text",
                            name=label,
                            text=sub_s["store_id"],
                            textposition="top center",
                            textfont=dict(size=9.5, color=TEXT_COLOR),
                            marker=dict(size=sz, color=col, line=dict(color=TEXT_COLOR, width=1.2)),
                            customdata=np.stack([sub_s["aov"], sub_s["gmv_tot"] / 1e6], axis=-1),
                            hovertemplate="<b>%{text}</b><br>Orders: %{x:,}<br>On-Time: %{y:.1f}%<br>CM / Order: ₹%{z:.2f}<br>AOV: ₹%{customdata[0]:.2f} · GMV: ₹%{customdata[1]:.2f}M<extra></extra>",
                        ))
                style_3d_fig(fig_s_ord, "Orders", "On-Time %", "CM / Order (₹)", height=390, eye=dict(x=1.55, y=-1.50, z=0.95))
            else:
                with s1_l:
                    st.markdown("**Orders by Store (Night-Enabled vs Day-Only)**")
                fig_s_ord = go.Figure()
                for enabled, label, col in [(True, "Night-Enabled", PRIMARY_BLUE), (False, "Day-Only", SLATE_GRAY)]:
                    sub_s = store_ord[store_ord["night_enabled"] == enabled]
                    if len(sub_s):
                        fig_s_ord.add_trace(go.Bar(
                            x=sub_s["orders"],
                            y=sub_s["store_id"],
                            orientation="h",
                            name=label,
                            marker_color=col,
                            text=[f"{v:,}" for v in sub_s["orders"]],
                            textposition="auto",
                            textfont=dict(color="#F8FAFC", size=11),
                            hovertemplate="<b>%{y}</b><br>Orders: %{x:,}<extra></extra>",
                        ))
                fig_s_ord.update_layout(barmode="stack")
                fig_s_ord.update_xaxes(title_text="Orders", range=[0, max(store_ord["orders"].max() * 1.15, 10)])
                fig_s_ord.update_yaxes(categoryorder="array", categoryarray=store_ord["store_id"].tolist(), automargin=True)
                style_fig(fig_s_ord, height=340, show_legend=True)
            st.plotly_chart(fig_s_ord, use_container_width=True)
            ne_ord = store_df.loc[store_df["night_enabled"] == True, "orders"]
            do_ord = store_df.loc[store_df["night_enabled"] == False, "orders"]
            if len(ne_ord) and len(do_ord):
                render_gist(
                    f"In {drill_city}, night-enabled stores handle {ne_ord.mean():,.0f} orders on average vs {do_ord.mean():,.0f} at day-only stores, "
                    f"yet night fixed store charges pull their unit margin below day-only hubs."
                )
            else:
                top_s_vol = store_df.sort_values("orders", ascending=False).iloc[0]
                render_gist(
                    f"{drill_city} hubs average {store_df['orders'].mean():,.0f} orders and {store_df['on_time_pct'].mean():.1f}% on-time SLA, led by {top_s_vol['store_id']} ({int(top_s_vol['orders']):,} orders)."
                )

        with col_s2:
            st.markdown("**Contribution Margin per Order by Store**")
            cm_cols = [PROFIT_COLOR if v >= 0 else LOSS_COLOR for v in store_ord["cm_per_order"]]
            s_min, s_max = store_ord["cm_per_order"].min(), store_ord["cm_per_order"].max()
            s_span = max(abs(s_max - s_min), 20.0)
            fig_s_cm = go.Figure(go.Bar(
                x=store_ord["cm_per_order"],
                y=store_ord["store_id"],
                orientation="h",
                marker_color=cm_cols,
                text=[f"₹{v:.2f}" for v in store_ord["cm_per_order"]],
                textposition="auto",
                textfont=dict(color=TEXT_COLOR, size=11),
                cliponaxis=False,
                customdata=np.stack([store_ord["aov"], store_ord["on_time_pct"]], axis=-1),
                hovertemplate="<b>%{y}</b><br>CM / Order: ₹%{x:.2f}<br>AOV: ₹%{customdata[0]:.2f}<br>On-Time: %{customdata[1]:.1f}%<extra></extra>",
            ))
            fig_s_cm.add_vline(x=0, line_dash="dash", line_color=SLATE_GRAY, line_width=1)
            fig_s_cm.update_xaxes(title_text="₹ / Order", range=[min(0.0, s_min) - 0.30 * s_span, max(0.0, s_max) + 0.28 * s_span])
            fig_s_cm.update_yaxes(categoryorder="array", categoryarray=store_ord["store_id"].tolist(), automargin=True)
            style_fig(fig_s_cm, height=340, show_legend=False)
            st.plotly_chart(fig_s_cm, use_container_width=True)
            best_s = store_ord.iloc[-1]
            worst_s = store_ord.iloc[0]
            render_gist(
                f"{best_s['store_id']} leads {drill_city} at ₹{best_s['cm_per_order']:.2f}/order while {worst_s['store_id']} sits lowest at ₹{worst_s['cm_per_order']:.2f}/order, "
                f"highlighting how ₹2,300/night fixed store allocations compress margins at night-enabled dark stores."
            )

        store_disp = store_df[[
            "store_id", "night_enabled", "orders", "aov", "on_time_pct", "var_margin_po", "store_cost", "cm_per_order"
        ]].rename(columns={
            "store_id": "Store ID",
            "night_enabled": "Night Enabled",
            "orders": "Orders",
            "aov": "Average Order Value (₹)",
            "on_time_pct": "On-Time %",
            "var_margin_po": "Variable Margin per Order (₹)",
            "store_cost": "Night Store Cost (₹)",
            "cm_per_order": "Contribution Margin per Order (₹)",
        })
        st.dataframe(store_disp.round(2), use_container_width=True, hide_index=True)
        n_pos_s = int((store_df["cm_per_order"] > 0).sum())
        render_gist(
            f"Across {len(store_df)} stores in {drill_city}, {n_pos_s} are contribution-margin positive under current filters with an average On-Time % of {store_df['on_time_pct'].mean():.1f}% "
            f"and Average Order Value of ₹{store_df['aov'].mean():.2f}."
        )

# ==============================================================================
# TAB 2: EXPERIMENT ANALYSIS (M4 + DAYTIME HALO)
# ==============================================================================
with tab_exp:
    ab = run_ab_suite(orders, exp)
    n_t, n_c, _, p_srm = ab["srm"]
    p_pre_ord, p_pre_gmv = ab["pre_balance"]
    p_mw, fd_fee, ctrl_fee, fd_ot, ctrl_ot, city_min_s, city_max_s = ab["diagnostics"]

    st.subheader("Randomisation, Balance & Compliance Checks")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Assigned Users (Free / Control)", f"{n_t:,} / {n_c:,}")
    s2.metric("Sample Ratio Mismatch p-value", f"{p_srm:.4f}")
    s3.metric("Pre-Launch Orders Balance p-value", f"{p_pre_ord:.4f}")
    s4.metric("Pre-Launch GMV Balance p-value", f"{p_pre_gmv:.4f}")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Mann-Whitney U p-value (Orders/User)", f"{p_mw:.4f}")
    d2.metric("Night Fee Compliance (Free / Control)", f"₹{fd_fee:.2f} / ₹{ctrl_fee:.2f}")
    d3.metric("Night On-Time % Parity", f"{fd_ot:.2f}% / {ctrl_ot:.2f}%")
    d4.metric("City Split Balance Range", f"{city_min_s:.1f}%–{city_max_s:.1f}%")

    st.subheader("Intent-to-Treat Experiment Results (Weeks 9–16)")
    st.dataframe(ab["itt"], use_container_width=True, hide_index=True)
    render_gist(
        "Free delivery lifted night orders per user by +14.86% (p < 0.0001) without significantly moving conversion rate (p = 0.3773) or AOV (p = 0.7072), "
        "while cutting variable margin per assigned user by -30.96% (₹40.30 to ₹27.82) due to the ₹25 fee waiver."
    )

    col_n1, col_n2 = st.columns(2)
    wk_df = ab["weekly"]
    with col_n1:
        st.subheader("Weekly Night Orders per Assigned User")
        fig_n1 = go.Figure()
        fig_n1.add_trace(go.Scatter(
            x=wk_df["week_num"],
            y=wk_df["free_delivery"],
            mode="lines+markers",
            name="Free Delivery",
            line=dict(color=PRIMARY_BLUE, width=3),
            marker=dict(size=8),
            hovertemplate="Week %{x}: %{y:.4f}<extra>Free Delivery</extra>",
        ))
        fig_n1.add_trace(go.Scatter(
            x=wk_df["week_num"],
            y=wk_df["control"],
            mode="lines+markers",
            name="Control",
            line=dict(color=SLATE_GRAY, width=2.5, dash="dash"),
            marker=dict(size=7),
            hovertemplate="Week %{x}: %{y:.4f}<extra>Control</extra>",
        ))
        fig_n1.update_layout(hovermode="x unified")
        fig_n1.update_xaxes(title_text="Week Number", dtick=1)
        fig_n1.update_yaxes(title_text="Orders / User", range=[0.06, 0.12])
        style_fig(fig_n1, height=360, show_legend=True)
        st.plotly_chart(fig_n1, use_container_width=True)
        render_gist(
            f"Free Delivery opened with a clear lead in Week 9 ({wk_df['free_delivery'].iloc[0]:.4f} vs {wk_df['control'].iloc[0]:.4f} orders/user) "
            f"but declined steadily to converge with Control by Week 16 ({wk_df['free_delivery'].iloc[-1]:.4f} vs {wk_df['control'].iloc[-1]:.4f})."
        )

    with col_n2:
        st.subheader("Weekly Lift % (Novelty Decay)")
        lift_colors = [PRIMARY_BLUE if v > 5 else (LOSS_COLOR if v <= 0 else "#60A5FA") for v in wk_df["lift_pct"]]
        fig_n2 = go.Figure()
        fig_n2.add_trace(go.Bar(
            x=wk_df["week_num"],
            y=wk_df["lift_pct"],
            name="Weekly Lift %",
            marker_color=lift_colors,
            text=[f"{v:+.1f}%" for v in wk_df["lift_pct"]],
            textposition="outside",
            textfont=dict(color=TEXT_COLOR, size=11),
            cliponaxis=False,
            hovertemplate="Week %{x}<br>Lift vs Control: %{y:+.2f}%<extra></extra>",
        ))
        slope_l, int_l, _, _, _ = stats.linregress(wk_df["week_num"], wk_df["lift_pct"])
        fig_n2.add_trace(go.Scatter(
            x=wk_df["week_num"],
            y=int_l + slope_l * wk_df["week_num"],
            mode="lines",
            name="Decay Trend",
            line=dict(color=TEXT_COLOR, width=2.2, dash="dot"),
        ))
        fig_n2.add_hline(y=0, line_dash="dash", line_color="#64748B", line_width=1)
        fig_n2.update_xaxes(title_text="Week Number", dtick=1)
        fig_n2.update_yaxes(title_text="Lift (%)", range=[-8, 45])
        style_fig(fig_n2, height=360, show_legend=True)
        st.plotly_chart(fig_n2, use_container_width=True)
        render_gist(
            f"Treatment lift decayed from {wk_df['lift_pct'].iloc[0]:+.1f}% in Week 9 down to {wk_df['lift_pct'].iloc[-1]:+.2f}% in Week 16, "
            f"confirming a temporary novelty surge rather than sustainable customer habit formation."
        )

    cw_hdr_l, cw_hdr_r = st.columns([4.8, 1.2], vertical_alignment="center")
    with cw_hdr_l:
        st.subheader("City-Level Novelty Decay Trajectory")
    with cw_hdr_r:
        cw_view = st.segmented_control(
            "View", ["2D", "3D"], default=chart_mode,
            label_visibility="collapsed", key=f"cw_view_{chart_mode}",
        ) or chart_mode
    cw_df = ab["city_weekly"]
    cw_cities = sorted(cw_df["city"].unique())
    if cw_view == "3D":
        fig_cw = go.Figure()
        for ci, cname in enumerate(cw_cities):
            sub_c = cw_df[cw_df["city"] == cname].sort_values("week_num")
            col = CITY_COLORS.get(cname, PRIMARY_BLUE)
            sx, sy, sz = [], [], []
            for _, row_c in sub_c.iterrows():
                sx.extend([row_c["week_num"], row_c["week_num"], None])
                sy.extend([ci, ci, None])
                sz.extend([0.0, row_c["lift_pct"], None])
            fig_cw.add_trace(go.Scatter3d(
                x=sx, y=sy, z=sz, mode="lines",
                line=dict(color=col, width=2), opacity=0.35, showlegend=False, hoverinfo="skip",
            ))
            fig_cw.add_trace(go.Scatter3d(
                x=sub_c["week_num"], y=[ci] * len(sub_c), z=sub_c["lift_pct"],
                mode="lines+markers", name=cname,
                line=dict(color=col, width=5),
                marker=dict(size=5.5, color=col, line=dict(color=TEXT_COLOR, width=1)),
                hovertemplate=f"<b>{cname} · Week %{{x}}</b><br>Order Lift: %{{z:+.2f}}%<extra></extra>",
            ))
        style_3d_fig(fig_cw, "Post-Launch Week", "City", "Order Lift (%)", height=420, eye=dict(x=1.45, y=-1.60, z=0.95))
        fig_cw.update_layout(scene=dict(
            yaxis=dict(tickvals=list(range(len(cw_cities))), ticktext=cw_cities),
            xaxis=dict(dtick=1),
        ))
    else:
        fig_cw = go.Figure()
        for cname in cw_cities:
            sub_c = cw_df[cw_df["city"] == cname].sort_values("week_num")
            col = CITY_COLORS.get(cname, PRIMARY_BLUE)
            fig_cw.add_trace(go.Scatter(
                x=sub_c["week_num"], y=sub_c["lift_pct"],
                mode="lines+markers", name=cname,
                line=dict(color=col, width=2.8),
                marker=dict(size=7, color=col),
                hovertemplate=f"<b>{cname} · Week %{{x}}</b><br>Order Lift: %{{y:+.2f}}%<extra></extra>",
            ))
        fig_cw.add_hline(y=0, line_dash="dash", line_color=SLATE_GRAY, line_width=1.2)
        fig_cw.update_layout(hovermode="x unified")
        fig_cw.update_xaxes(title_text="Post-Launch Week Number", dtick=1)
        fig_cw.update_yaxes(title_text="Order Lift vs. Control (%)")
        style_fig(fig_cw, height=340, show_legend=True)
    st.plotly_chart(fig_cw, use_container_width=True)
    render_gist(
        "Weekly treatment lift spiked in Week 9 across every city before decaying simultaneously toward 0% by Week 16, ruling out localized habit retention."
    )

    st.subheader("Daytime Halo Effect (Difference-in-Differences)")
    halo_p = ab["halo_plot"]
    fig_halo = go.Figure()
    for period_name, col in [("Pre-Launch (Weeks 1–8)", "#64748B"), ("Post-Launch (Weeks 9–16)", PRIMARY_BLUE)]:
        sub_h = halo_p[halo_p["Period"] == period_name]
        fig_halo.add_trace(go.Bar(
            x=sub_h["Experiment Group"],
            y=sub_h["Daytime Orders per User"],
            name=period_name,
            marker_color=col,
            text=[f"{v:.3f}" for v in sub_h["Daytime Orders per User"]],
            textposition="outside",
            textfont=dict(color=TEXT_COLOR, size=11),
            cliponaxis=False,
        ))
    fig_halo.update_layout(barmode="group")
    fig_halo.update_yaxes(title_text="Daytime Orders / User", range=[0, 4.1])
    style_fig(fig_halo, height=330, show_legend=True)
    st.plotly_chart(fig_halo, use_container_width=True)
    h_row = ab["halo_summary"].iloc[0]
    render_gist(
        f"Daytime frequency stayed nearly flat from pre-launch to post-launch in both Control ({h_row['Control Pre-Launch']:.3f} → {h_row['Control Post-Launch']:.3f}) "
        f"and Free Delivery ({h_row['Free Delivery Pre-Launch']:.3f} → {h_row['Free Delivery Post-Launch']:.3f}), indicating parallel daytime trajectories."
    )
    st.dataframe(ab["halo_summary"], use_container_width=True, hide_index=True)
    render_gist(
        f"Difference-in-Differences estimates {h_row['Difference-in-Differences']:+.4f} incremental daytime orders per user (p = {h_row['p-value']:.4f}), "
        f"so free night delivery shows no statistically significant daytime retention halo."
    )

# ==============================================================================
# TAB 3: 4-WEEK NIGHT DEMAND FORECAST (Weeks 17–20)
# ==============================================================================
with tab_forecast:
    st.subheader("4-Week Night Demand Forecast (Weeks 17–20)")
    fc_mode = st.radio("Forecast View", ["By City (All Night Orders)", "By Experiment Group"], horizontal=True)

    sl_night = orders[orders["since_launch"] & orders["is_night"]]

    if fc_mode == "By City (All Night Orders)":
        wk_city = (
            sl_night.groupby(["city", "week_num"], as_index=False, observed=True)["order_id"]
            .count()
            .rename(columns={"order_id": "night_orders"})
        )
        f_rows = []
        for city, grp in wk_city.groupby("city", observed=True):
            x = grp["week_num"].values.astype(float)
            y = grp["night_orders"].values.astype(float)
            res = stats.linregress(x, y)
            y_hat = res.intercept + res.slope * x
            s_err = np.sqrt(np.sum((y - y_hat) ** 2) / max(len(x) - 2, 1))
            x_mean = np.mean(x)
            sxx = np.sum((x - x_mean) ** 2)
            t_crit = stats.t.ppf(0.975, df=max(len(x) - 2, 1))
            for w in [17, 18, 19, 20]:
                pred = max(0.0, res.intercept + res.slope * w)
                pi = t_crit * s_err * np.sqrt(1.0 + 1.0 / len(x) + ((w - x_mean) ** 2) / sxx)
                f_rows.append({
                    "city": city,
                    "week_num": w,
                    "night_orders": round(pred, 1),
                    "pi_low": max(0.0, round(pred - pi, 1)),
                    "pi_high": round(pred + pi, 1),
                    "type": "Forecast",
                })

        wk_city["type"] = "Actual"
        fc_df = pd.DataFrame(f_rows)

        col_fc1, col_fc2 = st.columns(2)
        with col_fc1:
            fc1_l, fc1_r = st.columns([4.0, 1.3], vertical_alignment="center")
            with fc1_l:
                st.markdown("**City-Level Night Demand (Actual vs Forecast)**")
            with fc1_r:
                fc_view = st.segmented_control(
                    "View", ["2D", "3D"], default=chart_mode,
                    label_visibility="collapsed", key=f"fc_view_{chart_mode}",
                ) or chart_mode
            fc_cities = sorted(wk_city["city"].unique())
            fig_fc = go.Figure()
            if fc_view == "3D":
                for ci, city_name in enumerate(fc_cities):
                    act = wk_city[wk_city["city"] == city_name].sort_values("week_num")
                    fct = fc_df[fc_df["city"] == city_name].sort_values("week_num")
                    col = CITY_COLORS.get(city_name, PRIMARY_BLUE)
                    fig_fc.add_trace(go.Scatter3d(
                        x=act["week_num"], y=[ci] * len(act), z=act["night_orders"],
                        mode="lines+markers", name=city_name,
                        line=dict(color=col, width=5),
                        marker=dict(size=4.5, color=col),
                        hovertemplate=f"<b>{city_name} · Week %{{x}} (Actual)</b><br>Orders: %{{z:,.0f}}<extra></extra>",
                    ))
                    bridge_x = [act["week_num"].iloc[-1]] + fct["week_num"].tolist()
                    bridge_z = [act["night_orders"].iloc[-1]] + fct["night_orders"].tolist()
                    fig_fc.add_trace(go.Scatter3d(
                        x=bridge_x, y=[ci] * len(bridge_x), z=bridge_z,
                        mode="lines+markers", name=f"{city_name} (Forecast)",
                        showlegend=False,
                        line=dict(color=col, width=4.5, dash="dash"),
                        marker=dict(size=5.5, symbol="diamond", color=col, line=dict(color=TEXT_COLOR, width=1)),
                        hovertemplate=f"<b>{city_name} · Week %{{x}} (Forecast)</b><br>Orders: %{{z:,.1f}}<extra></extra>",
                    ))
                style_3d_fig(fig_fc, "Week (Actual → Forecast)", "City", "Night Orders", height=410, eye=dict(x=1.55, y=-1.55, z=0.95))
                fig_fc.update_layout(scene=dict(yaxis=dict(tickvals=list(range(len(fc_cities))), ticktext=fc_cities)))
            else:
                for city_name in fc_cities:
                    act = wk_city[wk_city["city"] == city_name].sort_values("week_num")
                    fct = fc_df[fc_df["city"] == city_name].sort_values("week_num")
                    col = CITY_COLORS.get(city_name, PRIMARY_BLUE)
                    fig_fc.add_trace(go.Scatter(
                        x=act["week_num"], y=act["night_orders"],
                        mode="lines+markers", name=city_name,
                        line=dict(color=col, width=2.6), marker=dict(size=6),
                    ))
                    bridge_x = [act["week_num"].iloc[-1]] + fct["week_num"].tolist()
                    bridge_y = [act["night_orders"].iloc[-1]] + fct["night_orders"].tolist()
                    fig_fc.add_trace(go.Scatter(
                        x=bridge_x, y=bridge_y,
                        mode="lines+markers", name=f"{city_name} (Forecast)",
                        showlegend=False,
                        line=dict(color=col, width=2.6, dash="dash"),
                        marker=dict(size=6, symbol="diamond"),
                    ))
                fig_fc.add_vline(
                    x=16.5, line_dash="dot", line_color=SLATE_GRAY,
                    annotation_text="Forecast", annotation_font_color=TEXT_COLOR,
                )
                fig_fc.update_layout(hovermode="x unified")
                fig_fc.update_xaxes(title_text="Week Number", dtick=2)
                fig_fc.update_yaxes(title_text="Night Orders")
                style_fig(fig_fc, height=410, show_legend=True)
            st.plotly_chart(fig_fc, use_container_width=True)
            w20_b = fc_df.loc[(fc_df["week_num"] == 20) & (fc_df["city"] == "Bengaluru"), "night_orders"].iloc[0]
            w20_h = fc_df.loc[(fc_df["week_num"] == 20) & (fc_df["city"] == "Hyderabad"), "night_orders"].iloc[0]
            render_gist(
                f"Projected weekly night demand cools across all four cities into Weeks 17–20; Bengaluru (~{w20_b:,.0f} orders) and Mumbai stay nearly double "
                f"the volume of Gurugram and Hyderabad (~{w20_h:,.0f} orders)."
            )

        with col_fc2:
            st.markdown("**Total Night Demand & 95% Prediction Interval**")
            tot_act = wk_city.groupby("week_num", as_index=False)["night_orders"].sum().sort_values("week_num")
            x_tot = tot_act["week_num"].values.astype(float)
            y_tot = tot_act["night_orders"].values.astype(float)
            res_tot = stats.linregress(x_tot, y_tot)
            s_err_t = np.sqrt(np.sum((y_tot - (res_tot.intercept + res_tot.slope * x_tot)) ** 2) / max(len(x_tot) - 2, 1))
            t_crit_t = stats.t.ppf(0.975, df=max(len(x_tot) - 2, 1))
            sxx_t = np.sum((x_tot - np.mean(x_tot)) ** 2)
            f_wks = np.array([17.0, 18.0, 19.0, 20.0])
            f_preds = res_tot.intercept + res_tot.slope * f_wks
            f_pis = t_crit_t * s_err_t * np.sqrt(1.0 + 1.0 / len(x_tot) + ((f_wks - np.mean(x_tot)) ** 2) / sxx_t)

            fig_tot = go.Figure()
            fig_tot.add_trace(go.Scatter(
                x=np.concatenate([[x_tot[-1]], f_wks]),
                y=np.concatenate([[y_tot[-1]], f_preds + f_pis]),
                mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            fig_tot.add_trace(go.Scatter(
                x=np.concatenate([[x_tot[-1]], f_wks]),
                y=np.concatenate([[y_tot[-1]], np.maximum(0, f_preds - f_pis)]),
                mode="lines", line=dict(width=0), fill="tonexty",
                fillcolor="rgba(59, 130, 246, 0.22)", name="95% Prediction Band",
            ))
            fig_tot.add_trace(go.Scatter(
                x=x_tot, y=y_tot, mode="lines+markers", name="Actual Total",
                line=dict(color=TEXT_COLOR, width=3), marker=dict(size=7),
            ))
            fig_tot.add_trace(go.Scatter(
                x=np.concatenate([[x_tot[-1]], f_wks]),
                y=np.concatenate([[y_tot[-1]], f_preds]),
                mode="lines+markers", name="Linear Forecast",
                line=dict(color=PRIMARY_BLUE, width=2.8, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
            ))
            fig_tot.add_vline(
                x=16.5, line_dash="dot", line_color=SLATE_GRAY,
                annotation_text="Forecast", annotation_font_color=TEXT_COLOR,
            )
            fig_tot.update_layout(hovermode="x unified")
            fig_tot.update_xaxes(title_text="Week Number", dtick=2)
            fig_tot.update_yaxes(title_text="Total Night Orders")
            style_fig(fig_tot, height=410, show_legend=True)
            st.plotly_chart(fig_tot, use_container_width=True)
            render_gist(
                f"Aggregate weekly night volume edges downward from {f_preds[0]:,.0f} (Week 17) to {f_preds[-1]:,.0f} (Week 20) along a {res_tot.slope:+.1f} orders/week trend, "
                f"with widening 95% prediction bands driven by an 8-week post-launch baseline."
            )

        st.markdown("**Forecasted Weekly Night Orders**")
        fc_pivot = fc_df.pivot(index="week_num", columns="city", values="night_orders")
        fc_pivot["Total Night Orders"] = fc_pivot.sum(axis=1)
        fc_pivot = fc_pivot.reset_index().rename(columns={"week_num": "Week Number"})
        st.dataframe(fc_pivot.round(0), use_container_width=True, hide_index=True)
        render_gist(
            f"Combined weekly orders decline by {fc_pivot['Total Night Orders'].iloc[-1] - fc_pivot['Total Night Orders'].iloc[0]:+.0f} across Weeks 17–20 "
            f"({fc_pivot['Total Night Orders'].iloc[0]:,.0f} → {fc_pivot['Total Night Orders'].iloc[-1]:,.0f}), keeping fixed store cost per order elevated unless low-volume cities are pruned."
        )

        st.markdown("**Week 20 Prediction Intervals (95% Confidence)**")
        pi_tbl = fc_df[fc_df["week_num"] == 20][["city", "night_orders", "pi_low", "pi_high"]].rename(columns={
            "city": "City",
            "night_orders": "Week 20 Forecast",
            "pi_low": "95% Prediction Interval (Low)",
            "pi_high": "95% Prediction Interval (High)",
        })
        st.dataframe(pi_tbl, use_container_width=True, hide_index=True)
        render_gist(
            f"Even at the upper 95% prediction bound, Hyderabad ({pi_tbl.loc[pi_tbl['City']=='Hyderabad', '95% Prediction Interval (High)'].iloc[0]:,.0f}) and Gurugram "
            f"({pi_tbl.loc[pi_tbl['City']=='Gurugram', '95% Prediction Interval (High)'].iloc[0]:,.0f}) stay well below the volume needed to cover ₹2,300/store-night fixed costs."
        )
    else:
        wk_exp = (
            sl_night.groupby(["experiment_group", "week_num"], as_index=False, observed=True)["order_id"]
            .count()
            .rename(columns={"order_id": "night_orders"})
        )
        f_exp_rows = []
        for grp_name, grp in wk_exp.groupby("experiment_group", observed=True):
            res = stats.linregress(grp["week_num"].values.astype(float), grp["night_orders"].values.astype(float))
            for w in [17, 18, 19, 20]:
                f_exp_rows.append({
                    "experiment_group": grp_name,
                    "week_num": w,
                    "night_orders": round(max(0.0, res.intercept + res.slope * w), 1),
                    "type": "Forecast",
                })
        wk_exp["type"] = "Actual"
        fc_exp_df = pd.DataFrame(f_exp_rows)

        fig_fc_exp = go.Figure()
        for grp_key, label, col in [("free_delivery", "Free Delivery", PRIMARY_BLUE), ("control", "Control", SLATE_GRAY)]:
            act = wk_exp[wk_exp["experiment_group"] == grp_key].sort_values("week_num")
            fct = fc_exp_df[fc_exp_df["experiment_group"] == grp_key].sort_values("week_num")
            fig_fc_exp.add_trace(go.Scatter(
                x=act["week_num"], y=act["night_orders"],
                mode="lines+markers", name=label,
                line=dict(color=col, width=3), marker=dict(size=7),
            ))
            fig_fc_exp.add_trace(go.Scatter(
                x=[act["week_num"].iloc[-1]] + fct["week_num"].tolist(),
                y=[act["night_orders"].iloc[-1]] + fct["night_orders"].tolist(),
                mode="lines+markers", name=f"{label} (Forecast)",
                showlegend=False,
                line=dict(color=col, width=2.5, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
            ))
        fig_fc_exp.add_vline(
            x=16.5, line_dash="dot", line_color=SLATE_GRAY,
            annotation_text="Forecast", annotation_font_color=TEXT_COLOR,
        )
        fig_fc_exp.update_layout(hovermode="x unified")
        fig_fc_exp.update_xaxes(title_text="Week Number", dtick=1)
        fig_fc_exp.update_yaxes(title_text="Night Orders")
        style_fig(fig_fc_exp, height=380, show_legend=True)
        st.plotly_chart(fig_fc_exp, use_container_width=True)
        render_gist(
            "Free Delivery demand trends downward sharply after its Week 9 launch spike as novelty fades, whereas full-fee Control orders trend gradually upward."
        )

        exp_piv = fc_exp_df.pivot(index="week_num", columns="experiment_group", values="night_orders")
        exp_piv["Total Night Orders"] = exp_piv.sum(axis=1)
        exp_piv = exp_piv.reset_index().rename(columns={
            "week_num": "Week Number",
            "control": "Control",
            "free_delivery": "Free Delivery",
        })
        st.dataframe(exp_piv.round(0), use_container_width=True, hide_index=True)
        render_gist(
            f"By Week 20, full-fee Control orders are projected at {exp_piv['Control'].iloc[-1]:,.0f} vs {exp_piv['Free Delivery'].iloc[-1]:,.0f} in Free Delivery, "
            f"confirming that organic night demand persists without delivery-fee waivers."
        )

# ==============================================================================
# TAB 4: ASK THE DATA (Text-to-SQL via DuckDB + Gemini)
# ==============================================================================
with tab_chat:
    st.subheader("Ask the Data")

    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password")

    SCHEMA_PROMPT = """
You are a senior data analyst writing DuckDB SQL for Zippto's cleaned dataset.
Available tables:
1. orders (delivered orders only, 16 weeks, IST timestamps):
   order_id, customer_id, store_id, rider_id, city ('Bengaluru','Mumbai','Gurugram','Hyderabad'),
   created_at_ist (TIMESTAMP), date_ist (DATE), hour_ist (INT 0-23), hour_band (VARCHAR),
   week_num (INT 1-16; Weeks 9-16 are since launch), is_night (BOOLEAN; 00:00-04:00 IST),
   since_launch (BOOLEAN; >= 2026-09-28), gmv (DOUBLE), discount (DOUBLE), delivery_fee (DOUBLE),
   refund_amt (DOUBLE), net_gmv (DOUBLE), on_time (BOOLEAN), rider_cost_per_order (DOUBLE),
   experiment_group ('free_delivery','control'), net_revenue (DOUBLE), packaging_cost (DOUBLE),
   var_margin (DOUBLE; net_revenue - rider_cost_per_order - packaging_cost).
2. stores: store_id, city, night_enabled (BOOLEAN; 4 per city, 16 total).
3. exp: customer_id, experiment_group ('free_delivery','control'), assigned_at.
4. store_nights: store_id, city, date_ist, night_store_cost (2300.0), night_orders, night_gmv, night_var_margin, night_cm, week_num.

Rules:
- Return ONLY a single valid DuckDB SELECT or WITH query wrapped in ```sql ... ```.
- Alias EVERY output column using exact, human-readable business headings in double quotes (e.g., "City", "Night Average Order Value (₹)", "On-Time %", "Refund Rate (%)", "Average Discount (₹)", "Night GMV (₹)"), never snake_case identifiers.
- Never use DROP, DELETE, INSERT, UPDATE, ALTER, or CREATE.
"""

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    sample_qs = [
        ("Night AOV & On-Time % by City", "What is the night AOV and on-time % by city since launch?"),
        ("Peak Week for Free Delivery", "Which week had the highest night orders for the free_delivery group?"),
        ("Night vs Day Refunds & Discounts", "Compare average discount and refund rate between night and day orders since launch."),
        ("Top 5 Stores by Night GMV", "Which 5 stores had the highest total night GMV since launch?"),
    ]
    SAMPLE_FALLBACK_SQL = {
        "What is the night AOV and on-time % by city since launch?": """
            SELECT city AS "City",
                   COUNT(*) AS "Night Orders",
                   ROUND(AVG(gmv), 2) AS "Night Average Order Value (₹)",
                   ROUND(100.0 * AVG(CASE WHEN on_time THEN 1 ELSE 0 END), 2) AS "On-Time %"
            FROM orders
            WHERE since_launch AND is_night
            GROUP BY city
            ORDER BY "Night Average Order Value (₹)" DESC;
        """,
        "Which week had the highest night orders for the free_delivery group?": """
            SELECT week_num AS "Week Number",
                   COUNT(*) AS "Free Delivery Night Orders",
                   ROUND(SUM(net_gmv), 2) AS "Net GMV (₹)"
            FROM orders
            WHERE since_launch AND is_night AND experiment_group = 'free_delivery'
            GROUP BY week_num
            ORDER BY "Free Delivery Night Orders" DESC;
        """,
        "Compare average discount and refund rate between night and day orders since launch.": """
            SELECT CASE WHEN is_night THEN 'Night (00:00–04:00 IST)' ELSE 'Day (04:00–24:00 IST)' END AS "Segment",
                   COUNT(*) AS "Orders",
                   ROUND(AVG(discount), 2) AS "Average Discount (₹)",
                   ROUND(100.0 * SUM(refund_amt) / SUM(gmv), 2) AS "Refund Rate (%)"
            FROM orders
            WHERE since_launch
            GROUP BY is_night
            ORDER BY is_night DESC;
        """,
        "Which 5 stores had the highest total night GMV since launch?": """
            SELECT store_id AS "Store ID",
                   city AS "City",
                   COUNT(*) AS "Night Orders",
                   ROUND(SUM(gmv), 2) AS "Night GMV (₹)",
                   ROUND(SUM(net_gmv), 2) AS "Net GMV (₹)"
            FROM orders
            WHERE since_launch AND is_night
            GROUP BY store_id, city
            ORDER BY "Night GMV (₹)" DESC
            LIMIT 5;
        """,
    }
    r1_cols = st.columns(2)
    r2_cols = st.columns(2)
    btn_slots = [r1_cols[0], r1_cols[1], r2_cols[0], r2_cols[1]]
    selected_sample = None
    for idx, (btn_label, full_q) in enumerate(sample_qs):
        if btn_slots[idx].button(btn_label, key=f"sq_{idx}", use_container_width=True):
            selected_sample = full_q

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg.get("df") is not None:
                st.dataframe(msg["df"], use_container_width=True, hide_index=True)
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask a question about the Zippto dataset...") or selected_sample

    if user_q:
        fallback_sql = SAMPLE_FALLBACK_SQL.get(user_q)
        if not api_key and not fallback_sql:
            st.error("Gemini API key is required for custom free-text queries (preset prompt buttons run offline via DuckDB).")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.write(user_q)

            with st.chat_message("assistant"):
                try:
                    client = genai.Client(api_key=api_key) if api_key else None
                    sql_query = None
                    if client:
                        try:
                            raw_sql_text = generate_sql_with_fallback(client, f"{SCHEMA_PROMPT}\n\nUser Question: {user_q}")
                            sql_match = re.search(r"```sql\s*(.*?)\s*```", raw_sql_text, re.DOTALL | re.IGNORECASE)
                            sql_query = sql_match.group(1).strip() if sql_match else raw_sql_text.strip()
                        except Exception:
                            if not fallback_sql:
                                raise
                    if sql_query is None and fallback_sql:
                        sql_query = fallback_sql.strip()

                    if not sql_query.upper().lstrip().startswith(("SELECT", "WITH")) or FORBIDDEN_SQL_RE.search(sql_query):
                        st.error("Blocked non-read-only SQL query.")
                    else:
                        con = duckdb.connect()
                        con.register("orders", orders)
                        con.register("stores", stores)
                        con.register("exp", exp)
                        con.register("store_nights", store_nights)
                        res_df = format_ai_table_headers(con.execute(sql_query).df())

                        st.dataframe(res_df, use_container_width=True, hide_index=True)

                        summary_text = ""
                        if client:
                            try:
                                summary_text = generate_sql_with_fallback(
                                    client,
                                    f"Question: {user_q}\nSQL Result:\n{res_df.head(20).to_string(index=False)}\n\nSummarize concisely in 2-3 bullet points using ₹ for currency.",
                                )
                            except Exception:
                                summary_text = ""
                        if not summary_text:
                            top_row = ", ".join(f"{c}: {v}" for c, v in res_df.iloc[0].items()) if len(res_df) else "No rows returned"
                            summary_text = f"- Executed directly via DuckDB over {len(orders):,} cleaned orders ({len(res_df)} rows returned).\n- Top record: {top_row}."
                        st.markdown(summary_text)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": summary_text,
                            "df": res_df,
                        })
                except Exception as e:
                    st.error(f"Query failed: {e}")
