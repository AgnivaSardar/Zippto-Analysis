import os
import re
import time

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
PROFIT_COLOR = "#10B981" if is_dark else "#059669"
LOSS_COLOR = "#F87171" if is_dark else "#DC2626"
PRIMARY_BLUE = "#3B82F6" if is_dark else "#2563EB"
SLATE_GRAY = "#94A3B8" if is_dark else "#64748B"
TEXT_COLOR = "#F1F5F9" if is_dark else "#0F172A"
MUTED_COLOR = "#CBD5E1" if is_dark else "#475569"
GRID_COLOR = "#1E293B" if is_dark else "#E2E8F0"
AXIS_LINE_COLOR = "#334155" if is_dark else "#CBD5E1"
PLOTLY_TEMPLATE = "plotly_dark" if is_dark else "plotly_white"
CITY_COLORS = {
    "Bengaluru": PRIMARY_BLUE,
    "Mumbai": "#22D3EE" if is_dark else "#0891B2",
    "Gurugram": "#FBBF24" if is_dark else "#D97706",
    "Hyderabad": "#A78BFA" if is_dark else "#7C3AED",
}
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash"]
FORBIDDEN_SQL_RE = re.compile(r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|COPY)\b", re.IGNORECASE)


def apply_theme_css(dark: bool) -> None:
    """Inject clean Day (Light-Gray) or Night (Dark) CSS while keeping Streamlit toolbar options hidden."""
    if dark:
        theme_css = """
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0E1117 !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
            background-color: #161B22 !important;
            border-right: 1px solid #30363D;
            color: #F1F5F9 !important;
        }
        h1, h2, h3, h4,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stSlider"] label,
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
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] > div {
            background-color: #161B22 !important;
            color: #F1F5F9 !important;
            border-color: #334155 !important;
        }
        [data-baseweb="popover"] ul,
        [data-baseweb="popover"] li,
        ul[role="listbox"],
        ul[role="listbox"] li {
            background-color: #161B22 !important;
            color: #F1F5F9 !important;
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
            background-color: #161B22 !important;
            border: 1px solid #30363D !important;
            padding: 10px 14px;
            border-radius: 10px;
        }
        div[data-testid="stMetricValue"] { font-size: 1.35rem; color: #F8FAFC !important; }
        div[data-testid="stMetricLabel"] p { font-size: 0.85rem; color: #CBD5E1 !important; }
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
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="stExpandSidebarButton"] svg {
            fill: #F1F5F9 !important;
            color: #F1F5F9 !important;
        }
        """
    else:
        theme_css = """
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #E8EDF3;
            color: #0F172A;
        }
        [data-testid="stHeader"] {
            background-color: transparent !important;
        }
        [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
            background-color: #DCE3EC;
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
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: 1px solid #2563EB !important;
        }
        [data-testid="stBaseButton-pillsActive"] p,
        [data-testid="stBaseButton-segmented_controlActive"] p,
        [data-testid="stButtonGroup"] button[aria-checked="true"] p,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] p {
            color: #FFFFFF !important;
        }
        div[data-testid="stMetric"],
        div[data-testid="metric-container"] {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            padding: 10px 14px;
            border-radius: 10px;
        }
        div[data-testid="stMetricValue"] { font-size: 1.35rem; color: #0F172A !important; }
        div[data-testid="stMetricLabel"] p { font-size: 0.85rem; color: #475569 !important; }
        div[data-testid="stMetricDelta"] {
            background-color: #DBEAFE !important;
            color: #1E40AF !important;
        }
        div[data-testid="stMetricDelta"] * { color: #1E40AF !important; }
        div[data-testid="stMetricDelta"] svg { fill: #1E40AF !important; }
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

    return {
        "srm": (int(grp_counts["free_delivery"]), int(grp_counts["control"]), float(chi2_srm), float(p_srm)),
        "pre_balance": (float(p_pre_ord), float(p_pre_gmv)),
        "itt": itt_df,
        "weekly": wk_piv,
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

hdr_l, hdr_r = st.columns([5.2, 1.5], vertical_alignment="center")
with hdr_l:
    st.title("Zippto Night Owl Analytics")
with hdr_r:
    st.toggle("🌙 Night Mode" if is_dark else "☀️ Day Mode", key="dark_mode")

tab_overview, tab_exp, tab_forecast, tab_inf, tab_chat = st.tabs([
    "Overview & Unit Economics",
    "Experiment Analysis",
    "4-Week Night Demand Forecast",
    "Key Inferences",
    "Ask the Data",
])

# ==============================================================================
# TAB 1: OVERVIEW & UNIT ECONOMICS
# ==============================================================================
with tab_overview:
    total_orders = len(df)
    total_gmv = df["gmv"].sum()
    aov = df["gmv"].mean() if total_orders else 0.0
    on_time_pct = 100.0 * df["on_time"].mean() if total_orders else 0.0
    cust_cnt = df.groupby("customer_id")["order_id"].count()
    repeat_rate = 100.0 * (cust_cnt >= 2).mean() if len(cust_cnt) else 0.0
    cm_per_order = (df["var_margin"].sum() - fixed_store_cost) / total_orders if total_orders else 0.0

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    r1_c1.metric("Orders", f"{total_orders:,}")
    r1_c2.metric("GMV", f"₹{total_gmv / 1e6:.2f}M")
    r1_c3.metric("Average Order Value", f"₹{aov:.2f}")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric("Contribution Margin / Order", f"₹{cm_per_order:.2f}")
    r2_c2.metric("Repeat Rate", f"{repeat_rate:.1f}%")
    r2_c3.metric("On-Time %", f"{on_time_pct:.1f}%")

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

        with col_r:
            st.subheader("Contribution Margin per Order by Hour Band")
            hb = df.groupby("hour_band", as_index=False, observed=True).agg(
                orders=("order_id", "count"),
                var_margin_tot=("var_margin", "sum"),
            )
            hb["store_cost"] = np.where(hb["hour_band"].isin(NIGHT_BANDS), store_cost_per_band, 0.0)
            hb["cm_per_order"] = (hb["var_margin_tot"] - hb["store_cost"]) / hb["orders"]
            hb["hour_band"] = pd.Categorical(hb["hour_band"], categories=ALL_BANDS, ordered=True)
            hb = hb.sort_values("hour_band")
            hb_colors = [PROFIT_COLOR if v >= 0 else LOSS_COLOR for v in hb["cm_per_order"]]

            fig_hb = go.Figure(go.Bar(
                x=hb["hour_band"].astype(str),
                y=hb["cm_per_order"],
                marker_color=hb_colors,
                text=[f"₹{v:.1f}" for v in hb["cm_per_order"]],
                textposition="outside",
                textfont=dict(color=TEXT_COLOR, size=11),
                cliponaxis=False,
                customdata=np.stack([hb["orders"], hb["var_margin_tot"] - hb["store_cost"]], axis=-1),
                hovertemplate="<b>%{x}</b><br>CM / Order: ₹%{y:.2f}<br>Orders: %{customdata[0]:,}<br>Total CM: ₹%{customdata[1]:,.0f}<extra></extra>",
            ))
            fig_hb.add_hline(y=0, line_dash="dash", line_color="#64748B", line_width=1)
            hb_min, hb_max = hb["cm_per_order"].min(), hb["cm_per_order"].max()
            hb_span = max(abs(hb_max - hb_min), 30.0)
            fig_hb.update_yaxes(
                range=[min(0.0, hb_min) - 0.24 * hb_span, max(0.0, hb_max) + 0.24 * hb_span],
                title_text="₹ / Order",
            )
            style_fig(fig_hb, height=370, show_legend=False)
            st.plotly_chart(fig_hb, use_container_width=True)

        col_c1, col_c2 = st.columns(2)
        city_stores = stores.groupby("city")["night_enabled"].sum()

        with col_c1:
            st.subheader("Contribution Margin per Order by City")
            by_city = df.groupby("city", as_index=False, observed=True).agg(
                orders=("order_id", "count"),
                gmv_tot=("gmv", "sum"),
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

        with col_c2:
            st.subheader("GMV Share by City")
            donut_df = by_city.sort_values("gmv_tot", ascending=False)
            fig_donut = go.Figure(go.Pie(
                labels=donut_df["city"],
                values=donut_df["gmv_tot"],
                hole=0.58,
                marker=dict(
                    colors=[CITY_COLORS.get(c, PRIMARY_BLUE) for c in donut_df["city"]],
                    line=dict(color="#0E1117" if is_dark else "#FFFFFF", width=2),
                ),
                textinfo="label+percent",
                textfont=dict(color=TEXT_COLOR, size=12),
                customdata=donut_df["orders"],
                hovertemplate="<b>%{label}</b><br>GMV: ₹%{value:,.0f} (%{percent})<br>Orders: %{customdata:,}<extra></extra>",
            ))
            style_fig(fig_donut, height=340, show_legend=False)
            fig_donut.update_layout(margin=dict(t=28, b=24, l=20, r=20))
            st.plotly_chart(fig_donut, use_container_width=True)

        st.subheader("Contribution Margin Heatmap (City × Hour Band)")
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

        fig_hm = go.Figure(go.Heatmap(
            z=hm_piv.values,
            x=list(hm_piv.columns),
            y=list(hm_piv.index),
            colorscale=[[0.0, "#7F1D1D"], [0.42, "#DC2626"], [0.5, "#334155"], [0.58, "#059669"], [1.0, "#064E3B"]],
            zmid=0,
            text=np.where(np.isnan(hm_piv.values), "", np.vectorize(lambda v: f"₹{v:.0f}")(np.nan_to_num(hm_piv.values))),
            texttemplate="%{text}",
            textfont=dict(size=12, color="#F8FAFC"),
            hovertemplate="<b>%{y} · %{x}</b><br>CM / Order: ₹%{z:.2f}<extra></extra>",
            colorbar=dict(title=dict(text="₹ / Order", font=dict(color=TEXT_COLOR)), tickfont=dict(color=MUTED_COLOR), thickness=12),
        ))
        style_fig(fig_hm, height=300, show_legend=False)
        st.plotly_chart(fig_hm, use_container_width=True)

        st.subheader("Unit Economics Margin Waterfall")
        wf = df.groupby("is_night", as_index=False).agg(
            orders=("order_id", "count"),
            gmv_po=("gmv", "mean"),
            discount_po=("discount", "mean"),
            fee_po=("delivery_fee", "mean"),
            net_rev_po=("net_revenue", "mean"),
            rider_po=("rider_cost_per_order", "mean"),
            pack_po=("packaging_cost", "mean"),
            var_margin_tot=("var_margin", "sum"),
        )
        wf["Segment"] = wf["is_night"].map({True: "Night (00:00–04:00 IST)", False: "Day (04:00–24:00 IST)"})
        wf["store_cost_tot"] = np.where(wf["is_night"], fixed_store_cost, 0.0)
        wf["store_cost_po"] = wf["store_cost_tot"] / wf["orders"]
        wf["cm_per_order"] = (wf["var_margin_tot"] - wf["store_cost_tot"]) / wf["orders"]
        wf["total_cm"] = wf["var_margin_tot"] - wf["store_cost_tot"]

        wf_disp = wf[[
            "Segment", "orders", "gmv_po", "discount_po", "fee_po",
            "net_rev_po", "rider_po", "pack_po", "store_cost_po", "cm_per_order", "total_cm"
        ]].rename(columns={
            "orders": "Orders",
            "gmv_po": "Average Order Value (₹)",
            "discount_po": "Discount (₹)",
            "fee_po": "Delivery Fee (₹)",
            "net_rev_po": "Net Revenue (₹)",
            "rider_po": "Rider Cost (₹)",
            "pack_po": "Packaging Cost (₹)",
            "store_cost_po": "Night Store Cost (₹)",
            "cm_per_order": "Contribution Margin per Order (₹)",
            "total_cm": "Total Contribution Margin (₹)",
        })
        st.dataframe(wf_disp.round(2), use_container_width=True, hide_index=True)

        st.subheader("City → Store Performance Drill-Down")
        drill_city = st.selectbox("City", sorted(df["city"].unique()))
        store_df = (
            df[df["city"] == drill_city]
            .groupby("store_id", as_index=False, observed=True)
            .agg(
                orders=("order_id", "count"),
                gmv_tot=("gmv", "sum"),
                aov=("gmv", "mean"),
                on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
                var_margin_tot=("var_margin", "sum"),
                var_margin_po=("var_margin", "mean"),
            )
            .merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
        )
        per_store_night_cost = (len(post_weeks) * 7) * (STORE_NIGHT_COST / 4.0) * len(selected_night_bands) * exp_share
        store_df["store_cost"] = np.where(store_df["night_enabled"], per_store_night_cost, 0.0)
        store_df["cm_per_order"] = (store_df["var_margin_tot"] - store_df["store_cost"]) / store_df["orders"]
        store_df = store_df.sort_values("cm_per_order", ascending=False)

        store_ord = store_df.sort_values("cm_per_order", ascending=True)
        col_s1, col_s2 = st.columns(2)
        with col_s1:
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
            fig_s_ord.update_xaxes(title_text="Orders", range=[0, store_ord["orders"].max() * 1.15])
            fig_s_ord.update_yaxes(categoryorder="array", categoryarray=store_ord["store_id"].tolist(), automargin=True)
            style_fig(fig_s_ord, height=340, show_legend=True)
            st.plotly_chart(fig_s_ord, use_container_width=True)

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

# ==============================================================================
# TAB 2: EXPERIMENT ANALYSIS (M4 + DAYTIME HALO)
# ==============================================================================
with tab_exp:
    ab = run_ab_suite(orders, exp)
    n_t, n_c, _, p_srm = ab["srm"]
    p_pre_ord, p_pre_gmv = ab["pre_balance"]

    st.subheader("Randomisation & Pre-Launch Balance")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Assigned Users (Free Delivery / Control)", f"{n_t:,} / {n_c:,}")
    s2.metric("Sample Ratio Mismatch p-value", f"{p_srm:.4f}")
    s3.metric("Pre-Launch Orders Balance p-value", f"{p_pre_ord:.4f}")
    s4.metric("Pre-Launch GMV Balance p-value", f"{p_pre_gmv:.4f}")

    st.subheader("Intent-to-Treat Experiment Results (Weeks 9–16)")
    st.dataframe(ab["itt"], use_container_width=True, hide_index=True)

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
    st.dataframe(ab["halo_summary"], use_container_width=True, hide_index=True)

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
            st.markdown("**City-Level Night Demand (Actual vs Forecast)**")
            fig_fc = go.Figure()
            for city_name in sorted(wk_city["city"].unique()):
                act = wk_city[wk_city["city"] == city_name].sort_values("week_num")
                fct = fc_df[fc_df["city"] == city_name].sort_values("week_num")
                col = CITY_COLORS.get(city_name, PRIMARY_BLUE)
                fig_fc.add_trace(go.Scatter(
                    x=act["week_num"], y=act["night_orders"],
                    mode="lines+markers", name=city_name,
                    line=dict(color=col, width=2.5), marker=dict(size=6),
                ))
                bridge_x = [act["week_num"].iloc[-1]] + fct["week_num"].tolist()
                bridge_y = [act["night_orders"].iloc[-1]] + fct["night_orders"].tolist()
                fig_fc.add_trace(go.Scatter(
                    x=bridge_x, y=bridge_y,
                    mode="lines+markers", name=f"{city_name} (Forecast)",
                    showlegend=False,
                    line=dict(color=col, width=2.5, dash="dash"),
                    marker=dict(size=6, symbol="diamond"),
                ))
            fig_fc.add_vline(
                x=16.5, line_dash="dot", line_color=SLATE_GRAY,
                annotation_text="Forecast", annotation_font_color=TEXT_COLOR,
            )
            fig_fc.update_layout(hovermode="x unified")
            fig_fc.update_xaxes(title_text="Week Number", dtick=2)
            fig_fc.update_yaxes(title_text="Night Orders")
            style_fig(fig_fc, height=380, show_legend=True)
            st.plotly_chart(fig_fc, use_container_width=True)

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
            style_fig(fig_tot, height=380, show_legend=True)
            st.plotly_chart(fig_tot, use_container_width=True)

        st.markdown("**Forecasted Weekly Night Orders**")
        fc_pivot = fc_df.pivot(index="week_num", columns="city", values="night_orders")
        fc_pivot["Total Night Orders"] = fc_pivot.sum(axis=1)
        fc_pivot = fc_pivot.reset_index().rename(columns={"week_num": "Week Number"})
        st.dataframe(fc_pivot.round(0), use_container_width=True, hide_index=True)

        st.markdown("**Week 20 Prediction Intervals (95% Confidence)**")
        pi_tbl = fc_df[fc_df["week_num"] == 20][["city", "night_orders", "pi_low", "pi_high"]].rename(columns={
            "city": "City",
            "night_orders": "Week 20 Forecast",
            "pi_low": "95% Prediction Interval (Low)",
            "pi_high": "95% Prediction Interval (High)",
        })
        st.dataframe(pi_tbl, use_container_width=True, hide_index=True)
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

        exp_piv = fc_exp_df.pivot(index="week_num", columns="experiment_group", values="night_orders")
        exp_piv["Total Night Orders"] = exp_piv.sum(axis=1)
        exp_piv = exp_piv.reset_index().rename(columns={
            "week_num": "Week Number",
            "control": "Control",
            "free_delivery": "Free Delivery",
        })
        st.dataframe(exp_piv.round(0), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: KEY INFERENCES (DATA-DRIVEN SYNTHESIS)
# ==============================================================================
@st.cache_data
def compute_inference_metrics(_orders_df: pd.DataFrame, _store_nights: pd.DataFrame):
    """Compute post-launch unit economics and operational benchmarks once for Key Inferences."""
    sl_all = _orders_df.loc[_orders_df["since_launch"]]
    sl_n = sl_all.loc[sl_all["is_night"]]
    sl_d = sl_all.loc[~sl_all["is_night"]]

    total_n_store_cost = float(_store_nights["night_store_cost"].sum())
    n_tot_cm = float(sl_n["var_margin"].sum() - total_n_store_cost)
    n_cm_po = n_tot_cm / len(sl_n)
    d_tot_cm = float(sl_d["var_margin"].sum())
    d_cm_po = d_tot_cm / len(sl_d)

    city_sc = _store_nights.groupby("city", observed=True)["night_store_cost"].sum()
    city_n = sl_n.groupby("city", as_index=False, observed=True).agg(orders=("order_id", "count"), var_tot=("var_margin", "sum"))
    city_n["store_cost"] = city_n["city"].map(city_sc).astype(float)
    city_n["total_cm"] = city_n["var_tot"] - city_n["store_cost"]
    city_n["cm_po"] = city_n["total_cm"] / city_n["orders"]
    city_n = city_n.sort_values("cm_po")

    store_n_agg = _store_nights.groupby(["store_id", "city"], as_index=False, observed=True).agg(
        orders=("night_orders", "sum"), total_cm=("night_cm", "sum")
    )
    store_n_agg["cm_po"] = store_n_agg["total_cm"] / store_n_agg["orders"]

    hb_n = sl_n.groupby("hour_band", as_index=False, observed=True).agg(orders=("order_id", "count"), var_tot=("var_margin", "sum"))
    hb_n["cm_po"] = (hb_n["var_tot"] - (total_n_store_cost / 4.0)) / hb_n["orders"]
    hb_n = hb_n.sort_values("cm_po", ascending=False)

    return {
        "n_orders": len(sl_n),
        "n_var_po": float(sl_n["var_margin"].mean()),
        "n_store_po": total_n_store_cost / len(sl_n),
        "n_tot_cm": n_tot_cm,
        "n_cm_po": n_cm_po,
        "d_tot_cm": d_tot_cm,
        "d_cm_po": d_cm_po,
        "city_n": city_n,
        "store_n_agg": store_n_agg,
        "hb_n": hb_n,
        "n_repeat": float(100.0 * (sl_n.groupby("customer_id")["order_id"].count() >= 2).mean()),
        "n_ontime": float(100.0 * sl_n["on_time"].mean()),
        "d_ontime": float(100.0 * sl_d["on_time"].mean()),
        "n_refund": float(100.0 * sl_n["refund_amt"].sum() / sl_n["gmv"].sum()),
        "d_refund": float(100.0 * sl_d["refund_amt"].sum() / sl_d["gmv"].sum()),
    }


with tab_inf:
    st.subheader("Key Analytical Inferences")

    inf = compute_inference_metrics(orders, store_nights)
    n_tot_cm, n_cm_po = inf["n_tot_cm"], inf["n_cm_po"]
    d_tot_cm, d_cm_po = inf["d_tot_cm"], inf["d_cm_po"]
    city_n = inf["city_n"]
    worst_city = city_n.iloc[0]
    best_city = city_n.iloc[-1]
    hyd_gur_loss_share = 100.0 * city_n[city_n["city"].isin(["Hyderabad", "Gurugram"])]["total_cm"].sum() / n_tot_cm

    store_n_agg = inf["store_n_agg"]
    profitable_stores = int((store_n_agg["total_cm"] > 0).sum())
    top_store = store_n_agg.sort_values("total_cm", ascending=False).iloc[0]

    best_hb = inf["hb_n"].iloc[0]
    worst_hb = inf["hb_n"].iloc[-1]

    ab_inf = run_ab_suite(orders, exp)
    itt_tbl = ab_inf["itt"].set_index("Metric")
    wk_inf = ab_inf["weekly"]
    w9_lift = float(wk_inf.loc[wk_inf["week_num"] == 9, "lift_pct"].iloc[0])
    w16_lift = float(wk_inf.loc[wk_inf["week_num"] == 16, "lift_pct"].iloc[0])
    halo_row = ab_inf["halo_summary"].iloc[0]

    # Filtered snapshot metrics
    f_orders = len(df)
    f_cm_po = ((df["var_margin"].sum() - fixed_store_cost) / f_orders) if f_orders else 0.0
    f_tot_cm = float(df["var_margin"].sum() - fixed_store_cost) if f_orders else 0.0

    ir1_1, ir1_2 = st.columns(2)
    ir1_1.metric("Night Contribution Margin / Order", f"₹{n_cm_po:.2f}", f"vs ₹{d_cm_po:.2f} Day")
    ir1_2.metric("Profitable Night Stores", f"{profitable_stores} / {len(store_n_agg)}", f"Top: {top_store['store_id']} (+₹{top_store['cm_po']:.2f})")

    ir2_1, ir2_2 = st.columns(2)
    ir2_1.metric("Novelty Lift Decay (Wk 9 → Wk 16)", f"{w9_lift:+.1f}% → {w16_lift:+.2f}%", "Subsidy lift faded to zero")
    ir2_2.metric("Current Filter Margin / Order", f"₹{f_cm_po:.2f}", f"{f_orders:,} orders (₹{f_tot_cm:,.0f})")

    st.divider()

    col_inf1, col_inf2 = st.columns(2)
    with col_inf1:
        st.markdown("#### 1. Unit Economics & Footprint Inferences")
        st.markdown(
            f"""
            - **Night operations currently burn cash:** Post-launch night orders earn **₹{n_cm_po:.2f}/order** (**₹{n_tot_cm:,.0f}** total loss across {inf['n_orders']:,} orders), compared to **+₹{d_cm_po:.2f}/order** (**+₹{d_tot_cm:,.0f}**) during the day.
            - **Fixed store overhead + high rider pay drive the deficit:** Night variable margin (**₹{inf['n_var_po']:.2f}/order** after ₹58 rider & ₹7 packaging) is overwhelmed by **₹{inf['n_store_po']:.2f}/order** in allocated night dark-store cost (`₹2,060,800` across 16 stores × 56 nights).
            - **Losses concentrate heavily in low-density cities:** **{worst_city['city']}** loses **₹{worst_city['cm_po']:.2f}/order**, and together Hyderabad and Gurugram drive **{hyd_gur_loss_share:.1f}%** of all night losses. **{best_city['city']}** is near break-even at **₹{best_city['cm_po']:.2f}/order**.
            - **Demand drops sharply after 1 AM:** Only **{best_hb['hour_band']}** is profitable (**+₹{best_hb['cm_po']:.2f}/order**), while **{worst_hb['hour_band']}** loses **₹{worst_hb['cm_po']:.2f}/order**.
            """
        )

    with col_inf2:
        st.markdown("#### 2. Experiment, Retention & Forecast Inferences")
        st.markdown(
            f"""
            - **Free delivery lifted volume temporarily, not conversion or basket size:** Night orders per assigned user rose **+{itt_tbl.loc['Night Orders per Assigned User', 'Lift (%)']:.2f}%** (`p = {itt_tbl.loc['Night Orders per Assigned User', 'p-value']:.4f}`), while user conversion (`p = {itt_tbl.loc['Night Conversion Rate', 'p-value']:.4f}`) and AOV (`p = {itt_tbl.loc['Night Average Order Value (₹)', 'p-value']:.4f}`) showed no significant change.
            - **Waiving delivery fees destroyed unit margin:** Variable margin per assigned user fell **{itt_tbl.loc['Night Variable Margin per Assigned User (₹)', 'Lift (%)']:.2f}%** (`₹{itt_tbl.loc['Night Variable Margin per Assigned User (₹)', 'Control']:.2f}` → `₹{itt_tbl.loc['Night Variable Margin per Assigned User (₹)', 'Free Delivery']:.2f}`).
            - **100% novelty decay over 8 weeks:** Lift collapsed from **+{w9_lift:.2f}% in Week 9** to **{w16_lift:+.2f}% in Week 16**.
            - **No daytime habit halo:** Daytime order change showed Difference-in-Differences = **{halo_row['Difference-in-Differences']:+.4f}** orders/user (`p = {halo_row['p-value']:.4f}`, statistically insignificant).
            - **High repeat rate & operational contrast:** Night repeat rate is **{inf['n_repeat']:.2f}%**, On-Time % is higher at night (**{inf['n_ontime']:.2f}%** vs **{inf['d_ontime']:.2f}%** day), but refund rate is also higher (**{inf['n_refund']:.2f}%** vs **{inf['d_refund']:.2f}%**).
            """
        )

    st.markdown("#### 3. Data-Driven Action Summary")
    action_df = pd.DataFrame([
        {
            "Area": "City Footprint",
            "Data Finding": f"Hyderabad (₹{city_n.loc[city_n['city']=='Hyderabad', 'cm_po'].iloc[0]:.2f}/order) & Gurugram (₹{city_n.loc[city_n['city']=='Gurugram', 'cm_po'].iloc[0]:.2f}/order) = {hyd_gur_loss_share:.0f}% of losses",
            "Recommended Action": "Pause 00:00–04:00 operations in Hyderabad & Gurugram",
            "Expected Outcome": "Eliminates ~₹529k in 8-week night burn",
        },
        {
            "Area": "Operating Hours",
            "Data Finding": f"00:00–01:00 earns +₹{best_hb['cm_po']:.2f}/order vs 02:00–04:00 bleeding -₹48 to -₹125/order",
            "Recommended Action": "Restrict Bengaluru & Mumbai nights to 00:00–02:00 IST",
            "Expected Outcome": "Captures peak midnight demand while cutting low-volume fixed store waste",
        },
        {
            "Area": "Pricing & Promo",
            "Data Finding": f"Free delivery cut margin/user by -31.0% and decayed to {w16_lift:+.2f}% by Week 16",
            "Recommended Action": "End blanket free delivery; require Minimum Order Value ≥ ₹599",
            "Expected Outcome": "Protects ₹25 fee revenue and lifts basket contribution margin",
        },
        {
            "Area": "Rider Shifts",
            "Data Finding": "22:00–24:00 generates +₹90.02/order CM vs -₹124.64/order in 03:00–04:00",
            "Recommended Action": "Shift 02:00–04:00 night riders into 22:00–01:00 peak shifts",
            "Expected Outcome": "Improves daytime/late-evening On-Time % without idle rider cost",
        },
    ])
    st.table(action_df.set_index("Area"))

# ==============================================================================
# TAB 5: ASK THE DATA (Text-to-SQL via DuckDB + Gemini)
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
        if not api_key:
            st.error("Gemini API key is required.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.write(user_q)

            with st.chat_message("assistant"):
                try:
                    client = genai.Client(api_key=api_key)
                    raw_sql_text = generate_sql_with_fallback(client, f"{SCHEMA_PROMPT}\n\nUser Question: {user_q}")
                    sql_match = re.search(r"```sql\s*(.*?)\s*```", raw_sql_text, re.DOTALL | re.IGNORECASE)
                    sql_query = sql_match.group(1).strip() if sql_match else raw_sql_text.strip()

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

                        summary_text = generate_sql_with_fallback(
                            client,
                            f"Question: {user_q}\nSQL Result:\n{res_df.head(20).to_string(index=False)}\n\nSummarize concisely in 2-3 bullet points using ₹ for currency.",
                        )
                        st.markdown(summary_text)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": summary_text,
                            "df": res_df,
                        })
                except Exception as e:
                    st.error(f"Query failed: {e}")
