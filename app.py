import os
import re
import time

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats
import streamlit as st
from google import genai

st.set_page_config(
    page_title="Zippto Night Owl — Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stToolbarActions"],
    [data-testid="stMainMenu"],
    [data-testid="stStatusWidget"],
    [data-testid="stDecoration"],
    #MainMenu,
    .stDeployButton,
    footer {
        display: none !important;
        visibility: hidden !important;
    }
    .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
    div[data-testid="metric-container"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 10px 14px;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.35rem; }
    div[data-testid="stMetricLabel"] { font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

ALL_BANDS = ["00:00-01:00", "01:00-02:00", "02:00-03:00", "03:00-04:00", "06:00-22:00", "22:00-24:00"]
NIGHT_BANDS = ["00:00-01:00", "01:00-02:00", "02:00-03:00", "03:00-04:00"]
DAY_BANDS = ["06:00-22:00", "22:00-24:00"]
STORE_NIGHT_COST = 2300.0
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash"]
FORBIDDEN_SQL_RE = re.compile(r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|COPY)\b", re.IGNORECASE)


@st.cache_data
def load_data():
    """Load cleaned delivered orders, stores, experiment assignments, and post-launch store-night spine."""
    orders = pd.read_parquet("cleaned_data/orders_delivered.parquet")
    stores = pd.read_csv("cleaned_data/stores.csv")
    exp = pd.read_csv("cleaned_data/experiment_assignment.csv")

    sl_dates = sorted(orders.loc[orders["since_launch"], "date_ist"].unique())
    night_stores = stores[stores["night_enabled"] == True][["store_id", "city"]].copy()
    store_nights = night_stores.merge(pd.DataFrame({"date_ist": sl_dates}), how="cross")
    store_nights["night_store_cost"] = STORE_NIGHT_COST

    sn_agg = (
        orders[orders["since_launch"] & orders["is_night"]]
        .groupby(["store_id", "date_ist"], as_index=False)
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


def run_ab_suite(orders_df: pd.DataFrame, exp_df: pd.DataFrame):
    """Compute randomisation checks, ITT experiment metrics with 95% CIs, weekly novelty lift, and daytime halo DiD."""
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
        sl_night.groupby(["week_num", "experiment_group"], as_index=False)["order_id"]
        .count()
        .rename(columns={"order_id": "night_orders"})
    )
    wk["assigned_users"] = wk["experiment_group"].map(grp_counts)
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

# --- SIDEBAR FILTERS ---
st.sidebar.title("Filters")
period = st.sidebar.radio(
    "Period",
    ["Since Launch (Weeks 9–16)", "All 16 Weeks", "Pre-Launch (Weeks 1–8)"],
    index=0,
)
window_focus = st.sidebar.radio(
    "Time Window",
    ["All Hours", "Night (00:00–04:00 IST)", "Day (04:00–24:00 IST)"],
    index=0,
)
cities = st.sidebar.multiselect("City", ALL_CITIES, default=ALL_CITIES)

default_bands = NIGHT_BANDS if window_focus == "Night (00:00–04:00 IST)" else (
    DAY_BANDS if window_focus == "Day (04:00–24:00 IST)" else ALL_BANDS
)
hour_bands = st.sidebar.multiselect("Hour Band (IST)", ALL_BANDS, default=default_bands)

default_weeks = list(range(9, 17)) if period == "Since Launch (Weeks 9–16)" else (
    list(range(1, 9)) if period == "Pre-Launch (Weeks 1–8)" else list(range(1, 17))
)
weeks = st.sidebar.multiselect("Week Number", sorted(orders["week_num"].unique()), default=default_weeks)
exp_groups = st.sidebar.multiselect("Experiment Group", ["free_delivery", "control"], default=["free_delivery", "control"])

df = orders.copy()
if period == "Since Launch (Weeks 9–16)":
    df = df[df["since_launch"]]
elif period == "Pre-Launch (Weeks 1–8)":
    df = df[~df["since_launch"]]

df = df[
    df["city"].isin(cities)
    & df["hour_band"].isin(hour_bands)
    & df["week_num"].isin(weeks)
    & df["experiment_group"].isin(exp_groups)
]

fixed_store_cost = compute_fixed_store_cost(stores, exp, cities, hour_bands, weeks, exp_groups, period)
post_weeks = [w for w in weeks if w >= 9] if period != "Pre-Launch (Weeks 1–8)" else []
selected_night_bands = [b for b in hour_bands if b in NIGHT_BANDS]
exp_share = float(exp["experiment_group"].isin(exp_groups).mean()) if exp_groups else 0.0

st.title("Zippto Night Owl Analytics")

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
    total_gmv = df["gmv"].sum()
    aov = df["gmv"].mean() if total_orders else 0.0
    on_time_pct = 100.0 * df["on_time"].mean() if total_orders else 0.0
    cust_cnt = df.groupby("customer_id")["order_id"].count()
    repeat_rate = 100.0 * (cust_cnt >= 2).mean() if len(cust_cnt) else 0.0
    cm_per_order = (df["var_margin"].sum() - fixed_store_cost) / total_orders if total_orders else 0.0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Orders", f"{total_orders:,}")
    c2.metric("GMV", f"₹{total_gmv / 1e6:.2f}M")
    c3.metric("Average Order Value", f"₹{aov:.2f}")
    c4.metric("Contribution Margin / Order", f"₹{cm_per_order:.2f}")
    c5.metric("Repeat Rate", f"{repeat_rate:.1f}%")
    c6.metric("On-Time %", f"{on_time_pct:.1f}%")

    st.divider()

    if total_orders == 0:
        st.warning("No orders match the current filter selection.")
    else:
        col_l, col_r = st.columns(2)
        n_night_stores = int(stores[stores["city"].isin(cities)]["night_enabled"].sum())
        store_cost_per_band = n_night_stores * (len(post_weeks) * 7) * (STORE_NIGHT_COST / 4.0) * exp_share

        with col_l:
            st.subheader("Orders & Contribution Margin by Hour Band")
            hb = df.groupby("hour_band", as_index=False).agg(
                orders=("order_id", "count"),
                var_margin_tot=("var_margin", "sum"),
            )
            hb["store_cost"] = np.where(hb["hour_band"].isin(NIGHT_BANDS), store_cost_per_band, 0.0)
            hb["cm_per_order"] = (hb["var_margin_tot"] - hb["store_cost"]) / hb["orders"]
            hb["hour_band"] = pd.Categorical(hb["hour_band"], categories=ALL_BANDS, ordered=True)
            hb = hb.sort_values("hour_band")

            fig_hb = px.bar(
                hb,
                x="hour_band",
                y="orders",
                color="cm_per_order",
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
                text=hb["cm_per_order"].map(lambda x: f"₹{x:.1f}"),
                labels={"hour_band": "Hour Band (IST)", "orders": "Orders", "cm_per_order": "Contribution Margin / Order (₹)"},
            )
            fig_hb.update_traces(textposition="outside", cliponaxis=False)
            fig_hb.update_layout(height=360, margin=dict(t=30, b=20))
            st.plotly_chart(fig_hb, use_container_width=True)

        with col_r:
            st.subheader("Contribution Margin per Order by City")
            city_stores = stores.groupby("city")["night_enabled"].sum()
            by_city = df.groupby("city", as_index=False).agg(
                orders=("order_id", "count"),
                var_margin_tot=("var_margin", "sum"),
            )
            by_city["store_cost"] = (
                by_city["city"].map(city_stores)
                * (len(post_weeks) * 7)
                * (STORE_NIGHT_COST / 4.0)
                * len(selected_night_bands)
                * exp_share
            )
            by_city["cm_per_order"] = (by_city["var_margin_tot"] - by_city["store_cost"]) / by_city["orders"]
            by_city = by_city.sort_values("cm_per_order")

            min_v, max_v = by_city["cm_per_order"].min(), by_city["cm_per_order"].max()
            span = max(abs(max_v - min_v), 25.0)
            x_min = min(0.0, min_v) - 0.35 * span
            x_max = max(0.0, max_v) + 0.30 * span

            fig_city = px.bar(
                by_city,
                x="cm_per_order",
                y="city",
                orientation="h",
                color="cm_per_order",
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
                text=by_city["cm_per_order"].map(lambda x: f"₹{x:.2f}"),
                labels={"cm_per_order": "Contribution Margin per Order (₹)", "city": ""},
            )
            fig_city.update_traces(textposition="auto", cliponaxis=False)
            fig_city.update_coloraxes(showscale=False)
            fig_city.update_xaxes(range=[x_min, x_max])
            fig_city.update_yaxes(automargin=True)
            fig_city.update_layout(height=360, margin=dict(t=30, b=20, l=10, r=20), showlegend=False)
            st.plotly_chart(fig_city, use_container_width=True)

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
            .groupby("store_id", as_index=False)
            .agg(
                orders=("order_id", "count"),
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
        wk_long = wk_df.melt(
            id_vars="week_num",
            value_vars=["control", "free_delivery"],
            var_name="Experiment Group",
            value_name="Night Orders per User",
        )
        fig_n1 = px.line(
            wk_long,
            x="week_num",
            y="Night Orders per User",
            color="Experiment Group",
            markers=True,
            color_discrete_map={"free_delivery": "#2563EB", "control": "#94A3B8"},
            labels={"week_num": "Week Number"},
        )
        fig_n1.update_layout(height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig_n1, use_container_width=True)

    with col_n2:
        st.subheader("Weekly Lift % (Novelty Decay)")
        fig_n2 = px.bar(
            wk_df,
            x="week_num",
            y="lift_pct",
            text=wk_df["lift_pct"].map(lambda x: f"{x:+.1f}%"),
            color="lift_pct",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            labels={"week_num": "Week Number", "lift_pct": "Lift vs Control (%)"},
        )
        fig_n2.update_traces(textposition="outside", cliponaxis=False)
        fig_n2.update_coloraxes(showscale=False)
        fig_n2.update_yaxes(range=[-8, 46])
        fig_n2.update_layout(height=340, margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig_n2, use_container_width=True)

    st.subheader("Daytime Halo Effect (Difference-in-Differences)")
    fig_halo = px.bar(
        ab["halo_plot"],
        x="Experiment Group",
        y="Daytime Orders per User",
        color="Period",
        barmode="group",
        text=ab["halo_plot"]["Daytime Orders per User"].map(lambda x: f"{x:.3f}"),
        color_discrete_map={"Pre-Launch (Weeks 1–8)": "#94A3B8", "Post-Launch (Weeks 9–16)": "#2563EB"},
    )
    fig_halo.update_traces(textposition="outside", cliponaxis=False)
    fig_halo.update_layout(height=320, margin=dict(t=20, b=20))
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
            sl_night.groupby(["city", "week_num"], as_index=False)["order_id"]
            .count()
            .rename(columns={"order_id": "night_orders"})
        )
        f_rows = []
        for city, grp in wk_city.groupby("city"):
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
        combined = pd.concat([wk_city, fc_df[["city", "week_num", "night_orders", "type"]]], ignore_index=True)

        fig_fc = px.line(
            combined,
            x="week_num",
            y="night_orders",
            color="city",
            line_dash="type",
            markers=True,
            labels={"week_num": "Week Number", "night_orders": "Night Orders", "city": "City", "type": "Series"},
        )
        fig_fc.add_vline(x=16.5, line_dash="dot", line_color="#64748B", annotation_text="Forecast Start")
        fig_fc.update_layout(height=380, margin=dict(t=20, b=20))
        st.plotly_chart(fig_fc, use_container_width=True)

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
            sl_night.groupby(["experiment_group", "week_num"], as_index=False)["order_id"]
            .count()
            .rename(columns={"order_id": "night_orders"})
        )
        f_exp_rows = []
        for grp_name, grp in wk_exp.groupby("experiment_group"):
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
        comb_exp = pd.concat([wk_exp, fc_exp_df], ignore_index=True)
        fig_fc_exp = px.line(
            comb_exp,
            x="week_num",
            y="night_orders",
            color="experiment_group",
            line_dash="type",
            markers=True,
            labels={"week_num": "Week Number", "night_orders": "Night Orders", "experiment_group": "Experiment Group", "type": "Series"},
        )
        fig_fc_exp.add_vline(x=16.5, line_dash="dot", line_color="#64748B", annotation_text="Forecast Start")
        fig_fc_exp.update_layout(height=380, margin=dict(t=20, b=20))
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
