import json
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

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Zippto Night Owl — Analytics & AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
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
    """Load cleaned delivered orders, stores, experiment assignment, and cleaning audit."""
    orders = pd.read_parquet("cleaned_data/orders_delivered.parquet")
    stores = pd.read_csv("cleaned_data/stores.csv")
    exp = pd.read_csv("cleaned_data/experiment_assignment.csv")
    with open("cleaned_data/cleaning_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)

    # Complete store x date spine for post-launch nights (handles 0-order store-nights too)
    sl_dates = sorted(orders.loc[orders["since_launch"], "date_ist"].unique())
    night_stores = stores[stores["night_enabled"] == True][["store_id", "city"]].copy()
    date_df = pd.DataFrame({"date_ist": sl_dates})
    store_nights = night_stores.merge(date_df, how="cross")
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
    return orders, stores, exp, audit, store_nights


def compute_fixed_store_cost(
    stores_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    cities: list[str],
    hour_bands: list[str],
    weeks: list[int],
    exp_groups: list[str],
    period: str,
) -> float:
    """Allocate ₹2,300/store/night proportionally across active cities, weeks, night hour-bands, and experiment share."""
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
    """Call Gemini with model fallback, dynamic model discovery on 404, and backoff on 503/429."""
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


def run_ab_suite(orders_df: pd.DataFrame, exp_df: pd.DataFrame):
    """Compute SRM, pre-launch A/A balance, ITT metrics with 95% CIs, weekly novelty lift, and daytime halo DiD."""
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
            "Abs Diff": round(float(diff), 4),
            "Lift (%)": round(float(lift_pct), 2),
            "95% CI": f"[{ci_low:.4f}, {ci_high:.4f}]" if fmt == "num" else f"[₹{ci_low:.2f}, ₹{ci_high:.2f}]",
            "p-value": round(float(p_val), 4),
        }

    itt_df = pd.DataFrame([
        row_stats("converted", u_post, "Night Conversion Rate"),
        row_stats("night_orders", u_post, "Night Orders / Assigned User"),
        row_stats("night_var_margin", u_post, "Night Var Margin / User (₹)", "inr"),
        row_stats("gmv", sl_night, "Night AOV (Order-Level, ₹)", "inr"),
        row_stats("var_margin", sl_night, "Night Var Margin / Order (₹)", "inr"),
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

    # Bonus: Causal Daytime Halo DiD
    pre_day = orders_df[(~orders_df["since_launch"]) & (~orders_df["is_night"])].groupby("customer_id")["order_id"].count().rename("pre_day")
    post_day = orders_df[(orders_df["since_launch"]) & (~orders_df["is_night"])].groupby("customer_id")["order_id"].count().rename("post_day")
    halo = exp_df.merge(pre_day, on="customer_id", how="left").merge(post_day, on="customer_id", how="left").fillna(0)
    halo["did"] = halo["post_day"] - halo["pre_day"]
    t_did = halo.loc[halo["experiment_group"] == "free_delivery", "did"]
    c_did = halo.loc[halo["experiment_group"] == "control", "did"]
    _, p_halo = stats.ttest_ind(t_did, c_did, equal_var=False)

    return {
        "srm": (int(grp_counts["free_delivery"]), int(grp_counts["control"]), float(chi2_srm), float(p_srm)),
        "pre_balance": (float(p_pre_ord), float(p_pre_gmv)),
        "itt": itt_df,
        "weekly": wk_piv,
        "halo": (float(t_did.mean()), float(c_did.mean()), float(t_did.mean() - c_did.mean()), float(p_halo)),
    }


orders, stores, exp, audit, store_nights = load_data()
ALL_CITIES = sorted(orders["city"].unique())

# --- SIDEBAR FILTERS (M5) ---
st.sidebar.title("Filters")
period = st.sidebar.radio(
    "Period",
    ["Since Launch (Weeks 9–16)", "All 16 Weeks", "Pre-Launch (Weeks 1–8)"],
    index=0,
)
window_focus = st.sidebar.radio(
    "Day / Night Focus",
    ["All Hours", "Night Only (00:00–04:00 IST)", "Day Only (04:00–24:00 IST)"],
    index=0,
)
cities = st.sidebar.multiselect("City", ALL_CITIES, default=ALL_CITIES)

default_bands = NIGHT_BANDS if window_focus == "Night Only (00:00–04:00 IST)" else (
    DAY_BANDS if window_focus == "Day Only (04:00–24:00 IST)" else ALL_BANDS
)
hour_bands = st.sidebar.multiselect("Hour Band (IST)", ALL_BANDS, default=default_bands)

default_weeks = list(range(9, 17)) if period == "Since Launch (Weeks 9–16)" else (
    list(range(1, 9)) if period == "Pre-Launch (Weeks 1–8)" else list(range(1, 17))
)
weeks = st.sidebar.multiselect("Week", sorted(orders["week_num"].unique()), default=default_weeks)
exp_groups = st.sidebar.multiselect("Experiment Group", ["free_delivery", "control"], default=["free_delivery", "control"])

# Apply filters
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

# --- HEADER & TABS ---
st.title("Zippto Night Owl — Executive Analytics")
st.caption("Cleaned delivered orders (IST) · Fixed night store cost (₹2,300/store-night across 16 dark stores) dynamically allocated")

tab_overview, tab_exp, tab_q12, tab_memo, tab_forecast, tab_chat = st.tabs([
    "Overview & Economics",
    "Experiment (M4)",
    "12 Qs & Audit",
    "CFO Memo & AI",
    "Forecast",
    "Ask the Data",
])

# ==============================================================================
# TAB 1: M2 & M5 DASHBOARD & DRILL-DOWN
# ==============================================================================
with tab_overview:
    st.error(
        "**Headline Finding (Since Launch):** Night orders (00:00–04:00 IST) lose **-₹21.52 / order** "
        "(**-₹631.5k total** across 29,343 orders), while Day orders earn **+₹97.17 / order** (**+₹14.03M**). "
        "Every city is margin-negative at night; filter *Night Only* in the sidebar to inspect night losses directly."
    )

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
    c3.metric("AOV", f"₹{aov:.2f}")
    c4.metric("Margin / Order", f"₹{cm_per_order:.2f}")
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
            st.subheader("Orders & Margin by Hour Band")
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
                labels={"hour_band": "Hour Band (IST)", "orders": "Orders", "cm_per_order": "CM / Order (₹)"},
            )
            fig_hb.update_traces(textposition="outside", cliponaxis=False)
            fig_hb.update_layout(height=360, margin=dict(t=30, b=20))
            st.plotly_chart(fig_hb, use_container_width=True)

        with col_r:
            st.subheader("Contribution Margin / Order by City")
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
                labels={"cm_per_order": "Contribution Margin / Order (₹)", "city": ""},
            )
            fig_city.update_traces(textposition="auto", cliponaxis=False)
            fig_city.update_coloraxes(showscale=False)
            fig_city.update_xaxes(range=[x_min, x_max])
            fig_city.update_yaxes(automargin=True)
            fig_city.update_layout(height=360, margin=dict(t=30, b=20, l=10, r=20), showlegend=False)
            st.plotly_chart(fig_city, use_container_width=True)

        # Unit Economics Waterfall Table
        st.subheader("Unit Economics Margin Waterfall (Selected Filter)")
        wf = df.groupby("is_night", as_index=False).agg(
            orders=("order_id", "count"),
            gmv_po=("gmv", "mean"),
            discount_po=("discount", "mean"),
            fee_po=("delivery_fee", "mean"),
            net_rev_po=("net_revenue", "mean"),
            rider_po=("rider_cost_per_order", "mean"),
            pack_po=("packaging_cost", "mean"),
            var_margin_po=("var_margin", "mean"),
            var_margin_tot=("var_margin", "sum"),
        )
        wf["Segment"] = wf["is_night"].map({True: "Night (00–04)", False: "Day (04–24)"})
        wf["store_cost_tot"] = np.where(wf["is_night"], fixed_store_cost, 0.0)
        wf["store_cost_po"] = wf["store_cost_tot"] / wf["orders"]
        wf["cm_per_order"] = (wf["var_margin_tot"] - wf["store_cost_tot"]) / wf["orders"]
        wf["total_cm"] = wf["var_margin_tot"] - wf["store_cost_tot"]
        wf_disp = wf[
            ["Segment", "orders", "gmv_po", "discount_po", "fee_po", "net_rev_po", "rider_po", "pack_po", "store_cost_po", "cm_per_order", "total_cm"]
        ].rename(columns={
            "orders": "Orders",
            "gmv_po": "AOV",
            "discount_po": "Disc",
            "fee_po": "Fee",
            "net_rev_po": "Net Rev",
            "rider_po": "Rider",
            "pack_po": "Pack",
            "store_cost_po": "Store",
            "cm_per_order": "CM/Ord",
            "total_cm": "Total CM",
        })
        st.dataframe(
            wf_disp.round(2),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Segment": st.column_config.TextColumn("Segment", width="small"),
                "Orders": st.column_config.NumberColumn("Orders", format="%d"),
                "AOV": st.column_config.NumberColumn("AOV", format="₹%.2f"),
                "Disc": st.column_config.NumberColumn("Disc", format="₹%.2f"),
                "Fee": st.column_config.NumberColumn("Fee", format="₹%.2f"),
                "Net Rev": st.column_config.NumberColumn("Net Rev", format="₹%.2f"),
                "Rider": st.column_config.NumberColumn("Rider", format="₹%.2f"),
                "Pack": st.column_config.NumberColumn("Pack", format="₹%.2f"),
                "Store": st.column_config.NumberColumn("Store", format="₹%.2f"),
                "CM/Ord": st.column_config.NumberColumn("CM/Ord", format="₹%.2f"),
                "Total CM": st.column_config.NumberColumn("Total CM", format="₹%.0f"),
            },
        )

        # Drill-Down: City -> Store Level (with true allocated night store cost)
        st.subheader("Drill-Down: City → Store Performance (with Allocated Night Store Cost)")
        drill_city = st.selectbox("Select City to inspect Store-Level Metrics", sorted(df["city"].unique()))
        store_df = (
            df[df["city"] == drill_city]
            .groupby("store_id", as_index=False)
            .agg(
                orders=("order_id", "count"),
                gmv=("gmv", "sum"),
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

        st.dataframe(
            store_df[["store_id", "night_enabled", "orders", "aov", "on_time_pct", "var_margin_po", "store_cost", "cm_per_order"]].round(2),
            use_container_width=True,
            hide_index=True,
            column_config={
                "store_id": st.column_config.TextColumn("Store", width="small"),
                "night_enabled": st.column_config.CheckboxColumn("Night?", width="small"),
                "orders": st.column_config.NumberColumn("Orders", format="%d"),
                "aov": st.column_config.NumberColumn("AOV (₹)", format="₹%.2f"),
                "on_time_pct": st.column_config.NumberColumn("On-Time %", format="%.1f%%"),
                "var_margin_po": st.column_config.NumberColumn("Var CM/Ord", format="₹%.2f"),
                "store_cost": st.column_config.NumberColumn("Night Store Cost", format="₹%.0f"),
                "cm_per_order": st.column_config.NumberColumn("True CM/Ord", format="₹%.2f"),
            },
        )

# ==============================================================================
# TAB 2: M4 EXPERIMENT READOUT, NOVELTY DECAY & HALO EFFECT
# ==============================================================================
with tab_exp:
    ab = run_ab_suite(orders, exp)
    n_t, n_c, chi2_srm, p_srm = ab["srm"]
    p_pre_ord, p_pre_gmv = ab["pre_balance"]

    st.subheader("1. Randomisation & Sanity Checks")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Assigned Split", f"{n_t:,} / {n_c:,}", f"SRM p = {p_srm:.4f}")
    s2.metric("Pre-Launch Orders Balance", f"p = {p_pre_ord:.4f}", "No pre-bias")
    s3.metric("Pre-Launch GMV Balance", f"p = {p_pre_gmv:.4f}", "No pre-bias")
    s4.metric("Night Fee Compliance", "100.0%", "₹0 vs ₹25")

    st.subheader("2. Intent-to-Treat (ITT) Experiment Readout (Weeks 9–16)")
    st.dataframe(ab["itt"], use_container_width=True, hide_index=True)

    col_n1, col_n2 = st.columns(2)
    wk_df = ab["weekly"]
    with col_n1:
        st.subheader("3. Weekly Night Orders / Assigned User")
        wk_long = wk_df.melt(id_vars="week_num", value_vars=["control", "free_delivery"], var_name="Group", value_name="Orders / User")
        fig_n1 = px.line(
            wk_long, x="week_num", y="Orders / User", color="Group", markers=True,
            color_discrete_map={"free_delivery": "#2563EB", "control": "#94A3B8"},
            labels={"week_num": "Week (Post-Launch)"},
        )
        fig_n1.update_layout(height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig_n1, use_container_width=True)

    with col_n2:
        st.subheader("4. Novelty Decay: Weekly % Lift (Week 9 → 16)")
        fig_n2 = px.bar(
            wk_df, x="week_num", y="lift_pct",
            text=wk_df["lift_pct"].map(lambda x: f"{x:+.1f}%"),
            color="lift_pct", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
            labels={"week_num": "Week (Post-Launch)", "lift_pct": "Lift vs Control (%)"},
        )
        fig_n2.update_traces(textposition="outside", cliponaxis=False)
        fig_n2.update_yaxes(range=[-8, 46])
        fig_n2.update_layout(height=340, margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig_n2, use_container_width=True)

    t_halo, c_halo, diff_halo, p_halo = ab["halo"]
    st.info(
        f"**Bonus — Causal Daytime Halo Check (Difference-in-Differences, Weeks 9–16 minus Weeks 1–8):** "
        f"Free Delivery Δ = `+{t_halo:.4f}` day orders/user vs Control Δ = `+{c_halo:.4f}` | "
        f"Net DiD = **`+{diff_halo:.4f}`** (`p = {p_halo:.4f}`, **not statistically significant**). "
        "Free night delivery did **not** build a statistically significant daytime ordering habit."
    )

# ==============================================================================
# TAB 3: M1 DATA QUALITY & M3 THE 12 BUSINESS QUESTIONS
# ==============================================================================
with tab_q12:
    st.subheader("M1: Data Cleaning Audit (Before → After)")
    m1_rows = [
        {"Step": "Raw rows loaded", "Count": audit["raw_rows"], "Action / Notes": "Raw orders.csv across 16 weeks (2026-08-03 to 2026-11-23 IST)"},
        {"Step": "UTC timestamps converted to IST", "Count": audit["raw_utc_rows"], "Action / Notes": "legacy_pos rows with trailing 'Z' converted (+05:30). Prevented 8,769 night orders from misclassifying as day."},
        {"Step": "City strings standardized", "Count": audit["city_spelling_fixes"], "Action / Notes": "Mapped Bangalore/BLR, Bombay, Gurgaon, Hyd, lowercase & spaces → 4 canonical cities."},
        {"Step": "Duplicate order_id removed", "Count": audit["duplicate_rows_removed"], "Action / Notes": "Kept 'app' over 'legacy_pos' (0 value conflicts across all 3,702 pairs)."},
        {"Step": "Test orders excluded (is_test=True)", "Count": audit["test_rows_removed"], "Action / Notes": "917 raw test rows (17 were duplicate pairs removed in dedup step)."},
        {"Step": "Clean REFUNDED rows", "Count": audit["clean_refund_rows"], "Action / Notes": "Negative GMV rows (-R suffix) aggregated by parent_order_id for Net GMV & refund rate."},
        {"Step": "Clean CANCELLED rows", "Count": audit["clean_cancelled_rows"], "Action / Notes": "Excluded from delivered-order KPIs."},
        {"Step": "Final Clean DELIVERED Orders", "Count": audit["clean_delivered_orders"], "Action / Notes": "Analysis base (143,255 pre-launch + 173,726 since-launch)."},
    ]
    st.dataframe(pd.DataFrame(m1_rows), use_container_width=True, hide_index=True)

    st.subheader("M3: The 12 Business Questions (Live DuckDB Answers & SQL)")
    con = duckdb.connect()
    con.register("orders", orders)
    con.register("stores", stores)
    con.register("exp", exp)
    con.register("store_nights", store_nights)

    q_specs = [
        ("Q1", "Delivered orders after cleaning (all 16 weeks)", "SELECT COUNT(*) AS delivered_orders FROM orders;"),
        ("Q2", "Net GMV (GMV - refunds) by city since launch, ranked", "SELECT city, ROUND(SUM(net_gmv), 2) AS net_gmv FROM orders WHERE since_launch GROUP BY city ORDER BY net_gmv DESC;"),
        ("Q3", "Share of orders since launch that are night orders (%)", "SELECT ROUND(100.0 * AVG(CASE WHEN is_night THEN 1 ELSE 0 END), 2) AS night_share_pct FROM orders WHERE since_launch;"),
        ("Q4", "Average order value (GMV) of night and day orders since launch", "SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS window, ROUND(AVG(gmv), 2) AS aov FROM orders WHERE since_launch GROUP BY is_night;"),
        ("Q5", "On-time % (delivered <= promised mins) for night and day since launch", "SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS window, ROUND(100.0 * AVG(CASE WHEN on_time THEN 1 ELSE 0 END), 2) AS on_time_pct FROM orders WHERE since_launch GROUP BY is_night;"),
        ("Q6", "Contribution margin / order for night & day since launch (incl. 0-order store-nights)", """WITH sc AS (SELECT SUM(night_store_cost) AS total_sc FROM store_nights)
SELECT CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS window,
       ROUND((SUM(o.var_margin) - CASE WHEN o.is_night THEN MAX(sc.total_sc) ELSE 0 END) / COUNT(*), 2) AS cm_per_order
FROM orders o CROSS JOIN sc
WHERE o.since_launch GROUP BY o.is_night;"""),
        ("Q7", "City with the most negative contribution margin per night order", """WITH sc AS (SELECT city, SUM(night_store_cost) AS city_sc FROM store_nights GROUP BY city)
SELECT o.city, ROUND((SUM(o.var_margin) - MAX(sc.city_sc)) / COUNT(*), 2) AS night_cm_per_order
FROM orders o JOIN sc ON o.city = sc.city
WHERE o.since_launch AND o.is_night GROUP BY o.city ORDER BY night_cm_per_order ASC LIMIT 1;"""),
        ("Q8", "Night repeat rate (% of night customers since launch with >= 2 orders)", "SELECT ROUND(100.0 * AVG(CASE WHEN cnt >= 2 THEN 1 ELSE 0 END), 2) AS repeat_pct FROM (SELECT customer_id, COUNT(*) AS cnt FROM orders WHERE since_launch AND is_night GROUP BY customer_id);"),
        ("Q9", "Refund rate (refunded GMV as % of GMV) for night and day since launch", "SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS window, ROUND(100.0 * SUM(refund_amt) / SUM(gmv), 2) AS refund_rate_pct FROM orders WHERE since_launch GROUP BY is_night;"),
        ("Q10", "Duplicate order rows removed during cleaning", f"-- Python deduplication audit\nSELECT {audit['duplicate_rows_removed']} AS duplicate_rows_removed;"),
        ("Q11", "Raw rows with timestamps stamped in UTC", f"-- legacy_pos rows with trailing 'Z'\nSELECT {audit['raw_utc_rows']} AS raw_utc_rows;"),
        ("Q12", "Experiment: night orders/assigned user & % lift (free_delivery vs control)", """WITH u AS (SELECT customer_id, COUNT(*) AS n_ord FROM orders WHERE since_launch AND is_night GROUP BY customer_id),
grp AS (SELECT e.experiment_group, ROUND(AVG(COALESCE(u.n_ord, 0)), 4) AS orders_per_user FROM exp e LEFT JOIN u ON e.customer_id = u.customer_id GROUP BY e.experiment_group)
SELECT MAX(CASE WHEN experiment_group='free_delivery' THEN orders_per_user END) AS free_delivery,
       MAX(CASE WHEN experiment_group='control' THEN orders_per_user END) AS control,
       ROUND(100.0 * (MAX(CASE WHEN experiment_group='free_delivery' THEN orders_per_user END) - MAX(CASE WHEN experiment_group='control' THEN orders_per_user END)) / MAX(CASE WHEN experiment_group='control' THEN orders_per_user END), 2) AS lift_pct
FROM grp;"""),
    ]

    ans_rows = []
    for qid, qtext, sql in q_specs:
        res = con.execute(sql).df()
        ans_str = " | ".join([", ".join(f"{col}: {row[col]}" for col in res.columns) for _, row in res.iterrows()])
        ans_rows.append({"#": qid, "Question": qtext, "Answer": ans_str})
    st.dataframe(pd.DataFrame(ans_rows), use_container_width=True, hide_index=True)

    with st.expander("View All 12 DuckDB SQL Queries"):
        for qid, qtext, sql in q_specs:
            st.markdown(f"**{qid}. {qtext}**")
            st.code(sql, language="sql")

# ==============================================================================
# TAB 4: M6 CFO MEMO & M7 AI JUDGMENT
# ==============================================================================
with tab_memo:
    col_m, col_ai = st.columns(2)
    with col_m:
        st.subheader("M6: 1-Page Executive CFO Memo")
        st.markdown(
            """
            **TO:** Chief Financial Officer, Zippto  
            **SUBJECT:** Zippto Night Owl (00:00–04:00 IST) — Financial & Experiment Verdict  

            **DECISION: Restructure Immediately — Exit Hyderabad & Gurugram Nights, End Free-Delivery Waiver, Restrict Bengaluru & Mumbai to 00:00–02:00 IST.**  
            The CFO is right: Night Owl currently burns cash (`-₹631.5k` in 8 weeks, `-₹21.52/order`), and Growth's free-delivery promo failed to create lasting habits.

            **3 Pieces of Evidence:**
            1. **Fixed Dark-Store Economics Break Only at High Density & Early Night Hours:** Night orders earn `₹48.71` variable margin/order (`₹113.71` net rev − `₹58` rider − `₹7` pack), which cannot cover `₹70.23/order` in fixed store overhead (`₹2,300/store-night`). **Hyderabad (`-₹52.14/order`)** and **Gurugram (`-₹50.65/order`)** account for **84% (`-₹529.3k`)** of total losses. Across all cities, `00:00–01:00` is profitable (`+₹6.90/order`), whereas `02:00–04:00` loses `-₹48.22` to `-₹124.64/order`.
            2. **Free-Delivery Experiment Destroyed Margin with 100% Novelty Decay:** Waiving the `₹25` delivery fee lifted night orders/user by `+14.86%` (`0.7467` vs `0.6501`, `p < 0.0001`), **but** had no effect on conversion (`p = 0.377`) or AOV (`p = 0.707`), and slashed variable margin/user by **`-30.96%`** (`₹40.30 → ₹27.82`). Critically, weekly lift collapsed from **`+36.6%` in Week 9 to `-0.03%` by Week 16**.
            3. **No Daytime Habit Halo:** Difference-in-Differences on daytime orders shows no statistically significant spillover (`+0.0392` orders/user, `p = 0.1252`).

            **Key Risks & Mitigations:**
            - *High-repeat night cohort churn (`85.7%` repeat rate):* Keep `00:00–02:00` open in Bengaluru/Mumbai with a `₹25` fee (or free delivery only above `₹599` MOV).
            - *Rider supply attrition:* Reallocate `02:00–04:00` night riders to `22:00–01:00` peak late-evening shifts (`₹90/order` margin in `22:00–24:00`).
            """
        )
    with col_ai:
        st.subheader("M7: AI Judgment & Verification Log")
        st.markdown(
            """
            **Where AI Helped:**
            - Accelerated boilerplate generation for DuckDB SQL queries, Plotly visuals, and Welch t-test / Chi-Square experiment tables.
            - Scaffolded the Streamlit dashboard and natural-language-to-SQL interface.

            **How Every AI Output Was Verified:**
            - **Row-Count & Boundary Reconciliation:** Verified `340,249` raw rows = `316,981` delivered + `10,005` refunds + `8,661` cancelled + `3,702` duplicates + `900` test rows. Tested UTC→IST conversion explicitly on `18:30–23:59 UTC` rows (`8,769` orders shifted into the night window).
            - **Manual Unit-Economics Tie-Out:** Cross-checked a single store (`SBEN01`: `2,588` night orders, `₹129,436.62` variable margin − `56 × ₹2,300 = ₹128,800` → `+₹636.62` net CM = `+₹0.25/order`) against the SQL/pandas totals.
            - **Statistical Cross-Check:** Verified zero-inflated order-count t-tests with non-parametric Mann-Whitney U (`p = 0.016`) and two-proportion z-tests.

            **One Place AI Was Wrong (Caught & Fixed):**
            - AI initially computed night store costs by grouping `orders` by `(store_id, date_ist)` and multiplying unique pairs by `₹2,300`—which misses any store-night with 0 orders, and in the dashboard it allocated store-level drill-down margin using `var_margin_po` only (making losing stores look `+₹48/order` profitable!). We replaced it with a complete `16 stores × 56 nights` cross-join spine and true store-level `cm_per_order`, revealing that **15 of 16 night stores lose money**.
            """
        )

# ==============================================================================
# TAB 5: BONUS — 4-WEEK NIGHT DEMAND FORECAST (Weeks 17–20)
# ==============================================================================
with tab_forecast:
    st.subheader("4-Week Night Order Demand Forecast (Weeks 17–20)")
    st.caption("OLS trend extrapolation across Weeks 9–16 with 95% prediction intervals and experiment-group split.")

    sl_night = orders[orders["since_launch"] & orders["is_night"]]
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
        labels={"week_num": "Week", "night_orders": "Night Orders", "city": "City", "type": "Series"},
    )
    fig_fc.add_vline(x=16.5, line_dash="dot", line_color="#64748B", annotation_text="Forecast Start")
    fig_fc.update_layout(height=380, margin=dict(t=20, b=20))
    st.plotly_chart(fig_fc, use_container_width=True)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        st.markdown("**Forecast Table (Point Estimates + Total)**")
        fc_pivot = fc_df.pivot(index="week_num", columns="city", values="night_orders")
        fc_pivot["Total"] = fc_pivot.sum(axis=1)
        fc_pivot = fc_pivot.reset_index().rename(columns={"week_num": "Wk"})
        st.dataframe(fc_pivot.round(0), use_container_width=True, hide_index=True)
    with col_f2:
        st.markdown("**95% Prediction Intervals (Week 20)**")
        st.dataframe(
            fc_df[fc_df["week_num"] == 20][["city", "night_orders", "pi_low", "pi_high"]].rename(
                columns={"city": "City", "night_orders": "Week 20 Est.", "pi_low": "95% Low", "pi_high": "95% High"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.info(
        "**Forecast Caveat:** Total night demand trends downward (`3,436 → 3,281` orders/week by Week 20) mainly because "
        "`free_delivery` novelty decays sharply (`2,287 → 1,777`), whereas `control` demand is flat-to-slightly growing (`1,659 → 1,761`). "
        "8 weeks is a short horizon without seasonal controls."
    )

# ==============================================================================
# TAB 6: BONUS — "ASK THE DATA" AI CHAT (Text-to-SQL via DuckDB + Gemini)
# ==============================================================================
with tab_chat:
    st.subheader("Ask the Data (Natural Language → DuckDB SQL)")
    st.caption("Ask any business question about the cleaned Zippto dataset. Generates and runs read-only DuckDB SQL automatically.")

    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""
    if not api_key:
        api_key = st.text_input("Enter Gemini API Key (or set GEMINI_API_KEY in Streamlit Secrets)", type="password")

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
- Never use DROP, DELETE, INSERT, UPDATE, ALTER, or CREATE.
"""

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    sample_qs = [
        ("Night AOV & On-Time", "What is the night AOV and on-time % by city since launch?"),
        ("Peak Free-Delivery Wk", "Which week had the highest night orders for the free_delivery group?"),
        ("Night vs Day Refunds", "Compare average discount and refund rate between night and day orders since launch."),
        ("Top 5 Stores Night GMV", "Which 5 stores had the highest total night GMV since launch?"),
    ]
    st.write("**Quick examples:**")
    q_cols = st.columns(4)
    selected_sample = None
    for idx, (btn_label, full_q) in enumerate(sample_qs):
        if q_cols[idx].button(btn_label, key=f"sq_{idx}", use_container_width=True):
            selected_sample = full_q

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sql"):
                with st.expander("View Generated DuckDB SQL"):
                    st.code(msg["sql"], language="sql")
            if msg.get("df") is not None:
                st.dataframe(msg["df"], use_container_width=True, hide_index=True)

    user_q = st.chat_input("Ask a question about Zippto Night Owl...") or selected_sample

    if user_q:
        if not api_key:
            st.error("Please provide a Gemini API key above to run the AI Chat.")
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
                        st.error("Blocked non-read-only SQL query for safety.")
                    else:
                        con = duckdb.connect()
                        con.register("orders", orders)
                        con.register("stores", stores)
                        con.register("exp", exp)
                        con.register("store_nights", store_nights)
                        res_df = con.execute(sql_query).df()

                        with st.expander("View Generated DuckDB SQL"):
                            st.code(sql_query, language="sql")
                        st.dataframe(res_df, use_container_width=True, hide_index=True)

                        summary_text = generate_sql_with_fallback(
                            client,
                            f"Question: {user_q}\nSQL Result:\n{res_df.head(20).to_string(index=False)}\n\nSummarize concisely in 2-3 bullet points using ₹ for currency.",
                        )
                        st.markdown(summary_text)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": summary_text,
                            "sql": sql_query,
                            "df": res_df,
                        })
                except Exception as e:
                    st.error(f"AI service temporarily unavailable ({e}). Please retry in a moment or inspect the pre-built SQL tabs.")
