import os
import re
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st
from google import genai

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Zippto Night Owl — Analytics & AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean light-theme polish
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="metric-container"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- LOAD DATA ---
@st.cache_data
def load_data():
    orders = pd.read_parquet("cleaned_data/orders_delivered.parquet")
    stores = pd.read_csv("1797833337810-zippto_night_owl_v1.1/stores.csv")
    return orders, stores

orders, stores = load_data()

ALL_CITIES = sorted(orders["city"].unique())
ALL_BANDS = ["00:00-01:00", "01:00-02:00", "02:00-03:00", "03:00-04:00", "06:00-22:00", "22:00-24:00"]
NIGHT_BANDS = {"00:00-01:00", "01:00-02:00", "02:00-03:00", "03:00-04:00"}

# --- SIDEBAR FILTERS (M5) ---
st.sidebar.title("Filters")
period = st.sidebar.radio(
    "Period",
    ["Since Launch (Weeks 9–16)", "All 16 Weeks", "Pre-Launch (Weeks 1–8)"],
    index=0,
)
cities = st.sidebar.multiselect("City", ALL_CITIES, default=ALL_CITIES)
hour_bands = st.sidebar.multiselect("Hour Band (IST)", ALL_BANDS, default=ALL_BANDS)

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

# Dynamic fixed night store cost (₹2,300/store/night = ₹575/store/night-hour)
selected_night_bands = [b for b in hour_bands if b in NIGHT_BANDS]
post_weeks = [w for w in weeks if w >= 9] if period != "Pre-Launch (Weeks 1–8)" else []
n_night_stores = int(stores[stores["city"].isin(cities)]["night_enabled"].sum())
exp_share = len(exp_groups) / 2.0
fixed_store_cost = n_night_stores * (len(post_weeks) * 7) * (2300.0 / 4.0) * len(selected_night_bands) * exp_share

# --- HEADER & TABS ---
st.title("Zippto Night Owl — Executive Analytics")
st.caption("Cleaned delivered orders (IST) · Fixed night dark-store costs dynamically allocated across active store-nights")

tab_overview, tab_chat, tab_forecast = st.tabs([
    "Overview & Unit Economics",
    "Ask the Data (AI Chat)",
    "4-Week Demand Forecast",
])

# ==============================================================================
# TAB 1: M5 DASHBOARD & DRILL-DOWN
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
    c2.metric("GMV", f"₹{total_gmv/1e6:.2f}M")
    c3.metric("AOV", f"₹{aov:.2f}")
    c4.metric("Margin / Order", f"₹{cm_per_order:.2f}")
    c5.metric("Repeat Rate", f"{repeat_rate:.1f}%")
    c6.metric("On-Time %", f"{on_time_pct:.1f}%")

    st.divider()

    if total_orders == 0:
        st.warning("No orders match the current filter selection.")
    else:
        col_l, col_r = st.columns(2)

        with col_l:
            st.subheader("Orders & Margin by Hour Band")
            hb = df.groupby("hour_band", as_index=False).agg(
                orders=("order_id", "count"),
                var_margin_tot=("var_margin", "sum"),
            )
            store_cost_per_band = n_night_stores * (len(post_weeks) * 7) * (2300.0 / 4.0) * exp_share
            hb["store_cost"] = np.where(hb["hour_band"].isin(NIGHT_BANDS), store_cost_per_band, 0.0)
            hb["cm_per_order"] = (hb["var_margin_tot"] - hb["store_cost"]) / hb["orders"]
            hb["hour_band"] = pd.Categorical(hb["hour_band"], categories=ALL_BANDS, ordered=True)
            hb = hb.sort_values("hour_band")

            fig_hb = px.bar(
                hb, x="hour_band", y="orders", color="cm_per_order",
                color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                text=hb["cm_per_order"].map(lambda x: f"₹{x:.1f}"),
                labels={"hour_band": "Hour Band (IST)", "orders": "Orders", "cm_per_order": "CM / Order (₹)"},
            )
            fig_hb.update_traces(textposition="outside")
            fig_hb.update_layout(height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_hb, use_container_width=True)

        with col_r:
            st.subheader("Weekly Order Trend by Experiment Group")
            wk = df.groupby(["week_num", "experiment_group"], as_index=False)["order_id"].count().rename(
                columns={"order_id": "orders"}
            )
            fig_wk = px.line(
                wk, x="week_num", y="orders", color="experiment_group", markers=True,
                color_discrete_map={"free_delivery": "#2563EB", "control": "#94A3B8"},
                labels={"week_num": "Week", "orders": "Delivered Orders", "experiment_group": "Group"},
            )
            fig_wk.update_layout(height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_wk, use_container_width=True)

        # City Margin Breakdown
        st.subheader("Contribution Margin per Order by City")
        city_stores = stores.groupby("city")["night_enabled"].sum()
        by_city = df.groupby("city", as_index=False).agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            var_margin_tot=("var_margin", "sum"),
        )
        by_city["store_cost"] = by_city["city"].map(city_stores) * (len(post_weeks) * 7) * (2300.0 / 4.0) * len(selected_night_bands) * exp_share
        by_city["cm_per_order"] = (by_city["var_margin_tot"] - by_city["store_cost"]) / by_city["orders"]
        by_city = by_city.sort_values("cm_per_order")

        fig_city = px.bar(
            by_city, x="cm_per_order", y="city", orientation="h",
            color="cm_per_order", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
            text=by_city["cm_per_order"].map(lambda x: f"₹{x:.2f}"),
            labels={"cm_per_order": "Contribution Margin / Order (₹)", "city": ""},
        )
        fig_city.update_traces(textposition="outside")
        fig_city.update_layout(height=280, margin=dict(t=10, b=20), showlegend=False)
        st.plotly_chart(fig_city, use_container_width=True)

        # Drill-Down: City -> Store Level
        st.subheader("Drill-Down: City → Store Performance")
        drill_city = st.selectbox("Select City to inspect Store-Level Metrics", sorted(df["city"].unique()))
        store_df = df[df["city"] == drill_city].groupby("store_id", as_index=False).agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            aov=("gmv", "mean"),
            on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
            var_margin_po=("var_margin", "mean"),
        ).merge(stores[["store_id", "night_enabled"]], on="store_id", how="left").sort_values("orders", ascending=False)
        st.dataframe(store_df.round(2), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: BONUS — "ASK THE DATA" AI CHAT (Text-to-SQL via DuckDB + Gemini)
# ==============================================================================
with tab_chat:
    st.subheader("Ask the Data (Natural Language → DuckDB SQL)")
    st.caption("Ask any business question about the cleaned Zippto dataset. Generates and runs read-only SQL automatically.")

    api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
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
   Fixed night store cost = ₹2,300 per night_enabled store per night since launch (56 nights = ₹2,060,800 total).

Rules:
- Return ONLY a single valid DuckDB SELECT query wrapped in ```sql ... ```.
- Never use DROP, DELETE, INSERT, UPDATE, or ALTER.
"""

    sample_qs = [
        "What is the night AOV and on-time % by city since launch?",
        "Which week had the highest night orders for the free_delivery group?",
        "Compare average discount and refund rate between night and day orders since launch.",
        "Which 5 stores had the highest total night GMV since launch?",
    ]
    st.write("**Quick examples:**")
    q_cols = st.columns(2)
    selected_sample = None
    for idx, sq in enumerate(sample_qs):
        if q_cols[idx % 2].button(sq, key=f"sq_{idx}", use_container_width=True):
            selected_sample = sq

    user_q = st.chat_input("Ask a question about Zippto Night Owl...") or selected_sample

    if user_q:
        if not api_key:
            st.error("Please provide a Gemini API key above to run the AI Chat.")
        else:
            with st.chat_message("user"):
                st.write(user_q)

            with st.chat_message("assistant"):
                try:
                    client = genai.Client(api_key=api_key)
                    resp = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=f"{SCHEMA_PROMPT}\n\nUser Question: {user_q}",
                    )
                    sql_match = re.search(r"```sql\s*(.*?)\s*```", resp.text, re.DOTALL | re.IGNORECASE)
                    sql_query = sql_match.group(1).strip() if sql_match else resp.text.strip()

                    # Read-only safety check
                    if not sql_query.upper().lstrip().startswith(("SELECT", "WITH")):
                        st.error("Blocked non-SELECT query for safety.")
                    else:
                        con = duckdb.connect()
                        con.register("orders", orders)
                        con.register("stores", stores)
                        res_df = con.execute(sql_query).df()

                        with st.expander("View Generated DuckDB SQL"):
                            st.code(sql_query, language="sql")

                        st.dataframe(res_df, use_container_width=True, hide_index=True)

                        summary_resp = client.models.generate_content(
                            model="gemini-3.8-flash",
                            contents=f"Question: {user_q}\nSQL Result:\n{res_df.head(20).to_string(index=False)}\n\nSummarize the answer concisely in 2-3 bullet points using ₹ for currency.",
                        )
                        st.markdown(summary_resp.text)
                except Exception as e:
                    st.error(f"Query failed: {e}")

# ==============================================================================
# TAB 3: BONUS — 4-WEEK NIGHT DEMAND FORECAST (Weeks 17–20)
# ==============================================================================
with tab_forecast:
    st.subheader("4-Week Night Order Demand Forecast (Weeks 17–20)")
    st.caption("Linear trend extrapolation by city based on post-launch Weeks 9–16 night orders.")

    sl_night = orders[orders["since_launch"] & orders["is_night"]]
    wk_city = sl_night.groupby(["city", "week_num"], as_index=False)["order_id"].count().rename(
        columns={"order_id": "night_orders"}
    )

    f_rows = []
    for city, grp in wk_city.groupby("city"):
        slope, intercept, _, _, _ = stats.linregress(grp["week_num"], grp["night_orders"])
        for w in [17, 18, 19, 20]:
            f_rows.append({"city": city, "week_num": w, "night_orders": max(0, round(intercept + slope * w, 1)), "type": "Forecast"})

    wk_city["type"] = "Actual"
    combined = pd.concat([wk_city, pd.DataFrame(f_rows)], ignore_index=True)

    fig_fc = px.line(
        combined, x="week_num", y="night_orders", color="city", line_dash="type", markers=True,
        labels={"week_num": "Week", "night_orders": "Night Orders", "city": "City", "type": "Series"},
    )
    fig_fc.add_vline(x=16.5, line_dash="dot", line_color="#64748B", annotation_text="Forecast Start")
    fig_fc.update_layout(height=400, margin=dict(t=20, b=20))
    st.plotly_chart(fig_fc, use_container_width=True)

    fc_pivot = pd.DataFrame(f_rows).pivot(index="week_num", columns="city", values="night_orders")
    fc_pivot["Total"] = fc_pivot.sum(axis=1)
    st.dataframe(fc_pivot.round(0), use_container_width=True)
