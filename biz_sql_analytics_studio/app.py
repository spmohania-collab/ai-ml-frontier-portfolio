from __future__ import annotations

import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "business_data.db"

PRESET_QUERIES: dict[str, dict[str, str]] = {
    "1. Channel Performance (INNER JOIN)": {
        "description": "Joins orders and customers to compare revenue, profit, and net margin % across acquisition channels.",
        "sql": """SELECT
    c.channel,
    c.segment,
    COUNT(o.order_id) AS completed_orders,
    ROUND(SUM(o.revenue), 2) AS total_revenue,
    ROUND(SUM(o.profit), 2) AS total_profit,
    ROUND(SUM(o.profit) * 100.0 / NULLIF(SUM(o.revenue), 0), 2) AS net_margin_pct
FROM orders o
INNER JOIN customers c ON o.customer_id = c.customer_id
WHERE o.status = 'Completed'
GROUP BY c.channel, c.segment
ORDER BY total_profit DESC;""",
    },
    "2. Customer Spend vs. Support CSAT (LEFT JOIN)": {
        "description": "Left-joins customers with aggregated orders and support tickets to measure how support volume relates to CSAT and spend.",
        "sql": """WITH order_stats AS (
    SELECT
        customer_id,
        COUNT(order_id) AS order_count,
        ROUND(SUM(revenue), 2) AS lifetime_revenue
    FROM orders
    WHERE status = 'Completed'
    GROUP BY customer_id
),
ticket_stats AS (
    SELECT
        customer_id,
        COUNT(ticket_id) AS ticket_count,
        ROUND(AVG(resolution_hours), 1) AS avg_resolution_hrs,
        ROUND(AVG(csat_score), 2) AS avg_csat
    FROM support_tickets
    GROUP BY customer_id
)
SELECT
    c.segment,
    COUNT(c.customer_id) AS total_customers,
    SUM(CASE WHEN COALESCE(t.ticket_count, 0) > 0 THEN 1 ELSE 0 END) AS customers_with_tickets,
    ROUND(AVG(COALESCE(o.lifetime_revenue, 0)), 2) AS avg_ltv,
    ROUND(AVG(t.avg_csat), 2) AS avg_csat_score,
    ROUND(AVG(t.avg_resolution_hrs), 1) AS avg_resolution_hours
FROM customers c
LEFT JOIN order_stats o ON c.customer_id = o.customer_id
LEFT JOIN ticket_stats t ON c.customer_id = t.customer_id
GROUP BY c.segment
ORDER BY avg_ltv DESC;""",
    },
    "3. High-Performing Cities (GROUP BY + HAVING)": {
        "description": "Aggregates city-level metrics and filters high-volume, high-revenue markets using HAVING.",
        "sql": """SELECT
    c.city,
    COUNT(DISTINCT o.customer_id) AS active_buyers,
    COUNT(o.order_id) AS total_orders,
    ROUND(SUM(o.revenue), 2) AS total_revenue,
    ROUND(AVG(o.discount) * 100.0, 2) AS avg_discount_pct,
    ROUND(SUM(o.profit), 2) AS total_profit
FROM orders o
INNER JOIN customers c ON o.customer_id = c.customer_id
WHERE o.status = 'Completed'
GROUP BY c.city
HAVING SUM(o.revenue) > 150000 AND COUNT(o.order_id) >= 500
ORDER BY total_revenue DESC;""",
    },
    "4. Customer Value Tiers (CASE WHEN)": {
        "description": "Classifies customers into Platinum, Gold, Silver, and Bronze/Inactive tiers using CASE WHEN.",
        "sql": """WITH customer_ltv AS (
    SELECT
        c.customer_id,
        c.segment,
        COUNT(o.order_id) AS completed_orders,
        COALESCE(SUM(o.revenue), 0) AS total_spend,
        COALESCE(SUM(o.profit), 0) AS total_profit
    FROM customers c
    LEFT JOIN orders o
        ON c.customer_id = o.customer_id AND o.status = 'Completed'
    GROUP BY c.customer_id, c.segment
)
SELECT
    CASE
        WHEN total_spend >= 3000 AND completed_orders >= 8 THEN 'Platinum'
        WHEN total_spend >= 1500 AND completed_orders >= 4 THEN 'Gold'
        WHEN completed_orders >= 1 THEN 'Silver'
        ELSE 'Inactive'
    END AS customer_tier,
    COUNT(*) AS customer_count,
    ROUND(AVG(completed_orders), 2) AS avg_orders,
    ROUND(AVG(total_spend), 2) AS avg_spend,
    ROUND(SUM(total_profit), 2) AS tier_profit
FROM customer_ltv
GROUP BY customer_tier
ORDER BY tier_profit DESC;""",
    },
    "5. Monthly Cohort Retention (CTE)": {
        "description": "Uses multi-step CTEs to track signup cohorts and their repeat purchase activity over subsequent months.",
        "sql": """WITH first_purchase AS (
    SELECT
        customer_id,
        STRFTIME('%Y-%m', MIN(order_date)) AS cohort_month
    FROM orders
    WHERE status = 'Completed'
    GROUP BY customer_id
),
monthly_orders AS (
    SELECT DISTINCT
        o.customer_id,
        fp.cohort_month,
        STRFTIME('%Y-%m', o.order_date) AS order_month,
        (
            (CAST(STRFTIME('%Y', o.order_date) AS INTEGER) - CAST(SUBSTR(fp.cohort_month, 1, 4) AS INTEGER)) * 12
            + (CAST(STRFTIME('%m', o.order_date) AS INTEGER) - CAST(SUBSTR(fp.cohort_month, 6, 2) AS INTEGER))
        ) AS months_since_first
    FROM orders o
    INNER JOIN first_purchase fp ON o.customer_id = fp.customer_id
    WHERE o.status = 'Completed'
),
cohort_sizes AS (
    SELECT cohort_month, COUNT(*) AS cohort_size
    FROM first_purchase
    GROUP BY cohort_month
)
SELECT
    mo.cohort_month,
    cs.cohort_size,
    mo.months_since_first,
    COUNT(DISTINCT mo.customer_id) AS active_customers,
    ROUND(COUNT(DISTINCT mo.customer_id) * 100.0 / cs.cohort_size, 1) AS retention_pct
FROM monthly_orders mo
INNER JOIN cohort_sizes cs ON mo.cohort_month = cs.cohort_month
WHERE mo.months_since_first BETWEEN 0 AND 6
GROUP BY mo.cohort_month, cs.cohort_size, mo.months_since_first
ORDER BY mo.cohort_month DESC, mo.months_since_first ASC
LIMIT 60;""",
    },
    "6. MoM Revenue Growth & Category Rank (RANK() / LAG())": {
        "description": "Combines LAG() for month-over-month revenue growth % with RANK() across product categories.",
        "sql": """WITH monthly_revenue AS (
    SELECT
        STRFTIME('%Y-%m', order_date) AS month,
        ROUND(SUM(revenue), 2) AS revenue,
        ROUND(SUM(profit), 2) AS profit
    FROM orders
    WHERE status = 'Completed'
    GROUP BY month
),
mom_growth AS (
    SELECT
        month,
        revenue,
        profit,
        LAG(revenue) OVER (ORDER BY month) AS prev_month_revenue,
        ROUND(
            (revenue - LAG(revenue) OVER (ORDER BY month)) * 100.0
            / NULLIF(LAG(revenue) OVER (ORDER BY month), 0),
            2
        ) AS mom_growth_pct,
        RANK() OVER (ORDER BY revenue DESC) AS revenue_rank
    FROM monthly_revenue
)
SELECT *
FROM mom_growth
ORDER BY month DESC;""",
    },
}


# ---------------------------------------------------------------------------
# Database Generation & Connection
# ---------------------------------------------------------------------------
def generate_database(db_path: Path = DB_PATH, seed: int = 42) -> None:
    """Create and populate business_data.db with customers, orders, and support_tickets."""
    rng = np.random.default_rng(seed)

    # 1. Customers (2,000 rows)
    n_customers = 2000
    customer_ids = np.arange(1, n_customers + 1)
    signup_start = np.datetime64("2025-01-01")
    signup_span_days = 540
    signup_offsets = rng.integers(0, signup_span_days, size=n_customers)
    signup_dates = (signup_start + signup_offsets.astype("timedelta64[D]")).astype(str)

    cities = ["Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Chennai", "Kolkata", "Ahmedabad"]
    city_probs = [0.20, 0.19, 0.17, 0.12, 0.10, 0.09, 0.07, 0.06]
    channels = ["Organic Search", "Paid Ads", "Social Media", "Referral", "Email", "Direct"]
    channel_probs = [0.26, 0.24, 0.18, 0.13, 0.11, 0.08]
    segments = ["Consumer", "SMB", "Enterprise"]
    segment_probs = [0.68, 0.24, 0.08]

    cust_cities = rng.choice(cities, size=n_customers, p=city_probs)
    cust_channels = rng.choice(channels, size=n_customers, p=channel_probs)
    cust_segments = rng.choice(segments, size=n_customers, p=segment_probs)

    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "signup_date": signup_dates,
            "city": cust_cities,
            "channel": cust_channels,
            "segment": cust_segments,
        }
    )

    # 2. Orders (12,000 rows)
    n_orders = 12000
    order_ids = np.arange(1, n_orders + 1)
    # Skew customer selection slightly so we get realistic repeat buyers
    weights = rng.pareto(1.8, size=n_customers) + 0.35
    weights /= weights.sum()
    order_cust_ids = rng.choice(customer_ids, size=n_orders, p=weights)

    cust_signup_map = signup_offsets[order_cust_ids - 1]
    max_date_offset = int((np.datetime64("2026-11-28") - signup_start).astype(int))
    order_offsets = np.array(
        [rng.integers(int(s), max_date_offset + 1) for s in cust_signup_map],
        dtype=np.int64,
    )
    order_dates = (signup_start + order_offsets.astype("timedelta64[D]")).astype(str)

    categories = ["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports", "Books"]
    cat_probs = [0.25, 0.22, 0.18, 0.14, 0.12, 0.09]
    cat_base_price = {
        "Electronics": 340.0,
        "Apparel": 115.0,
        "Home & Kitchen": 165.0,
        "Beauty": 85.0,
        "Sports": 145.0,
        "Books": 48.0,
    }
    cat_base_margin = {
        "Electronics": 0.22,
        "Apparel": 0.38,
        "Home & Kitchen": 0.31,
        "Beauty": 0.44,
        "Sports": 0.33,
        "Books": 0.35,
    }

    order_cats = rng.choice(categories, size=n_orders, p=cat_probs)
    seg_mult = np.where(
        cust_segments[order_cust_ids - 1] == "Enterprise",
        2.1,
        np.where(cust_segments[order_cust_ids - 1] == "SMB", 1.4, 1.0),
    )
    base_prices = np.array([cat_base_price[c] for c in order_cats])
    gross_rev = base_prices * seg_mult * rng.lognormal(mean=0.0, sigma=0.45, size=n_orders)
    discounts = np.round(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=n_orders, p=[0.45, 0.20, 0.18, 0.11, 0.06]), 2)
    net_revenue = np.round(gross_rev * (1.0 - discounts), 2)

    margins = np.array([cat_base_margin[c] for c in order_cats]) + rng.normal(0.0, 0.04, size=n_orders)
    profit = np.round(net_revenue * np.clip(margins - discounts * 0.35, 0.04, 0.60), 2)
    statuses = rng.choice(["Completed", "Returned", "Cancelled"], size=n_orders, p=[0.86, 0.08, 0.06])

    orders_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": order_cust_ids,
            "order_date": order_dates,
            "category": order_cats,
            "revenue": net_revenue,
            "discount": discounts,
            "profit": profit,
            "status": statuses,
        }
    )

    # 3. Support Tickets (1,500 rows)
    n_tickets = 1500
    ticket_ids = np.arange(1, n_tickets + 1)
    ticket_cust_ids = rng.choice(customer_ids, size=n_tickets)
    issue_types = ["Delivery Delay", "Refund Request", "Product Defect", "Billing Issue", "Account Access"]
    issue_probs = [0.32, 0.24, 0.19, 0.15, 0.10]
    ticket_issues = rng.choice(issue_types, size=n_tickets, p=issue_probs)
    resolution_hours = np.round(np.clip(rng.gamma(shape=2.2, scale=8.5, size=n_tickets), 0.5, 96.0), 1)
    csat_scores = np.where(
        resolution_hours < 12,
        rng.choice([4, 5, 3], size=n_tickets, p=[0.42, 0.48, 0.10]),
        np.where(
            resolution_hours < 30,
            rng.choice([3, 4, 5, 2], size=n_tickets, p=[0.35, 0.35, 0.15, 0.15]),
            rng.choice([1, 2, 3, 4], size=n_tickets, p=[0.30, 0.35, 0.25, 0.10]),
        ),
    )

    tickets_df = pd.DataFrame(
        {
            "ticket_id": ticket_ids,
            "customer_id": ticket_cust_ids,
            "issue_type": ticket_issues,
            "resolution_hours": resolution_hours,
            "csat_score": csat_scores,
        }
    )

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("PRAGMA foreign_keys = OFF;")
            conn.executescript(
                """
                DROP TABLE IF EXISTS support_tickets;
                DROP TABLE IF EXISTS orders;
                DROP TABLE IF EXISTS customers;
                """
            )
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.executescript(
                """
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    signup_date TEXT NOT NULL,
                    city TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    segment TEXT NOT NULL
                );

                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    order_date TEXT NOT NULL,
                    category TEXT NOT NULL,
                    revenue REAL NOT NULL,
                    discount REAL NOT NULL,
                    profit REAL NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
                );

                CREATE TABLE support_tickets (
                    ticket_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    issue_type TEXT NOT NULL,
                    resolution_hours REAL NOT NULL,
                    csat_score INTEGER NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
                );

                CREATE INDEX idx_orders_customer ON orders(customer_id);
                CREATE INDEX idx_orders_date ON orders(order_date);
                CREATE INDEX idx_tickets_customer ON support_tickets(customer_id);
                """
            )
            customers_df.to_sql("customers", conn, if_exists="append", index=False)
            orders_df.to_sql("orders", conn, if_exists="append", index=False)
            tickets_df.to_sql("support_tickets", conn, if_exists="append", index=False)


def ensure_database() -> None:
    if not DB_PATH.exists():
        generate_database(DB_PATH)


@st.cache_data(ttl=60)
def load_dashboard_data(_db_mtime: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        customers = pd.read_sql_query("SELECT * FROM customers", conn)
        orders = pd.read_sql_query("SELECT * FROM orders", conn)
        tickets = pd.read_sql_query("SELECT * FROM support_tickets", conn)
    return customers, orders, tickets


def run_sql_query(sql: str) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    with closing(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)) as conn:
        df = pd.read_sql_query(sql, conn)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return df, elapsed_ms


def generate_sql_with_gemini(api_key: str, question: str) -> str:
    client = genai.Client(api_key=api_key.strip())
    schema_prompt = """You are a senior SQL data analyst for SQLite.
Database schema:
1. customers(customer_id INTEGER PRIMARY KEY, signup_date TEXT, city TEXT, channel TEXT, segment TEXT)
2. orders(order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, category TEXT, revenue REAL, discount REAL, profit REAL, status TEXT) -- status in ('Completed', 'Returned', 'Cancelled')
3. support_tickets(ticket_id INTEGER PRIMARY KEY, customer_id INTEGER, issue_type TEXT, resolution_hours REAL, csat_score INTEGER)

Return ONLY a single valid SQLite SELECT (or WITH ... SELECT) query without markdown fences or explanation."""
    interaction = client.interactions.create(
        model="gemini-4-hydrogen",
        system_instruction=schema_prompt,
        input=question,
    )
    sql_text = (interaction.output_text or "").strip()
    if sql_text.startswith("```"):
        lines = [ln for ln in sql_text.splitlines() if not ln.strip().startswith("```")]
        sql_text = "\n".join(lines).strip()
    return sql_text


# ---------------------------------------------------------------------------
# Streamlit App Layout
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Business Data Analyst & SQL Studio",
    page_icon="📊",
    layout="wide",
)

ensure_database()
db_mtime = DB_PATH.stat().st_mtime
customers_df, orders_df, tickets_df = load_dashboard_data(db_mtime)

with st.sidebar:
    st.header("🗄️ Studio Controls")
    st.caption(f"Database: `{DB_PATH.name}`")
    st.markdown(
        f"- **customers:** `{len(customers_df):,}` rows\n"
        f"- **orders:** `{len(orders_df):,}` rows\n"
        f"- **support_tickets:** `{len(tickets_df):,}` rows"
    )
    if st.button("Regenerate Database", use_container_width=True):
        generate_database(DB_PATH)
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("🔍 Dashboard Filters")
    all_channels = sorted(customers_df["channel"].unique().tolist())
    selected_channels = st.multiselect(
        "Acquisition Channel",
        options=all_channels,
        default=all_channels,
    )
    all_segments = sorted(customers_df["segment"].unique().tolist())
    selected_segments = st.multiselect(
        "Customer Segment",
        options=all_segments,
        default=all_segments,
    )

    st.divider()
    st.subheader("✨ AI SQL Assistant (Optional)")
    gemini_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        placeholder="Optional for natural-language SQL",
    )

st.title("📊 Business Data Analyst & SQL Studio")
st.caption("Interactive E-Commerce Executive Analytics & SQLite Workbench (`business_data.db`)")

tab_kpi, tab_sql, tab_ml = st.tabs(["📈 Executive KPI Dashboard", "🧪 Market-Ready SQL Workbench", "🔬 A/B Test & Churn Lab"])

# ---------------------------------------------------------------------------
# Tab 1: Executive KPI Dashboard
# ---------------------------------------------------------------------------
with tab_kpi:
    filtered_customers = customers_df[
        customers_df["channel"].isin(selected_channels)
        & customers_df["segment"].isin(selected_segments)
    ]
    merged_orders = orders_df.merge(
        filtered_customers[["customer_id", "channel", "segment", "city"]],
        on="customer_id",
        how="inner",
    )
    completed_orders = merged_orders[merged_orders["status"] == "Completed"].copy()

    if completed_orders.empty:
        st.warning("No completed orders match the selected filters.")
    else:
        total_revenue = float(completed_orders["revenue"].sum())
        total_profit = float(completed_orders["profit"].sum())
        net_margin_pct = (total_profit / total_revenue * 100.0) if total_revenue > 0 else 0.0

        orders_per_customer = completed_orders.groupby("customer_id")["order_id"].count()
        repeat_buyers = int((orders_per_customer >= 2).sum())
        total_buyers = int(len(orders_per_customer))
        repeat_rate_pct = (repeat_buyers / total_buyers * 100.0) if total_buyers > 0 else 0.0

        aov = total_revenue / len(completed_orders)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Revenue", f"${total_revenue:,.2f}", help="Sum of Completed order revenue")
        k2.metric("Net Profit Margin %", f"{net_margin_pct:.2f}%", help="Total Profit / Total Revenue")
        k3.metric("Repeat Customer Rate %", f"{repeat_rate_pct:.2f}%", help="Active buyers with 2+ completed orders")
        k4.metric("Average Order Value (AOV)", f"${aov:,.2f}", help="Total Revenue / Completed Orders")

        st.divider()

        completed_orders["order_month"] = completed_orders["order_date"].str.slice(0, 7)
        monthly_trend = (
            completed_orders.groupby("order_month", as_index=False)
            .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "count"))
            .sort_values("order_month")
        )

        channel_profit = (
            completed_orders.groupby("channel", as_index=False)
            .agg(profit=("profit", "sum"), revenue=("revenue", "sum"), orders=("order_id", "count"))
            .sort_values("profit", ascending=False)
        )

        c1, c2 = st.columns(2)
        with c1:
            fig_trend = px.area(
                monthly_trend,
                x="order_month",
                y="revenue",
                title="Monthly Revenue Trend",
                labels={"order_month": "Month", "revenue": "Revenue ($)"},
                markers=True,
            )
            fig_trend.update_layout(hovermode="x unified", margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_trend, use_container_width=True)

        with c2:
            fig_channel = px.bar(
                channel_profit,
                x="channel",
                y="profit",
                color="channel",
                title="Profit by Acquisition Channel",
                labels={"channel": "Acquisition Channel", "profit": "Net Profit ($)"},
                text_auto=".2s",
            )
            fig_channel.update_layout(showlegend=False, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_channel, use_container_width=True)

        with st.expander("📋 Category & Support Health Snapshot"):
            cat_summary = (
                completed_orders.groupby("category", as_index=False)
                .agg(
                    orders=("order_id", "count"),
                    revenue=("revenue", "sum"),
                    profit=("profit", "sum"),
                )
                .sort_values("revenue", ascending=False)
            )
            cat_summary["margin_pct"] = (cat_summary["profit"] / cat_summary["revenue"] * 100.0).round(2)
            st.dataframe(cat_summary, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 2: Market-Ready SQL Workbench
# ---------------------------------------------------------------------------
with tab_sql:
    st.subheader("Pre-Loaded Business Queries")
    preset_names = list(PRESET_QUERIES.keys())

    if "sql_editor_text" not in st.session_state:
        st.session_state.sql_editor_text = PRESET_QUERIES[preset_names[0]]["sql"]
    if "active_preset" not in st.session_state:
        st.session_state.active_preset = preset_names[0]

    selected_preset = st.selectbox(
        "Choose a Market-Ready SQL Query",
        options=preset_names,
        index=preset_names.index(st.session_state.active_preset),
    )

    if selected_preset != st.session_state.active_preset:
        st.session_state.active_preset = selected_preset
        st.session_state.sql_editor_text = PRESET_QUERIES[selected_preset]["sql"]

    st.caption(PRESET_QUERIES[selected_preset]["description"])

    with st.expander("✨ Generate SQL from Natural Language (Gemini)", expanded=False):
        nl_question = st.text_input(
            "Ask a question about customers, orders, or support_tickets",
            placeholder="e.g., Top 5 cities by average profit per completed order",
        )
        if st.button("Generate SQL"):
            if not gemini_api_key.strip():
                st.error("Enter a Gemini API Key in the sidebar to use the AI SQL Assistant.")
            elif not nl_question.strip():
                st.warning("Enter a question first.")
            else:
                try:
                    with st.spinner("Generating SQL with gemini-4-hydrogen..."):
                        generated_sql = generate_sql_with_gemini(gemini_api_key, nl_question)
                    st.session_state.sql_editor_text = generated_sql
                    st.success("SQL generated and loaded into the editor below.")
                except Exception as exc:
                    st.error(f"Gemini SQL generation failed: {exc}")

    sql_input = st.text_area(
        "SQL Query Editor (SQLite Read-Only)",
        key="sql_editor_text",
        height=230,
    )

    col_run, col_info = st.columns([1, 4])
    with col_run:
        execute_clicked = st.button("▶ Run Query", type="primary", use_container_width=True)

    if execute_clicked or "last_sql_result" not in st.session_state:
        try:
            result_df, elapsed_ms = run_sql_query(sql_input)
            st.session_state.last_sql_result = result_df
            st.session_state.last_sql_ms = elapsed_ms
            st.session_state.last_sql_error = None
        except Exception as exc:
            st.session_state.last_sql_error = str(exc)

    if st.session_state.get("last_sql_error"):
        st.error(f"SQL Error: {st.session_state.last_sql_error}")
    elif "last_sql_result" in st.session_state:
        res_df = st.session_state.last_sql_result
        ms = st.session_state.get("last_sql_ms", 0.0)
        with col_info:
            st.success(f"Returned {len(res_df):,} row(s) in {ms:.1f} ms")

        st.dataframe(res_df, use_container_width=True, hide_index=True)

        csv_bytes = res_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Query Results to CSV",
            data=csv_bytes,
            file_name="query_results.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Tab 3: A/B Test & Churn Lab (Level 2 & Level 4)
# ---------------------------------------------------------------------------
with tab_ml:
    from scipy import stats
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    st.subheader("🔬 Level 2: A/B Test — Promo Discount vs. Profit per Order")
    comp_ab = orders_df[orders_df["status"] == "Completed"].copy()
    control = comp_ab[comp_ab["discount"] == 0]["profit"].to_numpy()
    treatment = comp_ab[comp_ab["discount"] > 0]["profit"].to_numpy()
    mean_c, mean_t = float(np.mean(control)), float(np.mean(treatment))
    diff = mean_t - mean_c
    rel_lift = (diff / mean_c) * 100.0
    t_stat, p_val = stats.ttest_ind(treatment, control, equal_var=False)

    ab1, ab2, ab3, ab4 = st.columns(4)
    ab1.metric("Control Mean Profit (0% Disc)", f"${mean_c:.2f}", f"n = {len(control):,}")
    ab2.metric("Treatment Mean Profit (>0% Disc)", f"${mean_t:.2f}", f"n = {len(treatment):,}")
    ab3.metric("Profit Lift (T - C)", f"${diff:.2f}", f"{rel_lift:+.2f}%")
    ab4.metric("Welch p-value", f"{p_val:.2e}", f"t = {t_stat:.2f}")

    if p_val < 0.05 and diff < 0:
        st.error("**Statistical Decision: DO NOT SHIP blanket discounts** — statistically significant profit drop (`p < 0.05`).")
    elif p_val < 0.05 and diff > 0:
        st.success("**Statistical Decision: SHIP** — statistically significant profit lift (`p < 0.05`).")

    comp_ab["Group"] = np.where(comp_ab["discount"] == 0, "Control (0% Discount)", "Treatment (>0% Discount)")
    fig_ab = px.box(
        comp_ab,
        x="Group",
        y="profit",
        color="Group",
        title="Order Profit Distribution: Control vs. Promo Discount",
        labels={"profit": "Profit per Order ($)"},
    )
    fig_ab.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20, l=20, r=20))
    st.plotly_chart(fig_ab, use_container_width=True)

    st.divider()
    st.subheader("🤖 Level 4: Leakage-Free Customer Churn Prediction (scikit-learn)")
    with sqlite3.connect(DB_PATH) as conn_ml:
        tickets_ml = pd.read_sql_query("SELECT * FROM support_tickets", conn_ml)

    ord_ml = comp_ab.copy()
    ord_ml["order_date_dt"] = pd.to_datetime(ord_ml["order_date"])
    cutoff = pd.Timestamp("2026-08-31")
    hist = ord_ml[ord_ml["order_date_dt"] <= cutoff]
    fut = ord_ml[ord_ml["order_date_dt"] > cutoff]

    rfm = hist.groupby("customer_id", as_index=False).agg(
        last_order=("order_date_dt", "max"),
        frequency=("order_id", "count"),
        monetary=("revenue", "sum"),
        avg_discount=("discount", "mean"),
    )
    rfm["recency_days"] = (cutoff - rfm["last_order"]).dt.days
    t_agg = tickets_ml.groupby("customer_id", as_index=False).agg(
        ticket_count=("ticket_id", "count"),
        avg_csat=("csat_score", "mean"),
    )
    active_fut = set(fut["customer_id"].unique())
    mdf = rfm.merge(customers_df[["customer_id", "segment", "channel"]], on="customer_id", how="left").merge(
        t_agg, on="customer_id", how="left"
    )
    mdf["ticket_count"] = mdf["ticket_count"].fillna(0)
    mdf["avg_csat"] = mdf["avg_csat"].fillna(mdf["avg_csat"].median())
    mdf["churned"] = (~mdf["customer_id"].isin(active_fut)).astype(int)

    f_cols = ["recency_days", "frequency", "monetary", "avg_discount", "ticket_count", "avg_csat"]
    X, y = mdf[f_cols], mdf["churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    pipe.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    mdf["churn_prob"] = pipe.predict_proba(X)[:, 1]

    m1, m2, m3 = st.columns(3)
    m1.metric("Cohort Customers", f"{len(mdf):,}")
    m2.metric("90-Day Churn Rate", f"{y.mean()*100:.1f}%")
    m3.metric("Test ROC-AUC", f"{auc:.3f}")

    coefs_df = pd.DataFrame(
        {"Feature": f_cols, "Log-Odds Weight": pipe.named_steps["clf"].coef_[0]}
    ).sort_values("Log-Odds Weight", ascending=True)
    c_left, c_right = st.columns([1.1, 1.3])
    with c_left:
        fig_coef = px.bar(
            coefs_df,
            x="Log-Odds Weight",
            y="Feature",
            orientation="h",
            title="Churn Drivers (+ Increases Risk, - Reduces Risk)",
            color="Log-Odds Weight",
            color_continuous_scale="RdBu_r",
        )
        fig_coef.update_layout(height=340, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_coef, use_container_width=True)

    with c_right:
        st.markdown("**Top 10 High-LTV Customers at Highest Churn Risk**")
        vip_risk = (
            mdf[mdf["monetary"] >= mdf["monetary"].quantile(0.75)]
            .sort_values("churn_prob", ascending=False)
            .head(10)[["customer_id", "segment", "channel", "recency_days", "frequency", "monetary", "churn_prob"]]
            .round({"monetary": 2, "churn_prob": 3})
        )
        st.dataframe(vip_risk, use_container_width=True, hide_index=True)
