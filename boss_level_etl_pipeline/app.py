from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from etl_pipeline import (
    DB_PATH,
    DEFAULT_EXCEL_PATH,
    build_ceo_excel_report,
    detect_margin_anomalies,
    generate_dirty_feeds,
    run_idempotent_etl,
)
from q4_diagnostic import render_q4_diagnostic_tab

st.set_page_config(
    page_title="Boss-Level ETL & Revenue Reconciliation Engine",
    page_icon="🛡️",
    layout="wide",
)


def ensure_warehouse_ready() -> None:
    """Run idempotent ETL if retail_warehouse.db does not yet exist."""
    if not DB_PATH.exists():
        generate_dirty_feeds()
        run_idempotent_etl()


@st.cache_data(ttl=60)
def load_warehouse_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load clean Star Schema tables and audit metrics from retail_warehouse.db."""
    with sqlite3.connect(DB_PATH) as conn:
        fact_df = pd.read_sql_query("SELECT * FROM fact_net_orders", conn)
        cust_df = pd.read_sql_query("SELECT * FROM dim_unified_customers", conn)
        audit_df = pd.read_sql_query("SELECT * FROM etl_audit_log", conn)
    audit = audit_df.iloc[0].to_dict() if not audit_df.empty else {}
    return fact_df, cust_df, audit


ensure_warehouse_ready()

# ---------------------------------------------------------------------------
# Sidebar: Pipeline Controls & Filters
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ ETL Pipeline Controls")
st.sidebar.caption("Idempotent Python + SQLite Star Schema Engine")

if st.sidebar.button("🔄 Re-Run Idempotent ETL", use_container_width=True, type="primary"):
    run_idempotent_etl()
    load_warehouse_data.clear()
    st.sidebar.success("ETL completed idempotently — zero duplicate rows added.")

if st.sidebar.button("🧪 Regenerate Messy Feeds + Run ETL", use_container_width=True):
    generate_dirty_feeds()
    run_idempotent_etl()
    load_warehouse_data.clear()
    st.sidebar.success("Fresh messy feeds generated and reconciled!")

fact_df, cust_df, audit = load_warehouse_data()

all_channels = sorted(fact_df["channel"].unique().tolist())
selected_channels = st.sidebar.multiselect(
    "Filter Channels / Stores",
    options=all_channels,
    default=all_channels,
)

filtered_fact = fact_df[fact_df["channel"].isin(selected_channels)].copy()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🛡️ Real-Time Data Reconciliation & Anomaly Engine")
st.markdown(
    "Reconciles messy **Shopify JSON webhooks**, **Offline POS CSVs**, and **Late Partial Refunds** into a clean SQLite Star Schema (`fact_net_orders`, `dim_unified_customers`), plus **Q4 Root-Cause Diagnostics** (`business_data.db`)."
)

main_tab_q4, main_tab_etl = st.tabs(
    ["🔎 Q4 Root-Cause Diagnostic (business_data.db)", "🛡️ ETL & Revenue Reconciliation"]
)

with main_tab_q4:
    render_q4_diagnostic_tab()

with main_tab_etl:

    # ---------------------------------------------------------------------------
    # 1. Data Quality Audit Card
    # ---------------------------------------------------------------------------
    st.subheader("🔍 Data Quality Audit Card (Pipeline Reconciliation)")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric(
        "Duplicate Webhooks Caught",
        f"{int(audit.get('duplicate_webhooks_caught', 0)):,}",
        help="Deduplicated via SQL ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY updated_at DESC)",
    )
    a2.metric(
        "Malformed Discounts Fixed",
        f"{int(audit.get('malformed_discounts_fixed', 0)):,}",
        help="Mixed '10%' strings, decimals, and null/invalid discount fields normalized",
    )
    a3.metric(
        "Cross-Channel Customers Stitched",
        f"{int(audit.get('cross_channel_customers_stitched', 0)):,}",
        help="Online + Offline identities stitched via normalized 10-digit phone keys",
    )
    a4.metric(
        "NULL Customer IDs Resolved",
        f"{int(audit.get('null_customer_ids_resolved', 0)):,}",
        help="Missing customer_id values recovered via canonical phone mapping",
    )
    a5.metric(
        "Late Refunds Reconciled",
        f"{int(audit.get('late_refunds_reconciled', 0)):,}",
        help=f"Clean unique orders: {int(audit.get('clean_unique_orders', 0)):,} from {int(audit.get('raw_events_ingested', 0)):,} raw events",
    )

    st.divider()

    # ---------------------------------------------------------------------------
    # 2. Net Revenue & Margin Waterfall Chart
    # ---------------------------------------------------------------------------
    gross_sales = float(filtered_fact["gross_amount"].sum())
    discounts = float(filtered_fact["discount_amount"].sum())
    refunds = float(filtered_fact["refund_amount"].sum())
    net_revenue = float(filtered_fact["net_revenue"].sum())
    net_margin = float(filtered_fact["net_margin"].sum())
    net_margin_pct = (net_margin / net_revenue * 100.0) if net_revenue > 0 else 0.0

    col_wf, col_kpi = st.columns([2.2, 1])

    with col_wf:
        st.subheader("💧 Net Revenue Reconciliation Waterfall")
        fig_wf = go.Figure(
            go.Waterfall(
                name="Revenue Bridge",
                orientation="v",
                measure=["absolute", "relative", "relative", "total"],
                x=["Gross Sales", "Discounts", "Late Refunds", "True Net Revenue"],
                y=[gross_sales, -discounts, -refunds, net_revenue],
                text=[
                    f"${gross_sales:,.0f}",
                    f"-${discounts:,.0f}",
                    f"-${refunds:,.0f}",
                    f"${net_revenue:,.0f}",
                ],
                textposition="outside",
                connector={"line": {"color": "#64748B"}},
                increasing={"marker": {"color": "#2563EB"}},
                decreasing={"marker": {"color": "#DC2626"}},
                totals={"marker": {"color": "#059669"}},
            )
        )
        fig_wf.update_layout(
            title="Gross Sales → Discounts → Refunds → True Net Revenue",
            yaxis_title="Amount ($)",
            showlegend=False,
            height=400,
            margin=dict(t=50, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    with col_kpi:
        st.subheader("📊 Reconciled Totals")
        st.metric("Gross Sales", f"${gross_sales:,.2f}")
        st.metric("Total Discounts", f"-${discounts:,.2f}")
        st.metric("Total Late Refunds", f"-${refunds:,.2f}")
        st.metric("True Net Revenue", f"${net_revenue:,.2f}")
        st.metric("Net Margin ($ / %)", f"${net_margin:,.2f} ({net_margin_pct:.2f}%)")

    st.divider()

    # ---------------------------------------------------------------------------
    # 3. Automated Anomaly Detector + 1-Click CEO Excel Export
    # ---------------------------------------------------------------------------
    anomalies_df = detect_margin_anomalies(filtered_fact)
    flagged_df = anomalies_df[anomalies_df["is_anomaly"]].sort_values(
        ["order_date", "relative_drop_pct"], ascending=[False, False]
    )

    head_col, btn_col = st.columns([3, 1.2])
    with head_col:
        st.subheader("🚨 Automated Margin Anomaly Detector (>20% Drop vs. 7-Day Rolling Avg)")
    with btn_col:
        excel_bytes = build_ceo_excel_report(filtered_fact, audit, anomalies_df, DEFAULT_EXCEL_PATH)
        st.download_button(
            label="📥 Export CEO_Reconciliation_Report.xlsx",
            data=excel_bytes,
            file_name="CEO_Reconciliation_Report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )

    if flagged_df.empty:
        st.success("No margin anomalies detected (>20% drop below 7-day rolling average) for selected channels.")
    else:
        st.error(f"Detected {len(flagged_df)} channel-day margin anomalies exceeding the 20% drop threshold!")
        display_anom = flagged_df[
            [
                "channel",
                "order_date",
                "orders",
                "net_revenue",
                "daily_margin_pct",
                "rolling_7d_margin_pct",
                "relative_drop_pct",
            ]
        ].copy()
        display_anom.columns = [
            "Channel / Store",
            "Date",
            "Orders",
            "Net Revenue ($)",
            "Daily Margin %",
            "7D Rolling Avg %",
            "Relative Drop %",
        ]
        for col in ("Net Revenue ($)", "Daily Margin %", "7D Rolling Avg %", "Relative Drop %"):
            display_anom[col] = display_anom[col].round(2)
        st.dataframe(display_anom, use_container_width=True, hide_index=True)

    fig_margin = px.line(
        anomalies_df,
        x="order_date",
        y="daily_margin_pct",
        color="channel",
        markers=True,
        title="Daily Net Margin % by Channel (with Anomaly Markers)",
        labels={"order_date": "Order Date", "daily_margin_pct": "Daily Net Margin (%)", "channel": "Channel / Store"},
    )
    if not flagged_df.empty:
        fig_margin.add_trace(
            go.Scatter(
                x=flagged_df["order_date"],
                y=flagged_df["daily_margin_pct"],
                mode="markers",
                name="Anomaly (>20% Drop)",
                marker=dict(color="red", size=12, symbol="x"),
            )
        )
    fig_margin.update_layout(height=380, hovermode="x unified", margin=dict(t=45, b=20, l=20, r=20))
    st.plotly_chart(fig_margin, use_container_width=True)

    # ---------------------------------------------------------------------------
    # 4. Level 3: dbt-Style Automated SQL Data Quality Tests
    # ---------------------------------------------------------------------------
    st.divider()
    st.subheader("✅ Level 3 (Analytics Engineering): dbt-Style SQL Data Quality Tests")

    with sqlite3.connect(DB_PATH) as conn:
        dq_checks = [
            (
                "unique_order_id",
                "fact_net_orders.order_id",
                "SELECT COUNT(*) FROM (SELECT order_id FROM fact_net_orders GROUP BY order_id HAVING COUNT(*) > 1)",
            ),
            (
                "not_null_net_revenue",
                "fact_net_orders.net_revenue",
                "SELECT COUNT(*) FROM fact_net_orders WHERE order_id IS NULL OR net_revenue IS NULL",
            ),
            (
                "unique_unified_customer_id",
                "dim_unified_customers.unified_customer_id",
                "SELECT COUNT(*) FROM (SELECT unified_customer_id FROM dim_unified_customers GROUP BY unified_customer_id HAVING COUNT(*) > 1)",
            ),
            (
                "fk_integrity_customer",
                "fact_net_orders -> dim_unified_customers",
                """SELECT COUNT(*) FROM fact_net_orders f
                   LEFT JOIN dim_unified_customers d ON f.unified_customer_id = d.unified_customer_id
                   WHERE d.unified_customer_id IS NULL""",
            ),
            (
                "accepted_categories",
                "fact_net_orders.category",
                "SELECT COUNT(*) FROM fact_net_orders WHERE category NOT IN ('Electronics', 'Apparel', 'Home & Living', 'Beauty')",
            ),
            (
                "non_negative_net_revenue",
                "fact_net_orders.net_revenue >= 0",
                "SELECT COUNT(*) FROM fact_net_orders WHERE net_revenue < 0",
            ),
        ]
        dq_results = []
        for test_name, target, sql in dq_checks:
            failing_rows = int(conn.execute(sql).fetchone()[0])
            dq_results.append(
                {
                    "Test Name": test_name,
                    "Target": target,
                    "Failing Rows": failing_rows,
                    "Status": "PASS" if failing_rows == 0 else "FAIL",
                }
            )

    dq_df = pd.DataFrame(dq_results)
    passed_cnt = int((dq_df["Status"] == "PASS").sum())
    if passed_cnt == len(dq_df):
        st.success(f"All {passed_cnt}/{len(dq_df)} warehouse schema & integrity tests PASSED.")
    else:
        st.error(f"{len(dq_df) - passed_cnt} data quality test(s) FAILED.")
    st.dataframe(dq_df, use_container_width=True, hide_index=True)

    # ---------------------------------------------------------------------------
    # 5. Star Schema Warehouse Inspector
    # ---------------------------------------------------------------------------
    with st.expander("🗄️ Inspect Clean Star Schema Tables (retail_warehouse.db)"):
        t1, t2 = st.tabs(["fact_net_orders", "dim_unified_customers"])
        with t1:
            st.dataframe(filtered_fact.head(100), use_container_width=True, hide_index=True)
        with t2:
            st.dataframe(cust_df.head(100), use_container_width=True, hide_index=True)
