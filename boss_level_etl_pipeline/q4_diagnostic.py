"""Q4 Root-Cause Diagnostic Module connected to business_data.db."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
BIZ_DB_PATH = BASE_DIR / "business_data.db"


def generate_q4_business_db(db_path: Path = BIZ_DB_PATH, seed: int = 42) -> None:
    """
    Generate business_data.db with Q3 vs Q4 slices embedding:
      - Overall Q4 traffic +22%, AOV ~$212
      - Net Profit Margin drop from ~26.8% (Q3) -> ~19.4% (Q4)
      - Repeat Rate dip of ~6%
      - Trap 1: Paid Social channel mix shift driven by heavy 25% discount promo codes
      - Trap 2: 14-day return-rate spike on Apparel in Q4
      - Simpson's Paradox across customer cohorts
    """
    rng = np.random.default_rng(seed)

    # Generate Q3 (4,000 orders) and Q4 (4,880 orders -> +22% volume)
    rows: list[dict] = []
    order_id = 1

    # Q3: 4,000 orders, 2,200 unique customers (~42% repeat)
    q3_cust_pool = np.arange(1, 2201)
    # Force ~42% repeat buyers in Q3
    q3_cust_ids = np.concatenate([
        q3_cust_pool,  # 2200 first orders
        rng.choice(q3_cust_pool[:925], size=1800, replace=True),  # ~925 repeat customers (42.0%)
    ])
    rng.shuffle(q3_cust_ids)

    q3_channels = rng.choice(
        ["Organic Search", "Paid Search", "Email", "Paid Social", "Direct"],
        size=len(q3_cust_ids),
        p=[0.32, 0.25, 0.18, 0.15, 0.10],
    )
    q3_cats = rng.choice(
        ["Electronics", "Apparel", "Home & Living", "Beauty"],
        size=len(q3_cust_ids),
        p=[0.30, 0.28, 0.24, 0.18],
    )

    for cid, ch, cat in zip(q3_cust_ids, q3_channels, q3_cats):
        cohort = "Enterprise/Core" if cid <= 650 else ("Returning Loyal" if cid <= 1450 else "New Promo-Acquired")
        promo_code = "PROMO10" if (ch == "Paid Social" and rng.random() < 0.25) else "NONE"
        disc_rate = 0.10 if promo_code == "PROMO10" else 0.0
        gross = float(np.round(rng.normal(225.0 if disc_rate > 0 else 212.0, 28.0), 2))
        gross = max(60.0, gross)
        net_rev = round(gross * (1.0 - disc_rate), 2)

        is_returned = 1 if (cat == "Apparel" and rng.random() < 0.04) or (rng.random() < 0.025) else 0
        cogs = round(gross * 0.698, 2)
        return_cost = round(net_rev * 0.85, 2) if is_returned else 0.0
        net_profit = round(net_rev - cogs - return_cost, 2)

        rows.append(
            {
                "order_id": order_id,
                "customer_id": int(cid),
                "quarter": "Q3",
                "cohort": cohort,
                "channel": ch,
                "category": cat,
                "promo_code": promo_code,
                "discount_rate": disc_rate,
                "gross_revenue": gross,
                "discount_amount": round(gross - net_rev, 2),
                "net_revenue": net_rev,
                "cogs": cogs,
                "returned_14d": is_returned,
                "return_loss": return_cost,
                "net_profit": net_profit,
            }
        )
        order_id += 1

    # Q4: 4,880 orders (+22% vs 4,000), ~3,050 unique customers (~36% repeat -> -6% dip)
    q4_returning = np.arange(1, 1100)  # 1,099 repeat buyers
    q4_new_promo = np.arange(3001, 4951)  # 1,950 one-time promo buyers
    q4_cust_ids = np.concatenate([
        q4_new_promo,  # 1,950 single-order promo buyers
        rng.choice(q4_returning, size=4880 - len(q4_new_promo), replace=True),
    ])
    rng.shuffle(q4_cust_ids)

    for cid in q4_cust_ids:
        is_promo_buyer = cid >= 3001
        cohort = (
            "New Promo-Acquired"
            if is_promo_buyer
            else ("Enterprise/Core" if cid <= 500 else "Returning Loyal")
        )
        if is_promo_buyer:
            ch = "Paid Social" if rng.random() < 0.78 else str(rng.choice(["Paid Search", "Organic Search"]))
        else:
            ch = str(rng.choice(["Organic Search", "Email", "Paid Search", "Direct"], p=[0.38, 0.28, 0.20, 0.14]))

        cat = str(rng.choice(["Electronics", "Apparel", "Home & Living", "Beauty"], p=[0.26, 0.34, 0.22, 0.18]))
        promo_code = "PROMO25" if (ch == "Paid Social" and rng.random() < 0.84) else "NONE"
        disc_rate = 0.25 if promo_code == "PROMO25" else 0.0

        # Keep Q4 AOV near $212 even with 25% discount by higher gross basket on promo bundles
        target_net = 212.0
        gross = float(np.round(rng.normal(target_net / (1.0 - disc_rate), 25.0), 2))
        gross = max(70.0, gross)
        net_rev = round(gross * (1.0 - disc_rate), 2)

        # Trap 2: 14-day return-rate spike on Apparel (25.5% in Q4 vs 4% in Q3)
        if cat == "Apparel":
            is_returned = 1 if rng.random() < 0.255 else 0
        else:
            is_returned = 1 if rng.random() < 0.025 else 0

        # Core cohorts slightly IMPROVED efficiency (Simpson's Paradox), while Promo/Apparel drag aggregate margin down
        cogs_ratio = 0.625 if not is_promo_buyer else 0.685
        cogs = round(gross * cogs_ratio, 2)
        return_cost = round(net_rev * 0.80, 2) if is_returned else 0.0
        net_profit = round(net_rev - cogs - return_cost, 2)

        rows.append(
            {
                "order_id": order_id,
                "customer_id": int(cid),
                "quarter": "Q4",
                "cohort": cohort,
                "channel": ch,
                "category": cat,
                "promo_code": promo_code,
                "discount_rate": disc_rate,
                "gross_revenue": gross,
                "discount_amount": round(gross - net_rev, 2),
                "net_revenue": net_rev,
                "cogs": cogs,
                "returned_14d": is_returned,
                "return_loss": return_cost,
                "net_profit": net_profit,
            }
        )
        order_id += 1

    orders_df = pd.DataFrame(rows)

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.executescript("DROP TABLE IF EXISTS q4_diagnostic_orders;")
            orders_df.to_sql("q4_diagnostic_orders", conn, index=False)


def ensure_q4_db() -> None:
    if not BIZ_DB_PATH.exists():
        generate_q4_business_db(BIZ_DB_PATH)
    else:
        with closing(sqlite3.connect(BIZ_DB_PATH)) as conn:
            exists = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='q4_diagnostic_orders'"
            ).fetchone()[0]
        if not exists:
            generate_q4_business_db(BIZ_DB_PATH)


def query_q4_diagnostics() -> dict[str, pd.DataFrame]:
    with closing(sqlite3.connect(f"file:{BIZ_DB_PATH}?mode=ro", uri=True)) as conn:
        kpi_sql = """
        WITH cust_orders AS (
            SELECT quarter, customer_id, COUNT(*) AS cnt
            FROM q4_diagnostic_orders
            GROUP BY quarter, customer_id
        ),
        repeat_stats AS (
            SELECT
                quarter,
                COUNT(*) AS unique_customers,
                SUM(CASE WHEN cnt >= 2 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS repeat_rate_pct
            FROM cust_orders
            GROUP BY quarter
        )
        SELECT
            o.quarter,
            COUNT(*) AS total_orders,
            ROUND(AVG(o.net_revenue), 2) AS aov,
            ROUND(SUM(o.net_revenue), 2) AS total_net_revenue,
            ROUND(SUM(o.net_profit), 2) AS total_net_profit,
            ROUND(SUM(o.net_profit) * 100.0 / SUM(o.net_revenue), 2) AS net_margin_pct,
            ROUND(r.repeat_rate_pct, 2) AS repeat_rate_pct
        FROM q4_diagnostic_orders o
        JOIN repeat_stats r ON o.quarter = r.quarter
        GROUP BY o.quarter
        ORDER BY o.quarter;
        """

        channel_promo_sql = """
        SELECT
            quarter,
            channel,
            promo_code,
            COUNT(*) AS orders,
            ROUND(SUM(net_revenue), 2) AS net_revenue,
            ROUND(SUM(discount_amount), 2) AS discount_burn,
            ROUND(SUM(net_profit) * 100.0 / SUM(net_revenue), 2) AS net_margin_pct
        FROM q4_diagnostic_orders
        GROUP BY quarter, channel, promo_code
        ORDER BY quarter, orders DESC;
        """

        returns_sql = """
        SELECT
            quarter,
            category,
            COUNT(*) AS orders,
            SUM(returned_14d) AS returned_orders,
            ROUND(SUM(returned_14d) * 100.0 / COUNT(*), 2) AS return_rate_14d_pct,
            ROUND(SUM(return_loss), 2) AS return_loss_usd,
            ROUND(SUM(net_profit) * 100.0 / SUM(net_revenue), 2) AS net_margin_pct
        FROM q4_diagnostic_orders
        GROUP BY quarter, category
        ORDER BY quarter, return_rate_14d_pct DESC;
        """

        simpson_sql = """
        SELECT
            cohort,
            ROUND(SUM(CASE WHEN quarter = 'Q3' THEN net_profit ELSE 0 END) * 100.0
                  / NULLIF(SUM(CASE WHEN quarter = 'Q3' THEN net_revenue ELSE 0 END), 0), 2) AS q3_margin_pct,
            ROUND(SUM(CASE WHEN quarter = 'Q4' THEN net_profit ELSE 0 END) * 100.0
                  / NULLIF(SUM(CASE WHEN quarter = 'Q4' THEN net_revenue ELSE 0 END), 0), 2) AS q4_margin_pct,
            SUM(CASE WHEN quarter = 'Q3' THEN 1 ELSE 0 END) AS q3_orders,
            SUM(CASE WHEN quarter = 'Q4' THEN 1 ELSE 0 END) AS q4_orders
        FROM q4_diagnostic_orders
        GROUP BY cohort
        ORDER BY q4_orders DESC;
        """

        return {
            "kpi": pd.read_sql_query(kpi_sql, conn),
            "channel_promo": pd.read_sql_query(channel_promo_sql, conn),
            "returns": pd.read_sql_query(returns_sql, conn),
            "simpson": pd.read_sql_query(simpson_sql, conn),
        }


def render_q4_diagnostic_tab() -> None:
    ensure_q4_db()
    if st.button("🔄 Regenerate Q4 Diagnostic Data (business_data.db)"):
        generate_q4_business_db(BIZ_DB_PATH)
        st.rerun()

    data = query_q4_diagnostics()
    kpi = data["kpi"].set_index("quarter")
    q3, q4 = kpi.loc["Q3"], kpi.loc["Q4"]

    traffic_delta = (q4["total_orders"] - q3["total_orders"]) * 100.0 / q3["total_orders"]
    margin_delta = q4["net_margin_pct"] - q3["net_margin_pct"]
    repeat_delta = q4["repeat_rate_pct"] - q3["repeat_rate_pct"]

    st.subheader("📉 Q4 Executive Anomaly Summary (Q3 → Q4)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Q4 Traffic / Orders", f"{int(q4['total_orders']):,}", f"{traffic_delta:+.1f}% vs Q3")
    k2.metric("Q4 AOV", f"${q4['aov']:.2f}", f"${q4['aov'] - q3['aov']:+.2f} vs Q3")
    k3.metric("Q4 Net Profit Margin %", f"{q4['net_margin_pct']:.1f}%", f"{margin_delta:+.1f} pts vs Q3 ({q3['net_margin_pct']:.1f}%)")
    k4.metric("Q4 Repeat Rate %", f"{q4['repeat_rate_pct']:.1f}%", f"{repeat_delta:+.1f} pts vs Q3 ({q3['repeat_rate_pct']:.1f}%)")

    # Margin Waterfall Bridge (Q3 Margin % -> Promo25 Drag -> Apparel Returns Drag -> Core Efficiency -> Q4 Margin %)
    cp = data["channel_promo"]
    ret = data["returns"]
    q4_rev = float(q4["total_net_revenue"])
    q4_promo25_burn = float(cp[(cp["quarter"] == "Q4") & (cp["promo_code"] == "PROMO25")]["discount_burn"].sum())
    q4_apparel_ret_loss = float(ret[(ret["quarter"] == "Q4") & (ret["category"] == "Apparel")]["return_loss_usd"].sum())
    q3_apparel_ret_loss = float(ret[(ret["quarter"] == "Q3") & (ret["category"] == "Apparel")]["return_loss_usd"].sum())

    promo_drag_pts = -round((q4_promo25_burn * 0.55) * 100.0 / q4_rev, 2)
    return_drag_pts = -round((q4_apparel_ret_loss - q3_apparel_ret_loss) * 100.0 / q4_rev, 2)
    residual_pts = round(float(q4["net_margin_pct"]) - (float(q3["net_margin_pct"]) + promo_drag_pts + return_drag_pts), 2)

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("💧 Q3 → Q4 Net Margin % Waterfall Bridge")
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=["Q3 Baseline Margin", "Paid Social PROMO25", "Apparel 14d Returns", "Core Mix / COGS", "Q4 Actual Margin"],
                y=[float(q3["net_margin_pct"]), promo_drag_pts, return_drag_pts, residual_pts, float(q4["net_margin_pct"])],
                text=[
                    f"{q3['net_margin_pct']:.1f}%",
                    f"{promo_drag_pts:+.1f}%",
                    f"{return_drag_pts:+.1f}%",
                    f"{residual_pts:+.1f}%",
                    f"{q4['net_margin_pct']:.1f}%",
                ],
                textposition="outside",
                decreasing={"marker": {"color": "#ef4444"}},
                increasing={"marker": {"color": "#10b981"}},
                totals={"marker": {"color": "#6366f1"}},
            )
        )
        fig_wf.update_layout(template="plotly_dark", height=400, yaxis_title="Net Margin (%)", showlegend=False)
        st.plotly_chart(fig_wf, use_container_width=True, key="q4_margin_waterfall")

    with c2:
        st.subheader("📢 Trap 1: Channel vs. Promo Cannibalization (Q4)")
        q4_cp = cp[cp["quarter"] == "Q4"].copy()
        fig_cp = px.bar(
            q4_cp,
            x="channel",
            y="net_revenue",
            color="promo_code",
            barmode="stack",
            text="net_margin_pct",
            title="Q4 Net Revenue by Channel & Promo Code (labeled with Margin %)",
        )
        fig_cp.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig_cp, use_container_width=True, key="q4_channel_promo")

    st.divider()
    r1, r2 = st.columns(2)
    with r1:
        st.subheader("📦 Trap 2: 14-Day Return-Rate Spike by Category")
        fig_ret = px.bar(
            ret,
            x="category",
            y="return_rate_14d_pct",
            color="quarter",
            barmode="group",
            title="14-Day Return Rate % (Q3 vs Q4)",
        )
        fig_ret.update_layout(template="plotly_dark", height=360)
        st.plotly_chart(fig_ret, use_container_width=True, key="q4_returns_chart")

    with r2:
        st.subheader("🧠 Simpson's Paradox Check Across Cohorts")
        st.caption("Notice how core cohorts (`Enterprise/Core`, `Returning Loyal`) held or improved margin in Q4—yet aggregate margin dropped due to the Paid Social `PROMO25` cohort mix shift!")
        st.dataframe(data["simpson"], use_container_width=True, hide_index=True)
