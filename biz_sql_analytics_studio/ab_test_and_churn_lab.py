from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "business_data.db"


def run_ab_test_discount_vs_profit(conn: sqlite3.Connection) -> None:
    """Level 2: Two-sample Welch's t-test on Promo Discount (Treatment) vs No Discount (Control)."""
    df = pd.read_sql_query(
        """
        SELECT order_id, revenue, discount, profit
        FROM orders
        WHERE status = 'Completed'
        """,
        conn,
    )
    control = df[df["discount"] == 0]["profit"].to_numpy()
    treatment = df[df["discount"] > 0]["profit"].to_numpy()

    mean_c, mean_t = float(np.mean(control)), float(np.mean(treatment))
    diff = mean_t - mean_c
    rel_lift = (diff / mean_c) * 100.0
    t_stat, p_val = stats.ttest_ind(treatment, control, equal_var=False)

    # 95% Confidence Interval for difference in means
    se = np.sqrt(np.var(treatment, ddof=1) / len(treatment) + np.var(control, ddof=1) / len(control))
    ci_low, ci_high = diff - 1.96 * se, diff + 1.96 * se

    print("=== LEVEL 2: A/B TEST — PROMO DISCOUNT VS. PROFIT PER ORDER ===")
    print(f"Control (0% Discount)   : n={len(control):,}, Mean Profit=${mean_c:.2f}")
    print(f"Treatment (>0% Discount): n={len(treatment):,}, Mean Profit=${mean_t:.2f}")
    print(f"Difference (T - C)      : ${diff:.2f} ({rel_lift:+.2f}%)")
    print(f"95% CI                  : [${ci_low:.2f}, ${ci_high:.2f}]")
    print(f"Welch t-stat / p-value  : t={t_stat:.3f}, p={p_val:.6e}")
    if p_val < 0.05 and diff < 0:
        print("Decision                : DO NOT SHIP blanket discounts — statistically significant profit loss (p < 0.05).")
    elif p_val < 0.05 and diff > 0:
        print("Decision                : SHIP — statistically significant profit lift (p < 0.05).")
    else:
        print("Decision                : INCONCLUSIVE (p >= 0.05) — collect more data.")


def run_churn_prediction_model(conn: sqlite3.Connection) -> None:
    """
    Level 4: Leakage-free RFM + Support Churn Prediction using scikit-learn LogisticRegression.
    Feature window: <= 2026-08-31 | Target window: 2026-09-01 to 2026-11-28 (churned = 0 orders in target window).
    """
    orders = pd.read_sql_query("SELECT * FROM orders WHERE status = 'Completed'", conn)
    tickets = pd.read_sql_query("SELECT * FROM support_tickets", conn)
    customers = pd.read_sql_query("SELECT customer_id, segment, channel FROM customers", conn)

    orders["order_date"] = pd.to_datetime(orders["order_date"])
    cutoff = pd.Timestamp("2026-08-31")

    hist_orders = orders[orders["order_date"] <= cutoff]
    future_orders = orders[orders["order_date"] > cutoff]

    # Build RFM features from historical window ONLY (zero target leakage)
    rfm = hist_orders.groupby("customer_id", as_index=False).agg(
        last_order=("order_date", "max"),
        frequency=("order_id", "count"),
        monetary=("revenue", "sum"),
        avg_discount=("discount", "mean"),
    )
    rfm["recency_days"] = (cutoff - rfm["last_order"]).dt.days

    ticket_agg = tickets.groupby("customer_id", as_index=False).agg(
        ticket_count=("ticket_id", "count"),
        avg_csat=("csat_score", "mean"),
    )

    active_future = set(future_orders["customer_id"].unique())
    model_df = (
        rfm.merge(customers, on="customer_id", how="left")
        .merge(ticket_agg, on="customer_id", how="left")
    )
    model_df["ticket_count"] = model_df["ticket_count"].fillna(0)
    model_df["avg_csat"] = model_df["avg_csat"].fillna(model_df["avg_csat"].median())
    model_df["churned"] = (~model_df["customer_id"].isin(active_future)).astype(int)

    feature_cols = ["recency_days", "frequency", "monetary", "avg_discount", "ticket_count", "avg_csat"]
    X = model_df[feature_cols]
    y = model_df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)
    auc = roc_auc_score(y_test, y_prob)

    print("\n=== LEVEL 4: CHURN PREDICTION MODEL (SCIKIT-LEARN) ===")
    print(f"Customers in cohort     : {len(model_df):,} (Churn Rate: {y.mean()*100:.1f}%)")
    print(f"Test ROC-AUC            : {auc:.3f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=3))

    coefs = pd.Series(pipe.named_steps["clf"].coef_[0], index=feature_cols).sort_values(ascending=False)
    print("Top Churn Drivers (Standardized Log-Odds Coefficients):")
    for feat, w in coefs.items():
        direction = "increases churn risk" if w > 0 else "reduces churn risk"
        print(f"  - {feat:14s}: {w:+.3f} ({direction})")

    # Score full cohort to identify top high-value at-risk customers
    model_df["churn_prob"] = pipe.predict_proba(X)[:, 1]
    vip_at_risk = (
        model_df[model_df["monetary"] >= model_df["monetary"].quantile(0.75)]
        .sort_values("churn_prob", ascending=False)
        .head(5)
    )
    print("\nTop 5 High-LTV Customers at Highest Churn Risk:")
    print(
        vip_at_risk[["customer_id", "segment", "channel", "recency_days", "frequency", "monetary", "churn_prob"]]
        .round({"monetary": 2, "churn_prob": 3})
        .to_string(index=False)
    )


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        run_ab_test_discount_vs_profit(conn)
        run_churn_prediction_model(conn)


if __name__ == "__main__":
    main()
