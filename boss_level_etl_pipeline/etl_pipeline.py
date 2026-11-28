from __future__ import annotations

import io
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_feeds"
SHOPIFY_PATH = RAW_DIR / "shopify_webhooks.json"
POS_PATH = RAW_DIR / "offline_pos_dump.csv"
REFUNDS_PATH = RAW_DIR / "refunds_ledger.csv"
DB_PATH = BASE_DIR / "retail_warehouse.db"
DEFAULT_EXCEL_PATH = BASE_DIR / "CEO_Reconciliation_Report.xlsx"


def normalize_phone(phone: Any) -> str | None:
    """Normalize Indian/international phone variants (+91-98..., 098..., 98...) to 10-digit canonical key."""
    if phone is None or (isinstance(phone, float) and np.isnan(phone)):
        return None
    digits = re.sub(r"\D", "", str(phone))
    if len(digits) >= 10:
        return digits[-10:]
    return None


def parse_mixed_discount(raw_val: Any, gross_amount: float) -> tuple[float, bool]:
    """
    Parse mixed discount formats ('10%', '15%', flat float/int, None) into a flat currency discount.
    Returns (discount_amount, was_malformed_or_string).
    """
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return 0.0, False
    s = str(raw_val).strip()
    if not s or s.lower() in {"none", "null", "nan", "n/a"}:
        return 0.0, True
    if s.endswith("%"):
        try:
            pct = float(s[:-1].strip()) / 100.0
            return round(max(0.0, min(gross_amount, gross_amount * pct)), 2), True
        except ValueError:
            return 0.0, True
    try:
        val = float(s)
        # Treat values in (0, 1) as fractional percentage if mistakenly sent as 0.10, else flat currency
        if 0 < val < 1:
            return round(gross_amount * val, 2), True
        return round(max(0.0, min(gross_amount, val)), 2), False
    except ValueError:
        return 0.0, True


def generate_dirty_feeds(seed: int = 42) -> dict[str, Path]:
    """
    Generate realistic messy raw feeds:
    - shopify_webhooks.json (with duplicate order_id retries + conflicting updated_at, mixed phones, string % discounts, NULL customer_id)
    - offline_pos_dump.csv (with mixed phone formats, overlapping customers for cross-channel stitching, flat/string discounts)
    - refunds_ledger.csv (late-arriving partial & full refunds)
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 120 canonical customers; first 45 shop both Online (Shopify) and Offline (POS)
    base_phones = [f"98{rng.integers(10000000, 99999999)}" for _ in range(120)]
    cities = ["Mumbai", "Bengaluru", "Delhi", "Pune", "Hyderabad"]
    segments = ["Consumer", "SMB", "VIP"]
    categories = ["Electronics", "Apparel", "Home & Living", "Beauty"]
    stores_pos = ["Store_Mumbai_Flagship", "Store_BLR_Indiranagar", "Store_Delhi_Select"]

    dates = pd.date_range("2026-11-01", "2026-11-28", freq="D")

    def format_messy_phone(p10: str) -> str:
        style = rng.choice(["plus91_dash", "plus91_space", "raw10", "leading0"])
        if style == "plus91_dash":
            return f"+91-{p10[:5]}-{p10[5:]}"
        if style == "plus91_space":
            return f"+91 {p10}"
        if style == "leading0":
            return f"0{p10}"
        return p10

    shopify_events: list[dict[str, Any]] = []
    pos_rows: list[dict[str, Any]] = []
    refund_rows: list[dict[str, Any]] = []

    order_seq = 10001
    all_orders_meta: list[dict[str, Any]] = []

    # Generate Shopify Online Orders (approx 420 unique orders)
    for d in dates:
        n_orders = int(rng.integers(12, 19))
        for _ in range(n_orders):
            oid = f"SHP-{order_seq}"
            order_seq += 1
            cust_idx = int(rng.integers(0, 85))  # 0..44 overlap with POS
            phone_raw = format_messy_phone(base_phones[cust_idx])
            cust_id = None if rng.random() < 0.08 else f"SHP_CUST_{cust_idx:03d}"

            cat = str(rng.choice(categories))
            gross = round(float(rng.uniform(800, 6500)), 2)
            cogs_ratio = float(rng.uniform(0.55, 0.72))

            # Inject an intentional margin drop anomaly on Nov 25-27 for Shopify_Online
            if d >= pd.Timestamp("2026-11-25"):
                disc_choice = rng.choice(["25%", "30%", round(gross * 0.28, 2)])
                cogs_ratio = float(rng.uniform(0.68, 0.76))
            else:
                disc_choice = rng.choice([0, 0, "10%", "15%", round(float(rng.uniform(50, 250)), 2), 0.12])

            cogs = round(gross * cogs_ratio, 2)
            created_ts = d + pd.Timedelta(hours=int(rng.integers(8, 20)), minutes=int(rng.integers(0, 59)))

            event = {
                "order_id": oid,
                "customer_id": cust_id,
                "customer_phone": phone_raw,
                "customer_city": cities[cust_idx % len(cities)],
                "customer_segment": segments[cust_idx % len(segments)],
                "channel": "Shopify_Online",
                "category": cat,
                "order_date": d.strftime("%Y-%m-%d"),
                "updated_at": created_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "gross_amount": gross,
                "discount": disc_choice if isinstance(disc_choice, str) else float(disc_choice),
                "cogs": cogs,
            }
            shopify_events.append(event)
            all_orders_meta.append({"order_id": oid, "order_date": d, "gross": gross, "channel": "Shopify_Online"})

            # Deliberate duplicate webhook retries (~18% of orders) with conflicting timestamps & stale gross/discount
            if rng.random() < 0.18:
                stale_event = dict(event)
                stale_event["updated_at"] = (created_ts - pd.Timedelta(minutes=int(rng.integers(5, 90)))).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                stale_event["gross_amount"] = round(gross * 0.9, 2)
                shopify_events.append(stale_event)

                # Sometimes a 3rd retry arrives slightly later
                if rng.random() < 0.35:
                    newer_event = dict(event)
                    newer_event["updated_at"] = (created_ts + pd.Timedelta(minutes=12)).strftime("%Y-%m-%d %H:%M:%S")
                    shopify_events.append(newer_event)

    # Generate Offline POS Orders (approx 360 unique orders)
    for d in dates:
        for store in stores_pos:
            n_orders = int(rng.integers(3, 7))
            for _ in range(n_orders):
                oid = f"POS-{order_seq}"
                order_seq += 1
                cust_idx = int(rng.integers(0, 120))  # 0..44 overlap with Shopify!
                if cust_idx >= 85 or cust_idx < 45:
                    pass
                phone_raw = format_messy_phone(base_phones[cust_idx])
                cust_id = None if rng.random() < 0.12 else f"POS_C_{cust_idx:03d}"

                cat = str(rng.choice(categories))
                gross = round(float(rng.uniform(600, 5200)), 2)
                cogs_ratio = float(rng.uniform(0.54, 0.70))

                # Inject an intentional margin anomaly on Store_BLR_Indiranagar on Nov 26-28
                if store == "Store_BLR_Indiranagar" and d >= pd.Timestamp("2026-11-26"):
                    disc_raw: Any = "35%"
                    cogs_ratio = 0.74
                else:
                    disc_raw = rng.choice([0, 0, "5%", "10%", round(float(rng.uniform(40, 200)), 2), None])

                cogs = round(gross * cogs_ratio, 2)
                updated_ts = d + pd.Timedelta(hours=int(rng.integers(10, 22)), minutes=int(rng.integers(0, 59)))

                pos_rows.append(
                    {
                        "order_id": oid,
                        "customer_id": cust_id,
                        "customer_phone": phone_raw,
                        "customer_city": cities[cust_idx % len(cities)],
                        "customer_segment": segments[cust_idx % len(segments)],
                        "channel": store,
                        "category": cat,
                        "order_date": d.strftime("%Y-%m-%d"),
                        "updated_at": updated_ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "gross_amount": gross,
                        "discount": disc_raw,
                        "cogs": cogs,
                    }
                )
                all_orders_meta.append({"order_id": oid, "order_date": d, "gross": gross, "channel": store})

    # Generate Late-Arriving Partial & Full Refunds (~10% of orders)
    refund_seq = 5001
    for meta in all_orders_meta:
        # Extra refunds on Store_BLR_Indiranagar Nov 26-28 to reinforce anomaly
        prob = 0.35 if (meta["channel"] == "Store_BLR_Indiranagar" and meta["order_date"] >= pd.Timestamp("2026-11-26")) else 0.09
        if rng.random() < prob:
            lag_days = int(rng.integers(1, 6))
            refund_date = min(meta["order_date"] + pd.Timedelta(days=lag_days), pd.Timestamp("2026-11-28"))
            is_partial = rng.random() < 0.75
            refund_amt = round(meta["gross"] * float(rng.uniform(0.20, 0.55) if is_partial else 0.90), 2)
            refund_rows.append(
                {
                    "refund_id": f"REF-{refund_seq}",
                    "order_id": meta["order_id"],
                    "refund_date": refund_date.strftime("%Y-%m-%d"),
                    "refund_amount": refund_amt,
                    "refund_reason": str(rng.choice(["Partial Item Return", "Damaged in Transit", "Price Match", "Size Exchange"])),
                }
            )
            refund_seq += 1

    # Shuffle Shopify webhooks so duplicates aren't adjacent
    rng.shuffle(shopify_events)
    with open(SHOPIFY_PATH, "w", encoding="utf-8") as f:
        json.dump(shopify_events, f, indent=2)

    pd.DataFrame(pos_rows).to_csv(POS_PATH, index=False)
    pd.DataFrame(refund_rows).to_csv(REFUNDS_PATH, index=False)

    return {
        "shopify_webhooks": SHOPIFY_PATH,
        "offline_pos_dump": POS_PATH,
        "refunds_ledger": REFUNDS_PATH,
    }


def run_idempotent_etl(db_path: Path = DB_PATH) -> dict[str, Any]:
    """
    Idempotent Python + SQL ETL Pipeline:
    1. Reads raw Shopify JSON, POS CSV, and Refunds CSV.
    2. Normalizes phone keys and parses mixed discounts in Python.
    3. Stages raw events into SQLite, deduplicates via SQL ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY updated_at DESC).
    4. Stitches cross-channel customers by canonical_phone into dim_unified_customers.
    5. Loads net reconciled orders into fact_net_orders and records audit metrics in etl_audit_log.
    """
    if not (SHOPIFY_PATH.exists() and POS_PATH.exists() and REFUNDS_PATH.exists()):
        generate_dirty_feeds()

    with open(SHOPIFY_PATH, "r", encoding="utf-8") as f:
        shopify_raw = pd.DataFrame(json.load(f))
    pos_raw = pd.read_csv(POS_PATH)
    refunds_raw = pd.read_csv(REFUNDS_PATH)

    combined = pd.concat([shopify_raw, pos_raw], ignore_index=True)
    raw_event_count = len(combined)

    # Normalize phone keys & resolve NULL customer_ids via canonical phone
    combined["canonical_phone"] = combined["customer_phone"].apply(normalize_phone)
    null_cust_ids_fixed = int(combined["customer_id"].isna().sum())

    # Parse mixed discounts
    parsed = combined.apply(lambda r: parse_mixed_discount(r["discount"], float(r["gross_amount"])), axis=1)
    combined["discount_amount"] = [p[0] for p in parsed]
    combined["malformed_discount_flag"] = [1 if p[1] else 0 for p in parsed]
    malformed_discounts_fixed = int(combined["malformed_discount_flag"].sum())

    # Stage into SQLite and deduplicate using SQL Window Function
    with sqlite3.connect(db_path) as conn:
        combined[
            [
                "order_id",
                "customer_id",
                "canonical_phone",
                "customer_phone",
                "customer_city",
                "customer_segment",
                "channel",
                "category",
                "order_date",
                "updated_at",
                "gross_amount",
                "discount_amount",
                "cogs",
            ]
        ].to_sql("stg_raw_orders", conn, if_exists="replace", index=False)

        refunds_raw.to_sql("stg_refunds", conn, if_exists="replace", index=False)

        # Deduplicate orders using SQL ROW_NUMBER() window function
        dedup_sql = """
        WITH ranked_orders AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY order_id
                    ORDER BY updated_at DESC
                ) AS rn
            FROM stg_raw_orders
        )
        SELECT
            order_id,
            customer_id,
            canonical_phone,
            customer_city,
            customer_segment,
            channel,
            category,
            order_date,
            updated_at,
            ROUND(gross_amount, 2) AS gross_amount,
            ROUND(discount_amount, 2) AS discount_amount,
            ROUND(cogs, 2) AS cogs
        FROM ranked_orders
        WHERE rn = 1;
        """
        dedup_orders = pd.read_sql_query(dedup_sql, conn)
        duplicate_webhooks_caught = raw_event_count - len(dedup_orders)

        # Build dim_unified_customers by stitching online + offline identities on canonical_phone
        cust_grouped = (
            dedup_orders.dropna(subset=["canonical_phone"])
            .groupby("canonical_phone", as_index=False)
            .agg(
                city=("customer_city", "first"),
                segment=("customer_segment", "first"),
                channels_used=("channel", lambda s: sorted(set(s))),
                online_orders=("channel", lambda s: int((s == "Shopify_Online").sum())),
                offline_orders=("channel", lambda s: int((s != "Shopify_Online").sum())),
            )
        )
        cust_grouped["unified_customer_id"] = [f"UCUST-{i+1:04d}" for i in range(len(cust_grouped))]
        cust_grouped["is_cross_channel"] = (cust_grouped["online_orders"] > 0) & (cust_grouped["offline_orders"] > 0)
        cust_grouped["channels_label"] = cust_grouped["channels_used"].apply(lambda x: ", ".join(x))
        cross_channel_stitched = int(cust_grouped["is_cross_channel"].sum())

        dim_customers = cust_grouped[
            [
                "unified_customer_id",
                "canonical_phone",
                "city",
                "segment",
                "channels_label",
                "online_orders",
                "offline_orders",
                "is_cross_channel",
            ]
        ]

        # Join unified_customer_id & aggregate refunds per order_id
        refunds_agg = (
            refunds_raw.groupby("order_id", as_index=False)
            .agg(refund_amount=("refund_amount", "sum"), refund_count=("refund_id", "count"))
        )

        fact_orders = dedup_orders.merge(
            dim_customers[["canonical_phone", "unified_customer_id"]],
            on="canonical_phone",
            how="left",
        ).merge(refunds_agg, on="order_id", how="left")

        fact_orders["refund_amount"] = fact_orders["refund_amount"].fillna(0.0).round(2)
        fact_orders["refund_count"] = fact_orders["refund_count"].fillna(0).astype(int)
        # Cap refund so net revenue doesn't go below 0 on edge cases
        fact_orders["refund_amount"] = np.minimum(
            fact_orders["refund_amount"],
            np.maximum(0.0, fact_orders["gross_amount"] - fact_orders["discount_amount"]),
        ).round(2)

        fact_orders["net_revenue"] = (
            fact_orders["gross_amount"] - fact_orders["discount_amount"] - fact_orders["refund_amount"]
        ).round(2)
        fact_orders["net_margin"] = (fact_orders["net_revenue"] - fact_orders["cogs"]).round(2)
        fact_orders["net_margin_pct"] = np.where(
            fact_orders["net_revenue"] > 0,
            (fact_orders["net_margin"] / fact_orders["net_revenue"] * 100.0).round(2),
            0.0,
        )

        fact_final = fact_orders[
            [
                "order_id",
                "unified_customer_id",
                "order_date",
                "updated_at",
                "channel",
                "category",
                "gross_amount",
                "discount_amount",
                "refund_amount",
                "net_revenue",
                "cogs",
                "net_margin",
                "net_margin_pct",
                "refund_count",
            ]
        ].sort_values(["order_date", "order_id"])

        # Idempotent Star Schema load (replace cleanly inside transaction)
        dim_customers.to_sql("dim_unified_customers", conn, if_exists="replace", index=False)
        fact_final.to_sql("fact_net_orders", conn, if_exists="replace", index=False)

        audit_df = pd.DataFrame(
            [
                {
                    "raw_events_ingested": raw_event_count,
                    "clean_unique_orders": len(fact_final),
                    "duplicate_webhooks_caught": duplicate_webhooks_caught,
                    "malformed_discounts_fixed": malformed_discounts_fixed,
                    "null_customer_ids_resolved": null_cust_ids_fixed,
                    "unified_customers_total": len(dim_customers),
                    "cross_channel_customers_stitched": cross_channel_stitched,
                    "late_refunds_reconciled": int((fact_final["refund_count"] > 0).sum()),
                }
            ]
        )
        audit_df.to_sql("etl_audit_log", conn, if_exists="replace", index=False)

    return audit_df.iloc[0].to_dict()


def detect_margin_anomalies(fact_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily net margin % per channel/store and 7-day rolling average.
    Flag any store/channel whose daily net margin drops >20% (relative) below its 7-day rolling average.
    """
    daily = (
        fact_df.groupby(["channel", "order_date"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            gross_sales=("gross_amount", "sum"),
            discounts=("discount_amount", "sum"),
            refunds=("refund_amount", "sum"),
            net_revenue=("net_revenue", "sum"),
            net_margin=("net_margin", "sum"),
        )
        .sort_values(["channel", "order_date"])
    )
    daily["daily_margin_pct"] = np.where(
        daily["net_revenue"] > 0, (daily["net_margin"] / daily["net_revenue"]) * 100.0, 0.0
    )
    # Prior 7-day rolling mean (shifted by 1 so the anomaly day itself doesn't dilute the baseline)
    daily["rolling_7d_margin_pct"] = (
        daily.groupby("channel")["daily_margin_pct"]
        .transform(lambda s: s.shift(1).rolling(window=7, min_periods=3).mean())
    )
    daily["relative_drop_pct"] = np.where(
        daily["rolling_7d_margin_pct"] > 0,
        ((daily["rolling_7d_margin_pct"] - daily["daily_margin_pct"]) / daily["rolling_7d_margin_pct"]) * 100.0,
        0.0,
    )
    daily["is_anomaly"] = (daily["rolling_7d_margin_pct"].notna()) & (daily["relative_drop_pct"] > 20.0)
    return daily


def build_ceo_excel_report(
    fact_df: pd.DataFrame,
    audit: dict[str, Any],
    anomalies_df: pd.DataFrame,
    output_path: Path | None = DEFAULT_EXCEL_PATH,
) -> bytes:
    """Generate formatted CEO_Reconciliation_Report.xlsx using openpyxl and return bytes."""
    wb = openpyxl.Workbook()

    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="1B365D")
    alert_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    alert_font = Font(name="Calibri", size=10, bold=True, color="C00000")
    thin = Side(style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Sheet 1: Executive_Reconciliation
    ws1 = wb.active
    ws1.title = "Executive_Reconciliation"
    ws1["A1"] = "CEO Data Reconciliation & Margin Audit Report"
    ws1["A1"].font = title_font

    gross_total = float(fact_df["gross_amount"].sum())
    disc_total = float(fact_df["discount_amount"].sum())
    ref_total = float(fact_df["refund_amount"].sum())
    net_rev_total = float(fact_df["net_revenue"].sum())
    net_margin_total = float(fact_df["net_margin"].sum())

    kpis = [
        ("Gross Sales", gross_total, "$#,##0.00"),
        ("Total Discounts", -disc_total, "$#,##0.00"),
        ("Late Refunds Reconciled", -ref_total, "$#,##0.00"),
        ("True Net Revenue", net_rev_total, "$#,##0.00"),
        ("Net Margin ($)", net_margin_total, "$#,##0.00"),
        ("Duplicate Webhooks Caught", audit["duplicate_webhooks_caught"], "#,##0"),
        ("Malformed Discounts Fixed", audit["malformed_discounts_fixed"], "#,##0"),
        ("Cross-Channel Customers Stitched", audit["cross_channel_customers_stitched"], "#,##0"),
    ]
    ws1["A3"] = "Reconciliation Metric"
    ws1["B3"] = "Value"
    for c in ("A3", "B3"):
        ws1[c].font = header_font
        ws1[c].fill = header_fill
        ws1[c].border = border

    for idx, (label, val, fmt) in enumerate(kpis, start=4):
        ws1.cell(row=idx, column=1, value=label).border = border
        c_val = ws1.cell(row=idx, column=2, value=val)
        c_val.number_format = fmt
        c_val.border = border

    # Sheet 2: Margin_Anomalies
    ws2 = wb.create_sheet("Margin_Anomalies")
    flagged = anomalies_df[anomalies_df["is_anomaly"]].sort_values(["order_date", "relative_drop_pct"], ascending=[False, False])
    anom_headers = [
        "Channel / Store",
        "Date",
        "Orders",
        "Net Revenue",
        "Daily Margin %",
        "7D Rolling Avg %",
        "Relative Drop %",
    ]
    ws2.append(anom_headers)
    for col_idx in range(1, len(anom_headers) + 1):
        c = ws2.cell(row=1, column=col_idx)
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal="center")

    for r in flagged.itertuples(index=False):
        ws2.append(
            [
                r.channel,
                r.order_date,
                int(r.orders),
                round(float(r.net_revenue), 2),
                round(float(r.daily_margin_pct) / 100.0, 4),
                round(float(r.rolling_7d_margin_pct) / 100.0, 4),
                round(float(r.relative_drop_pct) / 100.0, 4),
            ]
        )
    for row_idx in range(2, ws2.max_row + 1):
        ws2.cell(row=row_idx, column=4).number_format = "$#,##0.00"
        ws2.cell(row=row_idx, column=5).number_format = "0.00%"
        ws2.cell(row=row_idx, column=6).number_format = "0.00%"
        c_drop = ws2.cell(row=row_idx, column=7)
        c_drop.number_format = "0.00%"
        c_drop.fill = alert_fill
        c_drop.font = alert_font

    # Sheet 3: Clean_Net_Orders
    ws3 = wb.create_sheet("Clean_Net_Orders")
    ws3.append(list(fact_df.columns))
    for col_idx in range(1, len(fact_df.columns) + 1):
        c = ws3.cell(row=1, column=col_idx)
        c.font = header_font
        c.fill = header_fill
    for row in fact_df.itertuples(index=False):
        ws3.append(list(row))

    for ws in (ws1, ws2, ws3):
        for col_idx in range(1, ws.max_column + 1):
            letter = get_column_letter(col_idx)
            max_len = max((len(str(cell.value or "")) for cell in ws[letter]), default=10)
            ws.column_dimensions[letter].width = min(max(max_len + 4, 14), 38)

    buf = io.BytesIO()
    wb.save(buf)
    data = buf.getvalue()
    if output_path is not None:
        output_path.write_bytes(data)
    return data


if __name__ == "__main__":
    generate_dirty_feeds()
    audit_metrics = run_idempotent_etl()
    with sqlite3.connect(DB_PATH) as conn:
        fact_df = pd.read_sql_query("SELECT * FROM fact_net_orders", conn)
    anomalies_df = detect_margin_anomalies(fact_df)
    build_ceo_excel_report(fact_df, audit_metrics, anomalies_df, DEFAULT_EXCEL_PATH)
    print("ETL Audit:", audit_metrics)
    print("Anomalies flagged:", int(anomalies_df["is_anomaly"].sum()))
    print("Saved Excel report:", DEFAULT_EXCEL_PATH)
