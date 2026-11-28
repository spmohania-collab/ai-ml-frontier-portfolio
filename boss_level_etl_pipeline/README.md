# Omnichannel Retail ETL Pipeline & CEO Reconciliation Suite

A production-style **Python + SQLite + openpyxl + Streamlit** data engineering pipeline that ingests messy omnichannel retail feeds (Shopify webhooks JSON, Offline POS CSV dumps, and late-arriving Refunds Ledger CSVs), resolves cross-channel customer identities, and outputs an executive reconciliation workbook.

---

## Business Problem Statement
Omnichannel retailers receive raw feeds with duplicate webhook retries, conflicting `updated_at` timestamps, inconsistent phone formats (`+91-98...`, `098...`, `98...`), mixed discount representations (`"10%"`, `0.15`, flat currency, `NULL`), and late-arriving partial/full refunds—causing finance and operations teams to misstate net revenue and customer LTV.

## Key KPIs Solved
- **Gross vs. Net Recognized Revenue** (after discounts & late refunds)
- **Cross-Channel Identity Resolution Rate** (stitching Shopify Online + Offline POS buyers via canonical 10-digit phone keys)
- **Webhook Deduplication & Quarantine Count** (flagging duplicate retries & malformed records)
- **Channel & Store-Level Profit Reconciliation**

---

## ETL & Reconciliation Logic (`etl_pipeline.py`)

### 1. Canonical Phone Normalization
Strips non-digit characters and extracts the trailing 10 digits (`normalize_phone`) to unify `+91-98xxx-xxxxx`, `098xxxxxxxx`, and `98xxxxxxxx` across Shopify and POS feeds.

### 2. Mixed Discount Parsing
Normalizes string percentages (`"15%"`), fractional rates (`0.10`), flat currency discounts, and null/malformed strings into exact currency deductions bounded by `[0, gross_amount]`:
$$\text{Net Revenue} = \text{Gross Amount} - \text{Parsed Discount} - \text{Approved Refund}$$

### 3. Idempotent Deduplication & Warehouse Load
- Deduplicates `shopify_webhooks.json` by `order_id` keeping the latest `updated_at` timestamp.
- Loads normalized `dim_customers`, `fact_orders`, `fact_refunds`, and `dq_quarantine_log` tables into `retail_warehouse.db`.
- Exports `CEO_Reconciliation_Report.xlsx` with formatted executive summary and audit tabs.

---

## Project Structure
- `etl_pipeline.py` — Dirty feed generator, normalization/deduplication engine, SQLite warehouse loader, and Excel exporter
- `app.py` — Interactive Streamlit ETL Monitor & Data Quality Command Center
- `raw_feeds/` — Sample dirty JSON/CSV feeds (`shopify_webhooks.json`, `offline_pos_dump.csv`, `refunds_ledger.csv`)
- `retail_warehouse.db` — Normalized SQLite analytical warehouse
- `CEO_Reconciliation_Report.xlsx` — Formatted executive reconciliation report

## Setup & Run
```bash
pip install -r requirements.txt
python etl_pipeline.py
streamlit run app.py
```
