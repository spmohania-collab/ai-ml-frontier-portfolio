# Business SQL Analytics Studio & Executive BI Suite

An end-to-end **SQLite + Python + Power BI + Excel** analytics studio designed for commercial Revenue Operations and Finance teams. Combines interactive SQL analytics, AI-assisted Text-to-SQL, Star-Schema BI exports, a 4-tab `openpyxl` Executive Excel Workbook, and a ready-to-open Power BI Project (`.pbip`).

---

## Business Problem Statement
Mid-market e-commerce and SaaS operations teams often struggle with fragmented order, customer, and support-ticket tables—making it slow to answer executive questions on channel profitability, cohort retention, and customer lifetime value (LTV) without manual spreadsheet wrangling.

## Key KPIs Solved
- **Total Revenue & Total Profit** (Completed Orders)
- **Net Profit Margin %** (`Total Profit / Total Revenue`)
- **Average Order Value (AOV)** (`Total Revenue / Completed Orders`)
- **Month-over-Month (MoM) Revenue Growth %**
- **Monthly Signup Cohort Retention %** (Month `0..N` post-signup)
- **Customer Value Tiers & Support CSAT vs. LTV**

---

## SQL, DAX & Analytical Formulas Used

### 1. SQL Patterns (`app.py` & `business_data.db`)
- **Channel & Segment Profitability (`INNER JOIN` + `GROUP BY`):**
  ```sql
  SELECT c.channel, c.segment, COUNT(o.order_id) AS completed_orders,
         ROUND(SUM(o.revenue), 2) AS total_revenue,
         ROUND(SUM(o.profit), 2) AS total_profit,
         ROUND(SUM(o.profit) * 100.0 / NULLIF(SUM(o.revenue), 0), 2) AS net_margin_pct
  FROM orders o
  INNER JOIN customers c ON o.customer_id = c.customer_id
  WHERE o.status = 'Completed'
  GROUP BY c.channel, c.segment;
  ```
- **Customer Value Tiers (`CTE` + `CASE WHEN`)** and **Support CSAT vs. LTV (`LEFT JOIN` + `COALESCE`)**.

### 2. Power BI DAX Measures (`bi_export/DAX_Measures_Reference.txt` & `model.bim`)
```dax
Total Revenue = CALCULATE(SUM(fact_orders[revenue]), fact_orders[status] = "Completed")
Total Profit = CALCULATE(SUM(fact_orders[profit]), fact_orders[status] = "Completed")
Profit Margin % = DIVIDE([Total Profit], [Total Revenue], 0)
Completed Orders = CALCULATE(DISTINCTCOUNT(fact_orders[order_id]), fact_orders[status] = "Completed")
Average Order Value = DIVIDE([Total Revenue], [Completed Orders], 0)
MoM Revenue Growth % =
VAR CurrentMonthRev = [Total Revenue]
VAR PrevMonthRev = CALCULATE([Total Revenue], DATEADD(dim_calendar[date], -1, MONTH))
RETURN DIVIDE(CurrentMonthRev - PrevMonthRev, PrevMonthRev, BLANK())
```

### 3. Excel Formulas (`bi_export/Executive_Sales_Report.xlsx`)
- Live `COUNTIFS` / `SUMIFS` formulas on `Executive_Summary` linked to `Raw_Orders`
- Dynamic `=XLOOKUP(...)` formulas on `Customer_Lookup_Audit` pulling `Segment`, `Channel`, and `City` from `dim_customers.csv` with green/red conditional formatting on `Profit Margin %`

---

## Project Structure
- `app.py` — Interactive Streamlit SQL Analytics & Text-to-SQL Studio
- `export_bi_deliverables.py` — Exports Star-Schema CSVs (`fact_orders.csv`, `dim_customers.csv`, `dim_calendar.csv`) and `Executive_Sales_Report.xlsx`
- `ab_test_and_churn_lab.py` — Churn & experimentation helper module
- `bi_export/Executive_Sales_Dashboard.pbip` — Complete Power BI Project (`.Dataset/model.bim` + `.Report/report.json`)

## Setup & Run
```bash
pip install -r requirements.txt
python export_bi_deliverables.py
streamlit run app.py
```
