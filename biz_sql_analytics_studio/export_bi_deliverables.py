"""Export Star-Schema BI CSVs and a formatted 3-tab Executive Excel Report from business_data.db."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import openpyxl
from openpyxl.formatting.rule import CellIsRule, DataBarRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "business_data.db"
BI_EXPORT_DIR = BASE_DIR / "bi_export"
EXCEL_PATH = BI_EXPORT_DIR / "Executive_Sales_Report.xlsx"


def load_source_tables(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load orders and customers tables from SQLite database."""
    with sqlite3.connect(db_path) as conn:
        orders_df = pd.read_sql_query(
            """
            SELECT
                order_id,
                customer_id,
                order_date,
                category,
                revenue,
                discount,
                profit,
                status
            FROM orders
            ORDER BY order_id
            """,
            conn,
        )
        customers_df = pd.read_sql_query(
            """
            SELECT
                customer_id,
                signup_date,
                city,
                channel,
                segment
            FROM customers
            ORDER BY customer_id
            """,
            conn,
        )
    return orders_df, customers_df


def build_raw_orders_dataset(
    orders_df: pd.DataFrame, customers_df: pd.DataFrame
) -> pd.DataFrame:
    """Join orders with customer attributes for Excel reporting."""
    merged = orders_df.merge(
        customers_df[["customer_id", "channel", "segment", "city"]],
        on="customer_id",
        how="left",
    )
    merged["order_date"] = pd.to_datetime(merged["order_date"]).dt.date
    ordered_cols = [
        "order_id",
        "order_date",
        "customer_id",
        "category",
        "channel",
        "segment",
        "city",
        "status",
        "revenue",
        "discount",
        "profit",
    ]
    return merged[ordered_cols].sort_values(["order_date", "order_id"]).reset_index(drop=True)


def build_cohort_retention(
    orders_df: pd.DataFrame, customers_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute monthly signup cohort retention percentages (Month 0..N)."""
    cust = customers_df[["customer_id", "signup_date"]].copy()
    cust["cohort_month"] = pd.to_datetime(cust["signup_date"]).dt.to_period("M")

    completed = orders_df[orders_df["status"] == "Completed"].copy()
    completed["order_month"] = pd.to_datetime(completed["order_date"]).dt.to_period("M")

    merged = completed.merge(cust[["customer_id", "cohort_month"]], on="customer_id", how="inner")
    merged["cohort_index"] = (
        (merged["order_month"].dt.year - merged["cohort_month"].dt.year) * 12
        + (merged["order_month"].dt.month - merged["cohort_month"].dt.month)
    )
    merged = merged[merged["cohort_index"] >= 0]

    cohort_sizes = cust.groupby("cohort_month")["customer_id"].nunique().rename("Cohort_Size")
    active_counts = (
        merged.groupby(["cohort_month", "cohort_index"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
    )

    retention = active_counts.div(cohort_sizes, axis=0)
    retention.insert(0, "Cohort_Size", cohort_sizes.reindex(retention.index).fillna(0).astype(int))
    retention.index = retention.index.astype(str)
    retention.index.name = "Cohort_Month"

    max_idx = max([c for c in retention.columns if isinstance(c, int)], default=0)
    rename_map = {i: f"Month_{i}" for i in range(max_idx + 1)}
    retention = retention.rename(columns=rename_map).reset_index()
    return retention


def auto_fit_columns(
    ws: openpyxl.worksheet.worksheet.Worksheet, min_width: int = 12, padding: int = 4
) -> None:
    """Auto-fit column widths based on cell values."""
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = min_width
        for cell in ws[col_letter]:
            val = cell.value
            if val is None:
                continue
            text = str(val)
            if text.startswith("="):
                max_len = max(max_len, 16)
            else:
                max_len = max(max_len, len(text) + padding)
        ws.column_dimensions[col_letter].width = min(max_len, 42)


def export_executive_excel(
    raw_orders: pd.DataFrame,
    cohort_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Generate formatted 4-tab Executive_Sales_Report.xlsx using openpyxl."""
    wb = openpyxl.Workbook()

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="1F4E78")
    subtitle_font = Font(name="Calibri", size=10, italic=True, color="595959")
    body_font = Font(name="Calibri", size=10, color="000000")
    total_font = Font(name="Calibri", size=11, bold=True, color="000000")
    total_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    zebra_fill = PatternFill(start_color="F9FAFC", end_color="F9FAFC", fill_type="solid")

    thin_side = Side(style="thin", color="D9D9D9")
    double_side = Side(style="double", color="1F4E78")
    top_thin_side = Side(style="thin", color="1F4E78")

    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    total_border = Border(top=top_thin_side, bottom=double_side, left=thin_side, right=thin_side)

    currency_fmt = "$#,##0.00"
    int_fmt = "#,##0"
    pct_fmt = "0.0%"
    date_fmt = "yyyy-mm-dd"

    # ------------------------------------------------------------------
    # Create the 4 tabs in exact executive order
    # ------------------------------------------------------------------
    ws_summary = wb.active
    ws_summary.title = "Executive_Summary"
    ws_cohort = wb.create_sheet(title="Cohort_Retention")
    ws_raw = wb.create_sheet(title="Raw_Orders")
    ws_audit = wb.create_sheet(title="Customer_Lookup_Audit")

    # ------------------------------------------------------------------
    # Tab 3: Raw_Orders (populated first so Executive_Summary links to it)
    # ------------------------------------------------------------------
    raw_headers = [
        "Order ID",
        "Order Date",
        "Customer ID",
        "Category",
        "Channel",
        "Segment",
        "City",
        "Status",
        "Revenue",
        "Discount",
        "Profit",
    ]
    ws_raw.append(raw_headers)
    for col_idx in range(1, len(raw_headers) + 1):
        cell = ws_raw.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = cell_border
    ws_raw.row_dimensions[1].height = 24

    for row in raw_orders.itertuples(index=False):
        ws_raw.append(list(row))

    last_raw_row = len(raw_orders) + 1
    for r in range(2, last_raw_row + 1):
        ws_raw.cell(row=r, column=1).number_format = "0"
        ws_raw.cell(row=r, column=2).number_format = date_fmt
        ws_raw.cell(row=r, column=3).number_format = "0"
        ws_raw.cell(row=r, column=9).number_format = currency_fmt
        ws_raw.cell(row=r, column=10).number_format = pct_fmt
        ws_raw.cell(row=r, column=11).number_format = currency_fmt

    ws_raw.freeze_panes = "A2"
    ws_raw.auto_filter.ref = f"A1:K{last_raw_row}"
    auto_fit_columns(ws_raw, min_width=12, padding=3)

    # ------------------------------------------------------------------
    # Tab 1: Executive_Summary (Revenue & Profit by Channel and Segment)
    # ------------------------------------------------------------------
    ws_summary["A1"] = "Executive Sales Report — Revenue & Profit by Channel and Segment"
    ws_summary["A1"].font = title_font
    ws_summary["A2"] = (
        "Scope: Completed Orders | Live COUNTIFS / SUMIFS formulas linked to Raw_Orders"
    )
    ws_summary["A2"].font = subtitle_font

    summary_headers = [
        "Channel",
        "Segment",
        "Completed Orders",
        "Total Revenue",
        "Total Profit",
        "Profit Margin %",
        "Avg Order Value",
    ]
    header_row = 4
    for col_idx, h in enumerate(summary_headers, start=1):
        cell = ws_summary.cell(row=header_row, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center" if col_idx > 2 else "left", vertical="center")
        cell.border = cell_border
    ws_summary.row_dimensions[header_row].height = 24

    pairs = (
        raw_orders[["channel", "segment"]]
        .drop_duplicates()
        .sort_values(["channel", "segment"])
        .itertuples(index=False)
    )

    chan_range = f"Raw_Orders!$E$2:$E${last_raw_row}"
    seg_range = f"Raw_Orders!$F$2:$F${last_raw_row}"
    status_range = f"Raw_Orders!$H$2:$H${last_raw_row}"
    rev_range = f"Raw_Orders!$I$2:$I${last_raw_row}"
    profit_range = f"Raw_Orders!$K$2:$K${last_raw_row}"

    start_row = header_row + 1
    current_row = start_row
    for channel, segment in pairs:
        ws_summary.cell(row=current_row, column=1, value=channel)
        ws_summary.cell(row=current_row, column=2, value=segment)
        ws_summary.cell(
            row=current_row,
            column=3,
            value=f'=COUNTIFS({chan_range}, A{current_row}, {seg_range}, B{current_row}, {status_range}, "Completed")',
        )
        ws_summary.cell(
            row=current_row,
            column=4,
            value=f'=SUMIFS({rev_range}, {chan_range}, A{current_row}, {seg_range}, B{current_row}, {status_range}, "Completed")',
        )
        ws_summary.cell(
            row=current_row,
            column=5,
            value=f'=SUMIFS({profit_range}, {chan_range}, A{current_row}, {seg_range}, B{current_row}, {status_range}, "Completed")',
        )
        ws_summary.cell(
            row=current_row,
            column=6,
            value=f"=IF(D{current_row}=0, 0, E{current_row}/D{current_row})",
        )
        ws_summary.cell(
            row=current_row,
            column=7,
            value=f"=IF(C{current_row}=0, 0, D{current_row}/C{current_row})",
        )

        for col_idx in range(1, 8):
            c = ws_summary.cell(row=current_row, column=col_idx)
            c.font = body_font
            c.border = cell_border
            if (current_row - start_row) % 2 == 1:
                c.fill = zebra_fill

        ws_summary.cell(row=current_row, column=3).number_format = int_fmt
        ws_summary.cell(row=current_row, column=4).number_format = currency_fmt
        ws_summary.cell(row=current_row, column=5).number_format = currency_fmt
        ws_summary.cell(row=current_row, column=6).number_format = "0.00%"
        ws_summary.cell(row=current_row, column=7).number_format = currency_fmt
        current_row += 1

    end_row = current_row - 1
    total_row = current_row
    ws_summary.cell(row=total_row, column=1, value="Grand Total")
    ws_summary.cell(row=total_row, column=2, value="All Segments")
    ws_summary.cell(row=total_row, column=3, value=f"=SUM(C{start_row}:C{end_row})")
    ws_summary.cell(row=total_row, column=4, value=f"=SUM(D{start_row}:D{end_row})")
    ws_summary.cell(row=total_row, column=5, value=f"=SUM(E{start_row}:E{end_row})")
    ws_summary.cell(row=total_row, column=6, value=f"=IF(D{total_row}=0, 0, E{total_row}/D{total_row})")
    ws_summary.cell(row=total_row, column=7, value=f"=IF(C{total_row}=0, 0, D{total_row}/C{total_row})")

    for col_idx in range(1, 8):
        c = ws_summary.cell(row=total_row, column=col_idx)
        c.font = total_font
        c.fill = total_fill
        c.border = total_border

    ws_summary.cell(row=total_row, column=3).number_format = int_fmt
    ws_summary.cell(row=total_row, column=4).number_format = currency_fmt
    ws_summary.cell(row=total_row, column=5).number_format = currency_fmt
    ws_summary.cell(row=total_row, column=6).number_format = "0.00%"
    ws_summary.cell(row=total_row, column=7).number_format = currency_fmt

    ws_summary.freeze_panes = "A5"
    auto_fit_columns(ws_summary, min_width=16, padding=4)
    ws_summary.column_dimensions["A"].width = 20
    ws_summary.column_dimensions["B"].width = 20

    # ------------------------------------------------------------------
    # Tab 2: Cohort_Retention
    # ------------------------------------------------------------------
    ws_cohort["A1"] = "Monthly Customer Cohort Retention (%)"
    ws_cohort["A1"].font = title_font
    ws_cohort["A2"] = "Share of cohort customers placing Completed orders in Month 0..N post-signup"
    ws_cohort["A2"].font = subtitle_font

    cohort_headers = list(cohort_df.columns)
    cohort_header_row = 4
    for col_idx, h in enumerate(cohort_headers, start=1):
        cell = ws_cohort.cell(row=cohort_header_row, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = cell_border
    ws_cohort.row_dimensions[cohort_header_row].height = 24

    high_ret_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    mid_ret_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")

    for r_offset, row_vals in enumerate(cohort_df.itertuples(index=False), start=1):
        r_idx = cohort_header_row + r_offset
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws_cohort.cell(row=r_idx, column=c_idx, value=val)
            cell.font = body_font
            cell.border = cell_border
            if c_idx == 1:
                cell.alignment = Alignment(horizontal="center")
            elif c_idx == 2:
                cell.number_format = int_fmt
                cell.alignment = Alignment(horizontal="right")
            else:
                cell.number_format = pct_fmt
                cell.alignment = Alignment(horizontal="right")
                if isinstance(val, (int, float)):
                    if val >= 0.30:
                        cell.fill = high_ret_fill
                    elif val >= 0.15:
                        cell.fill = mid_ret_fill

    ws_cohort.freeze_panes = "C5"
    auto_fit_columns(ws_cohort, min_width=12, padding=3)
    ws_cohort.column_dimensions["A"].width = 16
    ws_cohort.column_dimensions["B"].width = 14

    # ------------------------------------------------------------------
    # Tab 4: Customer_Lookup_Audit (XLOOKUP from dim_customers.csv + Data Bars)
    # ------------------------------------------------------------------
    ws_audit["A1"] = "Customer Lookup Audit — Dynamic XLOOKUP & Profit Margin Data Bars"
    ws_audit["A1"].font = title_font
    ws_audit["A2"] = (
        "Pulls Segment, Channel, and City via =XLOOKUP() from dim_customers.csv reference (cols M:Q) for the 250-order audit sample"
    )
    ws_audit["A2"].font = subtitle_font

    # Right-side Customer Master Reference table (synced from dim_customers.csv)
    ref_headers = ["customer_id", "signup_date", "city", "channel", "segment"]
    ws_audit.cell(row=3, column=13, value="Customer Master Reference (dim_customers.csv)").font = Font(
        name="Calibri", size=10, bold=True, color="1F4E78"
    )
    for offset, h in enumerate(ref_headers):
        c = ws_audit.cell(row=4, column=13 + offset, value=h)
        c.font = header_font
        c.fill = PatternFill(start_color="334155", end_color="334155", fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = cell_border

    dim_cust_sorted = customers_df.drop_duplicates(subset=["customer_id"]).sort_values("customer_id")
    cust_start_row = 5
    for idx, row_c in enumerate(dim_cust_sorted.itertuples(index=False)):
        r_c = cust_start_row + idx
        ws_audit.cell(row=r_c, column=13, value=row_c.customer_id)
        ws_audit.cell(row=r_c, column=14, value=str(row_c.signup_date)[:10])
        ws_audit.cell(row=r_c, column=15, value=row_c.city)
        ws_audit.cell(row=r_c, column=16, value=row_c.channel)
        ws_audit.cell(row=r_c, column=17, value=row_c.segment)
    cust_end_row = cust_start_row + len(dim_cust_sorted) - 1

    audit_headers = [
        "Order ID",
        "Order Date",
        "Customer ID",
        "Category",
        "Segment (XLOOKUP)",
        "Channel (XLOOKUP)",
        "City (XLOOKUP)",
        "Revenue",
        "Profit",
        "Profit Margin %",
    ]
    audit_header_row = 4
    for col_idx, h in enumerate(audit_headers, start=1):
        cell = ws_audit.cell(row=audit_header_row, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = cell_border
    ws_audit.row_dimensions[audit_header_row].height = 24

    audit_sample = raw_orders.head(250)
    audit_start_row = 5
    for idx, row_o in enumerate(audit_sample.itertuples(index=False)):
        r_a = audit_start_row + idx
        ws_audit.cell(row=r_a, column=1, value=row_o.order_id).number_format = "0"
        c_dt = ws_audit.cell(row=r_a, column=2, value=row_o.order_date)
        c_dt.number_format = date_fmt
        ws_audit.cell(row=r_a, column=3, value=row_o.customer_id).number_format = "0"
        ws_audit.cell(row=r_a, column=4, value=row_o.category)
        ws_audit.cell(
            row=r_a,
            column=5,
            value=f'=_xlfn.XLOOKUP(C{r_a}, $M${cust_start_row}:$M${cust_end_row}, $Q${cust_start_row}:$Q${cust_end_row}, "Not Found")',
        )
        ws_audit.cell(
            row=r_a,
            column=6,
            value=f'=_xlfn.XLOOKUP(C{r_a}, $M${cust_start_row}:$M${cust_end_row}, $P${cust_start_row}:$P${cust_end_row}, "Not Found")',
        )
        ws_audit.cell(
            row=r_a,
            column=7,
            value=f'=_xlfn.XLOOKUP(C{r_a}, $M${cust_start_row}:$M${cust_end_row}, $O${cust_start_row}:$O${cust_end_row}, "Not Found")',
        )
        c_rev = ws_audit.cell(row=r_a, column=8, value=row_o.revenue)
        c_rev.number_format = currency_fmt
        c_prof = ws_audit.cell(row=r_a, column=9, value=row_o.profit)
        c_prof.number_format = currency_fmt
        c_mgn = ws_audit.cell(row=r_a, column=10, value=f"=IF(H{r_a}=0, 0, I{r_a}/H{r_a})")
        c_mgn.number_format = pct_fmt

        for col_idx in range(1, 11):
            cell = ws_audit.cell(row=r_a, column=col_idx)
            cell.font = body_font
            cell.border = cell_border
            if idx % 2 == 1:
                cell.fill = zebra_fill

    audit_end_row = audit_start_row + len(audit_sample) - 1
    margin_range = f"J{audit_start_row}:J{audit_end_row}"

    # Green data bars for Profit Margin % + red highlight for negative margins
    green_data_bar = DataBarRule(
        start_type="num",
        start_value=0,
        end_type="max",
        color="10B981",
        showValue=True,
    )
    red_neg_rule = CellIsRule(
        operator="lessThan",
        formula=["0"],
        fill=PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"),
        font=Font(name="Calibri", size=10, bold=True, color="B91C1C"),
    )
    ws_audit.conditional_formatting.add(margin_range, green_data_bar)
    ws_audit.conditional_formatting.add(margin_range, red_neg_rule)

    ws_audit.freeze_panes = "A5"
    ws_audit.auto_filter.ref = f"A4:J{audit_end_row}"
    auto_fit_columns(ws_audit, min_width=13, padding=3)
    ws_audit.column_dimensions["A"].width = 12
    ws_audit.column_dimensions["E"].width = 20
    ws_audit.column_dimensions["F"].width = 20
    ws_audit.column_dimensions["G"].width = 18
    ws_audit.column_dimensions["J"].width = 18
    ws_audit.column_dimensions["L"].width = 4

    wb.save(output_path)


def export_star_schema_csvs(
    orders_df: pd.DataFrame, customers_df: pd.DataFrame, output_dir: Path
) -> dict[str, Path]:
    """Export fact_orders.csv, dim_customers.csv, and dim_calendar.csv inside ./bi_export/."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. fact_orders.csv
    fact_orders = orders_df.copy()
    fact_orders["order_date"] = pd.to_datetime(fact_orders["order_date"]).dt.strftime("%Y-%m-%d")
    fact_orders = fact_orders[
        ["order_id", "customer_id", "order_date", "category", "status", "revenue", "discount", "profit"]
    ].sort_values("order_id")
    fact_path = output_dir / "fact_orders.csv"
    fact_orders.to_csv(fact_path, index=False)

    # 2. dim_customers.csv
    dim_customers = customers_df.drop_duplicates(subset=["customer_id"]).sort_values("customer_id").copy()
    dim_customers["signup_date"] = pd.to_datetime(dim_customers["signup_date"]).dt.strftime("%Y-%m-%d")
    dim_customers_path = output_dir / "dim_customers.csv"
    dim_customers.to_csv(dim_customers_path, index=False)

    # 3. dim_calendar.csv (with Year, Quarter, Month_Name, Day_Of_Week columns)
    order_dates = pd.to_datetime(orders_df["order_date"])
    full_dates = pd.date_range(start=order_dates.min(), end=order_dates.max(), freq="D")
    dim_calendar = pd.DataFrame(
        {
            "date": full_dates.strftime("%Y-%m-%d"),
            "Year": full_dates.year,
            "Quarter": "Q" + full_dates.quarter.astype(str),
            "Month_Number": full_dates.month,
            "Month_Name": full_dates.month_name(),
            "Day_Of_Week": full_dates.day_name(),
            "Day_Of_Week_Number": full_dates.day_of_week + 1,
            "Is_Weekend": full_dates.day_of_week >= 5,
        }
    )
    dim_calendar_path = output_dir / "dim_calendar.csv"
    dim_calendar.to_csv(dim_calendar_path, index=False)

    return {
        "fact_orders": fact_path,
        "dim_customers": dim_customers_path,
        "dim_calendar": dim_calendar_path,
    }


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    BI_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    orders_df, customers_df = load_source_tables(DB_PATH)
    raw_orders = build_raw_orders_dataset(orders_df, customers_df)
    cohort_df = build_cohort_retention(orders_df, customers_df)

    csv_paths = export_star_schema_csvs(orders_df, customers_df, BI_EXPORT_DIR)
    export_executive_excel(raw_orders, cohort_df, customers_df, EXCEL_PATH)

    for name, path in csv_paths.items():
        print(f"Exported CSV ({name}): {path}")
    print(f"Exported Excel workbook: {EXCEL_PATH}")


if __name__ == "__main__":
    main()
