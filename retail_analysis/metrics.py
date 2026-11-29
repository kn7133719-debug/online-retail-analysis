"""Pure, independently testable definitions for the portfolio analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
                    "UnitPrice", "CustomerID", "Country"]


def _text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.mask(text.eq(""), pd.NA)


def prepare_lines(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep positive, valid sale lines; return overlapping flags and exclusive dispositions.

    Customer ID is intentionally not required: anonymized orders still contribute to sales.
    Rows are not deduplicated, since identical rows are not necessarily erroneous.
    """
    missing = set(REQUIRED_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")
    data = raw.copy()
    duplicate_rows = int(data.duplicated().sum())
    for col in ("InvoiceNo", "StockCode", "CustomerID", "Description", "Country"):
        data[col] = _text(data[col])
    # Excel numeric customer IDs may arrive as textual '12345.0'.
    data["CustomerID"] = data["CustomerID"].str.replace(r"\.0$", "", regex=True)
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")

    qty_finite = pd.Series(np.isfinite(data["Quantity"]), index=data.index)
    price_finite = pd.Series(np.isfinite(data["UnitPrice"]), index=data.index)
    masks = {
        "cancellation_invoice_C": data["InvoiceNo"].str.upper().str.startswith("C", na=False),
        "negative_quantity": qty_finite & data["Quantity"].lt(0),
        "zero_quantity": qty_finite & data["Quantity"].eq(0),
        "missing_or_nonfinite_quantity": ~qty_finite,
        "negative_unit_price": price_finite & data["UnitPrice"].lt(0),
        "zero_unit_price": price_finite & data["UnitPrice"].eq(0),
        "missing_or_nonfinite_unit_price": ~price_finite,
        "invalid_or_missing_date": data["InvoiceDate"].isna(),
        "missing_invoice": data["InvoiceNo"].isna(),
        "missing_stock_code": data["StockCode"].isna(),
        "missing_customer_id": data["CustomerID"].isna(),
        "missing_description": data["Description"].isna(),
    }
    n = len(data)
    flags = [{"flag": k, "rows": int(v.sum()), "percent_of_raw": 100 * int(v.sum()) / n if n else 0}
             for k, v in masks.items()]
    flags.append({"flag": "exact_duplicate_rows_after_first_retained", "rows": duplicate_rows,
                  "percent_of_raw": 100 * duplicate_rows / n if n else 0})
    flag_df = pd.DataFrame(flags)

    # Priority creates an additive reconciliation; overlapping flags above must not be summed.
    rules = [
        ("cancellation_invoice_C", masks["cancellation_invoice_C"]),
        ("nonpositive_or_invalid_quantity", ~qty_finite | data["Quantity"].le(0)),
        ("nonpositive_or_invalid_unit_price", ~price_finite | data["UnitPrice"].le(0)),
        ("invalid_or_missing_date", masks["invalid_or_missing_date"]),
        ("missing_invoice", masks["missing_invoice"]),
        ("missing_stock_code", masks["missing_stock_code"]),
    ]
    status = pd.Series("included", index=data.index, dtype="string")
    for reason, mask in rules:
        status.loc[status.eq("included") & mask] = reason
    dispositions = [{"disposition": name, "rows": int(status.eq(name).sum()),
                     "percent_of_raw": 100 * int(status.eq(name).sum()) / n if n else 0}
                    for name, _ in rules] + [
        {"disposition": "included", "rows": int(status.eq("included").sum()),
         "percent_of_raw": 100 * int(status.eq("included").sum()) / n if n else 0}]
    clean = data.loc[status.eq("included")].copy()
    clean["line_gross_gbp"] = clean["Quantity"] * clean["UnitPrice"]
    return clean, flag_df, pd.DataFrame(dispositions)


def build_orders(clean: pd.DataFrame) -> pd.DataFrame:
    """One order per InvoiceNo; assign earliest valid line date and unambiguous ID."""
    if clean.empty:
        raise ValueError("No qualifying sale lines")
    orders = clean.groupby("InvoiceNo", sort=False, as_index=False).agg(
        order_date=("InvoiceDate", "min"),
        last_line_date=("InvoiceDate", "max"),
        gross_turnover_gbp=("line_gross_gbp", "sum"),
        known_customer_ids=("CustomerID", "nunique"),
        customer_id=("CustomerID", "first"),
        line_count=("InvoiceNo", "size"),
    )
    orders["customer_id"] = orders["customer_id"].where(orders["known_customer_ids"].eq(1), pd.NA)
    return orders


def customer_metrics(orders: pd.DataFrame, observation_end: pd.Timestamp):
    """Monthly prior-month repeat and fixed 30-day observed repeat with right censoring."""
    known = orders.dropna(subset=["customer_id"]).copy()
    known = known.sort_values(["customer_id", "order_date", "InvoiceNo"], kind="stable")
    known["order_number"] = known.groupby("customer_id", sort=False).cumcount()
    first = known.groupby("customer_id")["order_date"].transform("first")
    known["first_order_date"] = first
    known["month_period"] = known["order_date"].dt.to_period("M")
    known["first_month_period"] = first.dt.to_period("M")
    month_customers = known.drop_duplicates(["customer_id", "month_period"]).copy()
    month_customers["returning"] = month_customers["first_month_period"] < month_customers["month_period"]
    monthly = month_customers.groupby("month_period", as_index=False).agg(
        active_identified_customers=("customer_id", "size"),
        returning_customers_prior_month=("returning", "sum"),
    )
    monthly["returning_customer_share_pct"] = (
        100 * monthly["returning_customers_prior_month"] / monthly["active_identified_customers"])

    within_30d = ((known["order_number"] > 0) &
                  (known["order_date"] <= known["first_order_date"] + pd.Timedelta(days=30)))
    known["repeat_within_30d"] = within_30d
    people = known.groupby("customer_id", as_index=False).agg(
        first_order_date=("first_order_date", "first"),
        order_count=("InvoiceNo", "size"),
        repeat_within_30d=("repeat_within_30d", "max"),
    )
    people["mature_30d"] = (people["first_order_date"] + pd.Timedelta(days=30) <= observation_end)
    people["first_month"] = people["first_order_date"].dt.to_period("M").astype(str)
    eligible = people.loc[people["mature_30d"]]
    cohorts = eligible.groupby("first_month", as_index=False).agg(
        eligible_customers=("customer_id", "size"),
        repeat_customers_30d=("repeat_within_30d", "sum"),
    )
    cohorts["repeat_30d_pct"] = 100 * cohorts["repeat_customers_30d"] / cohorts["eligible_customers"]
    # Include full cohort sizes to make partial maturity of late cohorts visible.
    all_sizes = people.groupby("first_month").size().rename("all_observed_first_customers").reset_index()
    cohorts = cohorts.merge(all_sizes, on="first_month", how="right")
    cohorts[["eligible_customers", "repeat_customers_30d"]] = cohorts[
        ["eligible_customers", "repeat_customers_30d"]].fillna(0).astype(int)
    cohorts = cohorts.sort_values("first_month").reset_index(drop=True)
    return monthly, people, cohorts


def analyze(raw: pd.DataFrame) -> tuple[dict, dict[str, pd.DataFrame]]:
    clean, flags, dispositions = prepare_lines(raw)
    raw_dates = pd.to_datetime(raw["InvoiceDate"], errors="coerce")
    start, end = raw_dates.min(), raw_dates.max()
    if pd.isna(start) or pd.isna(end):
        raise ValueError("No valid observation timestamps")
    orders = build_orders(clean)
    orders["month_period"] = orders["order_date"].dt.to_period("M")
    sales = orders.groupby("month_period", as_index=False).agg(
        gross_turnover_gbp=("gross_turnover_gbp", "sum"),
        orders=("InvoiceNo", "size"),
        identified_orders=("customer_id", "count"),
    )
    sales["unidentified_or_conflicting_orders"] = sales["orders"] - sales["identified_orders"]
    sales["aov_gbp"] = sales["gross_turnover_gbp"] / sales["orders"]
    customers, people, cohorts = customer_metrics(orders, end)
    monthly = sales.merge(customers, on="month_period", how="left")
    # Labels describe calendar-date coverage, not proof of complete collection.
    monthly["partial_calendar_month"] = monthly["month_period"].map(
        lambda m: start.normalize() > m.start_time.normalize() or end.normalize() < m.end_time.normalize())
    monthly["month"] = monthly["month_period"].astype(str)
    monthly = monthly.drop(columns="month_period")[[
        "month", "partial_calendar_month", "gross_turnover_gbp", "orders", "aov_gbp",
        "identified_orders", "unidentified_or_conflicting_orders", "active_identified_customers",
        "returning_customers_prior_month", "returning_customer_share_pct"]]
    eligible = people.loc[people["mature_30d"]]
    summary = {
        "raw_rows": int(len(raw)), "included_lines": int(len(clean)),
        "excluded_lines": int(len(raw) - len(clean)),
        "first_raw_timestamp": str(start), "last_raw_timestamp": str(end),
        "gross_turnover_gbp": float(orders["gross_turnover_gbp"].sum()),
        "orders": int(len(orders)), "aov_gbp": float(orders["gross_turnover_gbp"].sum() / len(orders)),
        "identified_orders": int(orders["customer_id"].notna().sum()),
        "unidentified_or_conflicting_orders": int(orders["customer_id"].isna().sum()),
        "invoices_with_multiple_known_customer_ids": int(orders["known_customer_ids"].gt(1).sum()),
        "invoices_with_multiple_timestamps": int(orders["last_line_date"].ne(orders["order_date"]).sum()),
        "invoices_spanning_multiple_calendar_months": int((orders["last_line_date"].dt.to_period("M") != orders["order_date"].dt.to_period("M")).sum()),
        "identified_customers": int(len(people)),
        "customers_with_2plus_observed_orders": int(people["order_count"].ge(2).sum()),
        "observed_repeat_share_pct": float(100 * people["order_count"].ge(2).mean()) if len(people) else None,
        "eligible_customers_30d": int(len(eligible)),
        "repeat_customers_30d": int(eligible["repeat_within_30d"].sum()),
        "repeat_30d_pct": float(100 * eligible["repeat_within_30d"].mean()) if len(eligible) else None,
    }
    return summary, {"monthly_metrics": monthly, "quality_flags": flags,
                     "quality_disposition": dispositions, "cohort_30d": cohorts}
