from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "Order_Hour",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

REQUIRED_NON_NULL_NUMERIC: tuple[str, ...] = (
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
)

STRING_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Returned",
    "Return_Reason",
)

CITY_CANONICAL_MAP: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}

DISCOUNT_BINS: list[float] = [-0.01, 10.0, 20.0, 30.0, 40.0, 50.0, 100.0]
DISCOUNT_LABELS: list[str] = [
    "0-10%",
    "10-20%",
    "20-30%",
    "30-40%",
    "40-50%",
    "50%+",
]


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


@dataclass
class DataQualityReport:
    """Summary of dataset dimensions, cleaning actions, and quality checks."""

    raw_rows: int
    clean_rows: int
    columns: int
    date_min: str
    date_max: str
    city_aliases_normalized: int
    city_alias_details: dict[str, int] = field(default_factory=dict)
    whitespace_trimmed_cells: int = 0
    missing_ratings: int = 0
    missing_return_reasons_non_returned: int = 0
    missing_return_reasons_returned: int = 0
    duplicate_order_ids_dropped: int = 0
    invalid_date_rows_dropped: int = 0
    invalid_numeric_rows_dropped: int = 0
    invalid_returned_flags_dropped: int = 0
    net_sales_rounding_drift_rows: int = 0
    out_of_range_ratings_nulled: int = 0
    checks: list[dict[str, Any]] = field(default_factory=list)


def parse_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes strictly in memory with clear error messages."""
    if not file_bytes:
        raise DatasetValidationError("The uploaded file is empty (0 bytes).")

    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError("The uploaded CSV contains no data or headers.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetValidationError(
                f"Could not parse the CSV file cleanly ({exc}). Check delimiters and quoting."
            ) from exc
    else:
        raise DatasetValidationError(
            f"Unsupported file encoding; please upload a UTF-8 CSV file ({last_error})."
        )

    if df.empty:
        raise DatasetValidationError("The uploaded CSV has headers but 0 data rows.")

    df.columns = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            "Missing required columns: " + ", ".join(missing_cols)
        )

    return df


def _normalize_city(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Standardize known city spelling variants while preserving other names."""
    cleaned = series.fillna("Unknown").astype(str).str.strip()
    lowered = cleaned.str.lower()
    alias_counts: dict[str, int] = {}
    for alias, canonical in CITY_CANONICAL_MAP.items():
        mask = (lowered == alias) & (cleaned != canonical)
        count = int(mask.sum())
        if count > 0:
            alias_counts[f"{alias.title()} -> {canonical}"] = count
    normalized = lowered.map(CITY_CANONICAL_MAP).fillna(cleaned)
    return normalized, alias_counts


def clean_and_enrich_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate, clean in-memory, and enrich orders data without altering raw inputs."""
    df = raw_df.copy()
    raw_rows = len(df)

    # Trim leading/trailing whitespace in string columns
    trimmed_cells = 0
    for col in STRING_COLUMNS:
        non_null = df[col].notna()
        if not non_null.any():
            df[col] = pd.Series(None, index=df.index, dtype="object")
            continue
        as_str = df.loc[non_null, col].astype(str)
        stripped = as_str.str.strip()
        trimmed_cells += int((as_str != stripped).sum())
        df[col] = df[col].astype("object")
        df.loc[non_null, col] = stripped

    # Validate & parse dates
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_date_rows = int(df["Order_Date"].isna().sum())
    if invalid_date_rows == raw_rows:
        raise DatasetValidationError(
            "Column 'Order_Date' contains no valid dates. Expected YYYY-MM-DD or standard date values."
        )
    df = df.dropna(subset=["Order_Date"]).copy()

    # Coerce numeric columns safely
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    invalid_num_mask = df[list(REQUIRED_NON_NULL_NUMERIC)].isna().any(axis=1)
    invalid_numeric_rows = int(invalid_num_mask.sum())
    df = df.loc[~invalid_num_mask].copy()
    if df.empty:
        raise DatasetValidationError(
            "No valid rows remain after checking required numeric columns."
        )

    # Validate & normalize Returned flag
    returned_norm = df["Returned"].astype(str).str.strip().str.lower()
    valid_returned = returned_norm.isin({"yes", "no", "true", "false", "1", "0"})
    invalid_returned_rows = int((~valid_returned).sum())
    df = df.loc[valid_returned].copy()
    if df.empty:
        raise DatasetValidationError(
            "Column 'Returned' must contain 'Yes'/'No' values; no valid rows remained."
        )
    returned_norm = df["Returned"].astype(str).str.strip().str.lower()
    df["is_returned"] = returned_norm.isin({"yes", "true", "1"})
    df["Returned"] = np.where(df["is_returned"], "Yes", "No")

    # Deduplicate Order_ID if exact duplicates or repeated IDs appear
    dup_order_ids = int(df["Order_ID"].duplicated(keep="first").sum())
    if dup_order_ids > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()

    # Normalize City aliases (e.g., Bangalore -> Bengaluru)
    df["City"], alias_details = _normalize_city(df["City"])
    city_aliases_normalized = sum(alias_details.values())

    # Out-of-range ratings -> null instead of inventing values
    out_of_range_mask = df["Customer_Rating"].notna() & (
        (df["Customer_Rating"] < 1.0) | (df["Customer_Rating"] > 5.0)
    )
    out_of_range_ratings = int(out_of_range_mask.sum())
    if out_of_range_ratings > 0:
        df.loc[out_of_range_mask, "Customer_Rating"] = np.nan
    missing_ratings = int(df["Customer_Rating"].isna().sum())

    # Normalize Return_Reason cleanly
    missing_reason_non_ret = int((~df["is_returned"] & df["Return_Reason"].isna()).sum())
    missing_reason_ret = int((df["is_returned"] & df["Return_Reason"].isna()).sum())
    df["Return_Reason"] = np.where(
        ~df["is_returned"],
        "Not Returned",
        df["Return_Reason"].fillna("Unspecified"),
    )

    # Accounting / rounding audit check on Net_Sales_INR
    expected_net = df["Gross_Sales_INR"] * (1.0 - df["Discount_Pct"] / 100.0)
    net_drift_rows = int(((df["Net_Sales_INR"] - expected_net).abs() > 5.0).sum())

    # Derived financial & operational features
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Discount_Amount_INR"] = (df["Gross_Sales_INR"] - df["Net_Sales_INR"]).clip(lower=0.0)
    df["Realized_Net_Sales_INR"] = np.where(df["is_returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Sales_INR"] = np.where(df["is_returned"], df["Net_Sales_INR"], 0.0)
    df["Base_Margin_Pct"] = np.where(
        df["List_Price_INR"] > 0,
        (df["List_Price_INR"] - df["Unit_Cost_INR"]) / df["List_Price_INR"] * 100.0,
        0.0,
    )
    df["Order_Margin_Pct"] = np.where(
        df["Net_Sales_INR"] > 0,
        df["Contribution_Profit_INR"] / df["Net_Sales_INR"] * 100.0,
        0.0,
    )
    df["Is_Loss_Order"] = df["Contribution_Profit_INR"] < 0
    df["Loss_Amount_INR"] = np.where(df["Is_Loss_Order"], -df["Contribution_Profit_INR"], 0.0)
    df["Delivery_Delay_Hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    df["Is_Late_Delivery"] = df["Delivery_Delay_Hours"] > 0
    df["Delivery_Status"] = np.where(df["Is_Late_Delivery"], "Late Delivery", "On-Time")
    df["Discount_Band"] = pd.cut(
        df["Discount_Pct"].clip(lower=0.0, upper=100.0),
        bins=DISCOUNT_BINS,
        labels=DISCOUNT_LABELS,
    )
    df["Order_Day"] = df["Order_Date"].dt.date
    df["Day_of_Week"] = df["Order_Date"].dt.day_name()

    checks = [
        {
            "Check": "City name standardization",
            "Affected Rows": city_aliases_normalized,
            "Action Taken": (
                ", ".join(f"{k} ({v})" for k, v in alias_details.items())
                if alias_details
                else "No inconsistent city aliases found"
            ),
        },
        {
            "Check": "Missing Customer_Rating",
            "Affected Rows": missing_ratings,
            "Action Taken": "Preserved as NaN in rating averages (not imputed with 0)",
        },
        {
            "Check": "Missing Return_Reason (non-returned orders)",
            "Affected Rows": missing_reason_non_ret,
            "Action Taken": "Normalized to 'Not Returned' for reporting",
        },
        {
            "Check": "Missing Return_Reason (returned orders)",
            "Affected Rows": missing_reason_ret,
            "Action Taken": (
                "Filled with 'Unspecified'" if missing_reason_ret else "None missing"
            ),
        },
        {
            "Check": "Duplicate Order_ID rows",
            "Affected Rows": dup_order_ids,
            "Action Taken": "Dropped duplicates" if dup_order_ids else "0 duplicates found",
        },
        {
            "Check": "Invalid date / numeric / return rows",
            "Affected Rows": invalid_date_rows + invalid_numeric_rows + invalid_returned_rows,
            "Action Taken": (
                "Excluded invalid rows"
                if (invalid_date_rows + invalid_numeric_rows + invalid_returned_rows)
                else "All rows valid"
            ),
        },
        {
            "Check": "Net_Sales vs Gross*(1-Discount) > ₹5 drift",
            "Affected Rows": net_drift_rows,
            "Action Taken": "Retained reported Net_Sales_INR & Contribution_Profit_INR as accounting truth",
        },
    ]

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        columns=len(raw_df.columns),
        date_min=df["Order_Date"].min().strftime("%Y-%m-%d"),
        date_max=df["Order_Date"].max().strftime("%Y-%m-%d"),
        city_aliases_normalized=city_aliases_normalized,
        city_alias_details=alias_details,
        whitespace_trimmed_cells=trimmed_cells,
        missing_ratings=missing_ratings,
        missing_return_reasons_non_returned=missing_reason_non_ret,
        missing_return_reasons_returned=missing_reason_ret,
        duplicate_order_ids_dropped=dup_order_ids,
        invalid_date_rows_dropped=invalid_date_rows,
        invalid_numeric_rows_dropped=invalid_numeric_rows,
        invalid_returned_flags_dropped=invalid_returned_rows,
        net_sales_rounding_drift_rows=net_drift_rows,
        out_of_range_ratings_nulled=out_of_range_ratings,
        checks=checks,
    )
    return df, report
