import pandas as pd
from src.config import RAW_DATA_PATH


def load_raw_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load and combine all sheets from the UCI Online Retail II workbook."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Ensure online_retail_II.xlsx is placed inside data/raw/."
        )

    print(f"Loading workbook from: {path}")
    print("(This takes ~30-60 seconds for ~1M+ rows...)\n")

    sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    dfs = []

    for sheet_name, sheet_df in sheets.items():
        sheet_df.columns = sheet_df.columns.str.strip()
        print(
            f"  -> Loaded '{sheet_name}': "
            f"{sheet_df.shape[0]:,} rows x {sheet_df.shape[1]} cols"
        )
        sheet_df["SourceSheet"] = sheet_name
        dfs.append(sheet_df)

    df = pd.concat(dfs, ignore_index=True)

    # Validate expected schema before auditing
    expected_cols = {
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
    }
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing expected columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    assert len(df) > 0, "Loaded DataFrame is empty."
    return df


def audit_data(df: pd.DataFrame) -> None:
    """Print a comprehensive Phase 2 data quality audit report."""
    print("\n" + "=" * 65)
    print("PHASE 2: DATA UNDERSTANDING & QUALITY AUDIT")
    print("=" * 65)

    # 1. Shape & Data Types
    print(f"\n1. SHAPE: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\n2. DATA TYPES:")
    print(df.dtypes.to_string())

    # 3. Missing Values
    print("\n3. MISSING VALUES:")
    null_counts = df.isna().sum()
    null_pct = (null_counts / len(df) * 100).round(2)
    null_summary = pd.DataFrame(
        {"MissingCount": null_counts, "MissingPct": null_pct}
    )
    null_filtered = null_summary[null_summary["MissingCount"] > 0]
    print(null_filtered.to_string() if not null_filtered.empty else "  None")

    # 4. Exact Duplicates (excluding our SourceSheet helper column)
    raw_cols = [c for c in df.columns if c != "SourceSheet"]
    dup_count = df.duplicated(subset=raw_cols).sum()
    print(
        f"\n4. EXACT DUPLICATE ROWS: {dup_count:,} "
        f"({dup_count / len(df) * 100:.2f}%)"
    )

    # 5. Date Range
    print(
        f"\n5. DATE RANGE: {df['InvoiceDate'].min()} "
        f"to {df['InvoiceDate'].max()}"
    )

    # 6. Cancellations & Value Anomalies
    invoice_str = df["Invoice"].astype(str).str.strip()
    cancel_count = invoice_str.str.startswith("C").sum()
    neg_qty_count = (df["Quantity"] < 0).sum()
    zero_qty_count = (df["Quantity"] == 0).sum()
    neg_price_count = (df["Price"] < 0).sum()
    zero_price_count = (df["Price"] == 0).sum()

    print("\n6. CANCELLATIONS & VALUE ANOMALIES:")
    print(f"  - Invoices starting with 'C' (cancellations): {cancel_count:,}")
    print(f"  - Negative Quantity rows:                     {neg_qty_count:,}")
    print(f"  - Zero Quantity rows:                         {zero_qty_count:,}")
    print(f"  - Negative Price rows:                        {neg_price_count:,}")
    print(f"  - Zero Price rows:                            {zero_price_count:,}")

    # 7. Non-product StockCodes (no digits at all, e.g., POST, M, D, BANK CHARGES)
    stock_str = df["StockCode"].astype(str).str.strip()
    non_product_mask = ~stock_str.str.contains(r"\d", regex=True)
    print(
        f"\n7. NON-PRODUCT STOCK CODES (no digits): "
        f"{non_product_mask.sum():,} rows"
    )
    print("  Top 10 non-product StockCodes:")
    print(stock_str[non_product_mask].value_counts().head(10).to_string())

    # 8. Cardinality
    print("\n8. UNIQUE COUNTS:")
    print(f"  - Unique Invoices:    {df['Invoice'].nunique():,}")
    print(f"  - Unique StockCodes:  {df['StockCode'].nunique():,}")
    print(
        f"  - Unique Customer IDs:{df['Customer ID'].nunique():,} "
        "(excluding NaN)"
    )
    print(f"  - Unique Countries:   {df['Country'].nunique():,}")

    # 9. Summary Statistics & Extreme Percentiles
    print("\n9. NUMERIC SUMMARY STATISTICS (OUTLIER CHECK):")
    stats = df[["Quantity", "Price"]].describe(
        percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]
    ).round(2)
    print(stats.to_string())

    # 10. Sample Rows
    print("\n10. SAMPLE ROWS (FIRST 5):")
    print(df.head(5).to_string())

    print("\n" + "=" * 65)
    print("PHASE 2 AUDIT COMPLETE.")
    print("=" * 65)


if __name__ == "__main__":
    raw_df = load_raw_data()
    audit_data(raw_df)