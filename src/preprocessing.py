import pandas as pd
from src.config import RAW_DATA_PATH
from src.data_audit import load_raw_data

PROCESSED_DIR = RAW_DATA_PATH.parent.parent / "processed"
CLEANED_TX_PATH = PROCESSED_DIR / "cleaned_transactions.csv"
RFM_FEATURES_PATH = PROCESSED_DIR / "rfm_features.csv"

# Explicit non-product service/accounting codes identified in Phase 2
# (Preserves valid product codes without digits like DCGSSGIRL / DCGSSBOY)
NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "S",
    "BANK CHARGES",
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "CRUK",
    "B",
    "TEST001",
    "TEST002",
    "PADS",
}


def clean_transactions(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw retail transactions and log row counts at every step."""
    df = raw_df.copy()
    start_rows = len(df)
    print("\n" + "=" * 65)
    print("PHASE 3: DATA CLEANING FUNNEL")
    print("=" * 65)
    print(f"0. Initial raw rows:                      {start_rows:>10,}")

    # 1. Drop exact duplicate rows (excluding SourceSheet helper column)
    raw_cols = [c for c in df.columns if c != "SourceSheet"]
    before = len(df)
    df = df.drop_duplicates(subset=raw_cols, keep="first")
    print(
        f"1. Dropped exact duplicates:              -{before - len(df):>9,} "
        f"-> {len(df):>10,}"
    )

    # 2. Drop rows with missing Customer ID (required for customer-level RFM)
    before = len(df)
    df = df.dropna(subset=["Customer ID"]).copy()
    df["Customer ID"] = df["Customer ID"].astype(int)
    print(
        f"2. Dropped missing Customer ID:           -{before - len(df):>9,} "
        f"-> {len(df):>10,}"
    )

    # Normalize text identifiers
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()

    # 3. Remove cancellations & neutralize 1-to-1 mirror orders (e.g., ±80,995)
    before = len(df)
    is_cancel = df["Invoice"].str.startswith("C") | (df["Quantity"] < 0)
    cancels = df[is_cancel].copy()
    sales = df[~is_cancel].copy()

    cancels["abs_qty"] = cancels["Quantity"].abs()
    cancels["match_idx"] = cancels.groupby(
        ["Customer ID", "StockCode", "abs_qty"]
    ).cumcount()
    sales["match_idx"] = sales.groupby(
        ["Customer ID", "StockCode", "Quantity"]
    ).cumcount()

    cancel_keys = cancels[
        ["Customer ID", "StockCode", "abs_qty", "match_idx"]
    ].rename(columns={"abs_qty": "Quantity"})
    cancel_keys["_is_matched"] = True

    sales = sales.merge(
        cancel_keys,
        on=["Customer ID", "StockCode", "Quantity", "match_idx"],
        how="left",
    )
    matched_orders = int(sales["_is_matched"].notna().sum())
    df = (
        sales[sales["_is_matched"].isna()]
        .drop(columns=["match_idx", "_is_matched"])
        .copy()
    )
    print(
        f"3. Removed cancellations ({len(cancels):,}) + "
        f"matched mirror orders ({matched_orders:,}):"
        f" -> {len(df):>10,}"
    )

    # 4. Remove zero/negative Quantity and zero/negative Price
    before = len(df)
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    print(
        f"4. Dropped Quantity <= 0 or Price <= 0:   -{before - len(df):>9,} "
        f"-> {len(df):>10,}"
    )

    # 5. Remove non-product service/fee StockCodes
    before = len(df)
    df = df[~df["StockCode"].isin(NON_PRODUCT_CODES)].copy()
    print(
        f"5. Dropped non-product service codes:     -{before - len(df):>9,} "
        f"-> {len(df):>10,}"
    )

    # 6. Compute transaction revenue
    df["TotalPrice"] = (df["Quantity"] * df["Price"]).round(2)

    # Automated data quality assertions
    assert df["Customer ID"].isna().sum() == 0, "Null Customer IDs remain!"
    assert (df["Quantity"] > 0).all(), "Non-positive Quantity found!"
    assert (df["Price"] > 0).all(), "Non-positive Price found!"
    assert (df["TotalPrice"] > 0).all(), "Non-positive TotalPrice found!"
    assert not df["Invoice"].str.startswith("C").any(), "Cancelled invoices remain!"

    retained_pct = len(df) / start_rows * 100
    print("-" * 65)
    print(
        f"CLEANED TRANSACTIONS READY: {len(df):,} rows "
        f"({retained_pct:.2f}% of raw data retained)"
    )
    return df


def build_rfm_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned transactions into customer-level RFM features."""
    snapshot_date = clean_df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        clean_df.groupby("Customer ID")
        .agg(
            Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
            Frequency=("Invoice", "nunique"),
            Monetary=("TotalPrice", "sum"),
            TotalItems=("Quantity", "sum"),
            UniqueProducts=("StockCode", "nunique"),
            Country=("Country", lambda x: x.mode().iloc[0]),
        )
        .reset_index()
    )

    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm["AvgOrderValue"] = (rfm["Monetary"] / rfm["Frequency"]).round(2)

    # Automated RFM assertions
    assert rfm["Customer ID"].is_unique, "Duplicate Customer IDs in RFM table!"
    assert rfm[["Recency", "Frequency", "Monetary"]].isna().sum().sum() == 0
    assert (rfm["Recency"] >= 1).all(), "Recency must be >= 1 day!"
    assert (rfm["Frequency"] >= 1).all(), "Frequency must be >= 1!"
    assert (rfm["Monetary"] > 0).all(), "Monetary must be > 0!"

    print("\n" + "=" * 65)
    print("PHASE 3: RFM FEATURE ENGINEERING SUMMARY")
    print("=" * 65)
    print(f"Snapshot Date:      {snapshot_date}")
    print(f"Unique Customers:   {len(rfm):,}")
    print("\nRFM Summary Statistics (Check Skew & Outliers for Phase 4):")
    stats = rfm[["Recency", "Frequency", "Monetary", "AvgOrderValue"]].describe(
        percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]
    ).round(2)
    print(stats.to_string())
    print("\nSample RFM Rows (First 5):")
    print(rfm.head(5).to_string(index=False))

    return rfm


def run_pipeline() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data()
    clean_df = clean_transactions(raw_df)
    rfm_df = build_rfm_features(clean_df)

    clean_df.to_csv(CLEANED_TX_PATH, index=False)
    rfm_df.to_csv(RFM_FEATURES_PATH, index=False)

    print("\n" + "=" * 65)
    print(f"Saved cleaned transactions -> {CLEANED_TX_PATH}")
    print(f"Saved RFM features         -> {RFM_FEATURES_PATH}")
    print("PHASE 3 COMPLETE.")
    print("=" * 65)


if __name__ == "__main__":
    run_pipeline()