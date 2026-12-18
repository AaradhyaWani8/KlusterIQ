import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")  # Save figures cleanly without blocking the terminal
import matplotlib.pyplot as plt

from src.config import RAW_DATA_PATH

PROJECT_ROOT = RAW_DATA_PATH.parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RFM_FEATURES_PATH = PROCESSED_DIR / "rfm_features.csv"
RFM_SCALED_PATH = PROCESSED_DIR / "rfm_scaled.csv"
SCALER_PATH = MODELS_DIR / "rfm_scaler.joblib"

RFM_COLS = ["Recency", "Frequency", "Monetary"]


def run_eda(rfm: pd.DataFrame) -> None:
    """Print Phase 4 statistical EDA: skew, IQR outliers, correlations, geography."""
    print("\n" + "=" * 65)
    print("PHASE 4: EXPLORATORY DATA ANALYSIS (RFM)")
    print("=" * 65)

    # 1. Skewness & Kurtosis (Raw)
    print("\n1. RAW SKEWNESS & KURTOSIS:")
    skew_df = pd.DataFrame(
        {
            "Skewness": rfm[RFM_COLS].skew().round(2),
            "Kurtosis": rfm[RFM_COLS].kurtosis().round(2),
            "Median": rfm[RFM_COLS].median().round(2),
            "Mean": rfm[RFM_COLS].mean().round(2),
        }
    )
    print(skew_df.to_string())

    # 2. Outlier Audit (IQR Rule)
    print("\n2. OUTLIER AUDIT (1.5x IQR RULE — RETAINED VIA LOG TRANSFORM):")
    for col in RFM_COLS:
        q1, q3 = rfm[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        upper = q3 + 1.5 * iqr
        n_out = int((rfm[col] > upper).sum())
        pct_out = n_out / len(rfm) * 100
        print(
            f"  - {col:<10}: Upper fence = {upper:>9.2f} | "
            f"Outliers = {n_out:>4,} ({pct_out:.2f}%)"
        )

    # 3. Revenue Concentration (Pareto Check)
    rfm_sorted = rfm.sort_values("Monetary", ascending=False)
    top_20_n = int(len(rfm) * 0.20)
    top_20_rev_share = (
        rfm_sorted.head(top_20_n)["Monetary"].sum() / rfm["Monetary"].sum() * 100
    )
    top_1_n = max(1, int(len(rfm) * 0.01))
    top_1_rev_share = (
        rfm_sorted.head(top_1_n)["Monetary"].sum() / rfm["Monetary"].sum() * 100
    )
    print("\n3. REVENUE CONCENTRATION (PARETO CHECK):")
    print(f"  - Top 20% customers ({top_20_n:,}) generate: {top_20_rev_share:.2f}% of revenue")
    print(f"  - Top  1% customers ({top_1_n:,})   generate: {top_1_rev_share:.2f}% of revenue")

    # 4. Top 5 Countries by Customer Count & Revenue
    print("\n4. TOP 5 COUNTRIES BY CUSTOMER COUNT:")
    country_summary = (
        rfm.groupby("Country")
        .agg(Customers=("Customer ID", "count"), Revenue=("Monetary", "sum"))
        .sort_values("Customers", ascending=False)
        .head(5)
    )
    country_summary["CustPct"] = (
        country_summary["Customers"] / len(rfm) * 100
    ).round(2)
    country_summary["RevPct"] = (
        country_summary["Revenue"] / rfm["Monetary"].sum() * 100
    ).round(2)
    country_summary["Revenue"] = country_summary["Revenue"].round(2)
    print(country_summary.to_string())

    # 5. Raw Correlation Matrix
    print("\n5. RAW RFM CORRELATION MATRIX:")
    print(rfm[RFM_COLS].corr().round(3).to_string())


def transform_and_scale(rfm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Apply log1p transform and StandardScaler to RFM features."""
    rfm_log = np.log1p(rfm[RFM_COLS]).copy()

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(rfm_log)
    rfm_scaled = pd.DataFrame(scaled_values, columns=RFM_COLS)
    rfm_scaled.insert(0, "Customer ID", rfm["Customer ID"].values)

    # Automated preprocessing assertions
    assert rfm_scaled[RFM_COLS].isna().sum().sum() == 0, "NaNs found after scaling!"
    assert np.allclose(rfm_scaled[RFM_COLS].mean(), 0.0, atol=1e-6), "Means not ~0!"
    assert np.allclose(rfm_scaled[RFM_COLS].std(ddof=0), 1.0, atol=1e-6), "Stds not ~1!"

    print("\n" + "=" * 65)
    print("PHASE 4: LOG1P + STANDARDSCALER VERIFICATION")
    print("=" * 65)
    comparison = pd.DataFrame(
        {
            "Raw_Skew": rfm[RFM_COLS].skew().round(2),
            "Log1p_Skew": rfm_log.skew().round(2),
            "Scaled_Mean": rfm_scaled[RFM_COLS].mean().round(4),
            "Scaled_Std": rfm_scaled[RFM_COLS].std(ddof=0).round(4),
        }
    )
    print(comparison.to_string())

    print("\nLOG-TRANSFORMED RFM CORRELATION MATRIX:")
    print(rfm_log.corr().round(3).to_string())

    return rfm_log, rfm_scaled, scaler


def save_eda_plots(rfm: pd.DataFrame, rfm_log: pd.DataFrame, rfm_scaled: pd.DataFrame) -> None:
    """Generate and save EDA & scaling visual charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Plot 1: Raw vs. Log1p+Scaled Distributions (2x3 Grid)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    for i, col in enumerate(RFM_COLS):
        # Top row: Raw
        sns.histplot(rfm[col], bins=40, kde=True, ax=axes[0, i], color=colors[i])
        axes[0, i].set_title(f"Raw {col} (Skew = {rfm[col].skew():.2f})", fontsize=11)
        axes[0, i].set_xlabel(col)

        # Bottom row: Log1p + Scaled
        sns.histplot(rfm_scaled[col], bins=40, kde=True, ax=axes[1, i], color=colors[i])
        axes[1, i].set_title(
            f"Log1p + Scaled {col} (Skew = {rfm_scaled[col].skew():.2f})", fontsize=11
        )
        axes[1, i].set_xlabel(f"{col} (z-score)")

    fig.suptitle("KlusterIQ: RFM Distributions Before vs. After Log1p + Scaling", fontsize=14, y=1.02)
    plt.tight_layout()
    fig1_path = FIGURES_DIR / "01_rfm_raw_vs_log_distributions.png"
    plt.savefig(fig1_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Scaled Boxplots + Log-RFM Correlation Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(data=rfm_scaled[RFM_COLS], ax=axes[0], palette=colors)
    axes[0].set_title("Scaled RFM Spread & Outliers (Post-Log1p)", fontsize=12)
    axes[0].set_ylabel("Standardized Value (z-score)")

    sns.heatmap(
        rfm_log.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=axes[1],
        square=True,
    )
    axes[1].set_title("Log-RFM Feature Correlation Heatmap", fontsize=12)

    plt.tight_layout()
    fig2_path = FIGURES_DIR / "02_rfm_boxplots_and_correlation.png"
    plt.savefig(fig2_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved figure -> {fig1_path}")
    print(f"Saved figure -> {fig2_path}")


def run_phase4() -> None:
    if not RFM_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"RFM table not found at {RFM_FEATURES_PATH}. Run Phase 3 first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rfm = pd.read_csv(RFM_FEATURES_PATH)

    run_eda(rfm)
    rfm_log, rfm_scaled, scaler = transform_and_scale(rfm)
    save_eda_plots(rfm, rfm_log, rfm_scaled)

    rfm_scaled.to_csv(RFM_SCALED_PATH, index=False)
    joblib.dump(scaler, SCALER_PATH)

    print("\n" + "=" * 65)
    print(f"Saved scaled RFM data -> {RFM_SCALED_PATH}")
    print(f"Saved fitted scaler   -> {SCALER_PATH}")
    print("PHASE 4 COMPLETE.")
    print("=" * 65)


if __name__ == "__main__":
    run_phase4()