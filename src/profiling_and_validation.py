import json
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples

matplotlib.use("Agg")  # Save figures cleanly without blocking the terminal
import matplotlib.pyplot as plt

from src.config import RAW_DATA_PATH

PROJECT_ROOT = RAW_DATA_PATH.parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RFM_CLUSTERED_PATH = PROCESSED_DIR / "rfm_clustered.csv"
RFM_SCALED_PATH = PROCESSED_DIR / "rfm_scaled.csv"
RFM_SEGMENTED_PATH = PROCESSED_DIR / "rfm_segmented.csv"
SEGMENT_MAP_PATH = MODELS_DIR / "segment_map.json"
PROFILE_SUMMARY_PATH = REPORTS_DIR / "cluster_profile_summary.csv"

RFM_COLS = ["Recency", "Frequency", "Monetary"]
FINAL_K = 4
BASE_SEED = 42

SEGMENT_PLAYBOOK = {
    "Champions": {
        "action": "VIP loyalty perks, early access to new stock, and dedicated account support—never over-discount.",
        "kpi": "Retention Rate & Repeat Purchase Interval",
    },
    "Potential Loyalists": {
        "action": "Cross-sell bundles, free-shipping thresholds, and tiered loyalty nudges to lift order frequency.",
        "kpi": "Repeat Order Rate & Average Order Value (AOV)",
    },
    "At-Risk": {
        "action": "Time-bound win-back campaigns (personalized reminders + targeted incentive) before full churn.",
        "kpi": "Reactivation Rate within 30–60 Days",
    },
    "Hibernating / Lost": {
        "action": "Low-cost automated email reactivation only; suppress from high-spend paid retargeting.",
        "kpi": "Cost-per-Reactivation & Unsubscribe Rate",
    },
}


def assign_segment_names(rfm: pd.DataFrame) -> dict[int, str]:
    """Deterministically map numeric cluster IDs to business names from RFM medians."""
    med = rfm.groupby("Cluster")[RFM_COLS].median()

    # Composite value score: higher Frequency & Monetary, lower Recency
    value_rank = (
        med["Monetary"].rank(ascending=True)
        + med["Frequency"].rank(ascending=True)
        + med["Recency"].rank(ascending=False)
    )

    champions_id = int(value_rank.idxmax())
    lost_id = int(value_rank.idxmin())

    remaining = [cid for cid in med.index if cid not in (champions_id, lost_id)]
    # Between the middle two, lower median Recency = active/promising; higher = lapsed/at-risk
    remaining_sorted = sorted(remaining, key=lambda cid: med.loc[cid, "Recency"])
    loyalists_id = int(remaining_sorted[0])
    at_risk_id = int(remaining_sorted[1])

    mapping = {
        champions_id: "Champions",
        loyalists_id: "Potential Loyalists",
        at_risk_id: "At-Risk",
        lost_id: "Hibernating / Lost",
    }
    assert len(set(mapping.values())) == FINAL_K, "Segment mapping must be 1-to-1!"
    return mapping


def build_cluster_profiles(rfm: pd.DataFrame) -> pd.DataFrame:
    """Compute customer share, revenue share, and median/mean RFM per segment."""
    total_customers = len(rfm)
    total_revenue = rfm["Monetary"].sum()

    profile = (
        rfm.groupby(["Cluster", "Segment"])
        .agg(
            Customers=("Customer ID", "count"),
            Total_Revenue=("Monetary", "sum"),
            Recency_Med=("Recency", "median"),
            Frequency_Med=("Frequency", "median"),
            Monetary_Med=("Monetary", "median"),
            Recency_Mean=("Recency", "mean"),
            Frequency_Mean=("Frequency", "mean"),
            Monetary_Mean=("Monetary", "mean"),
            AOV_Med=("AvgOrderValue", "median"),
        )
        .reset_index()
    )

    profile["Cust_Share_%"] = (profile["Customers"] / total_customers * 100).round(2)
    profile["Rev_Share_%"] = (profile["Total_Revenue"] / total_revenue * 100).round(2)
    profile["Total_Revenue"] = profile["Total_Revenue"].round(2)
    for col in [
        "Recency_Med",
        "Frequency_Med",
        "Monetary_Med",
        "Recency_Mean",
        "Frequency_Mean",
        "Monetary_Mean",
        "AOV_Med",
    ]:
        profile[col] = profile[col].round(2)

    # Order from highest revenue share to lowest
    profile = profile.sort_values("Rev_Share_%", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 75)
    print("PHASE 6: CLUSTER PROFILING & REVENUE ATTRIBUTION")
    print("=" * 75)
    display_cols = [
        "Cluster",
        "Segment",
        "Customers",
        "Cust_Share_%",
        "Rev_Share_%",
        "Recency_Med",
        "Frequency_Med",
        "Monetary_Med",
        "AOV_Med",
    ]
    print(profile[display_cols].to_string(index=False))

    print("\nRECOMMENDED RETENTION PLAYBOOK:")
    for _, row in profile.iterrows():
        seg = row["Segment"]
        info = SEGMENT_PLAYBOOK[seg]
        print(
            f"  - {seg:<20} ({row['Cust_Share_%']:>5.2f}% users | {row['Rev_Share_%']:>5.2f}% rev)\n"
            f"      Action: {info['action']}\n"
            f"      KPI:    {info['kpi']}"
        )

    return profile


def run_stability_validation(X: np.ndarray, base_labels: np.ndarray, seg_map: dict[int, str]) -> None:
    """Validate cluster stability via multi-seed ARI, 80% subsampling, and per-cluster Silhouette."""
    print("\n" + "=" * 75)
    print("PHASE 6: MODEL VALIDATION & STABILITY CHECKS")
    print("=" * 75)

    # 1. Seed Stability (10 random seeds vs. base model)
    seeds = [0, 7, 13, 21, 42, 77, 99, 123, 2024, 2026]
    seed_aris = []
    for s in seeds:
        km = KMeans(n_clusters=FINAL_K, n_init=10, random_state=s)
        labels_s = km.fit_predict(X)
        seed_aris.append(adjusted_rand_score(base_labels, labels_s))

    print(
        f"1. Seed Stability (10 seeds, ARI vs. seed=42): "
        f"Mean = {np.mean(seed_aris):.4f} | Min = {np.min(seed_aris):.4f}"
    )

    # 2. Subsample Stability (5 random 80% draws)
    rng = np.random.default_rng(BASE_SEED)
    sub_aris = []
    n_samples = int(len(X) * 0.80)
    for i in range(5):
        idx = rng.choice(len(X), size=n_samples, replace=False)
        km_sub = KMeans(n_clusters=FINAL_K, n_init=10, random_state=BASE_SEED + i)
        sub_labels = km_sub.fit_predict(X[idx])
        sub_aris.append(adjusted_rand_score(base_labels[idx], sub_labels))

    print(
        f"2. Subsample Stability (5x 80% draws, ARI):    "
        f"Mean = {np.mean(sub_aris):.4f} | Min = {np.min(sub_aris):.4f}"
    )

    # 3. Per-Cluster Silhouette Breakdown
    sil_vals = silhouette_samples(X, base_labels)
    print("\n3. Per-Cluster Silhouette Score:")
    for cid, seg_name in sorted(seg_map.items()):
        c_sil = sil_vals[base_labels == cid]
        neg_pct = (c_sil < 0).mean() * 100
        print(
            f"  - Cluster {cid} ({seg_name:<19}): "
            f"Mean Sil = {c_sil.mean():.4f} | Negative Sil = {neg_pct:.2f}%"
        )


def save_profiling_plots(
    profile: pd.DataFrame,
    rfm_scaled: pd.DataFrame,
    rfm_segmented: pd.DataFrame,
) -> None:
    """Save executive Customer vs. Revenue Share chart and RFM Snake Plot."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Plot 1: Customer Share (%) vs. Revenue Share (%)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(profile))
    width = 0.36

    bars1 = ax.bar(
        x - width / 2,
        profile["Cust_Share_%"],
        width,
        label="Customer Share (%)",
        color="#4C72B0",
    )
    bars2 = ax.bar(
        x + width / 2,
        profile["Rev_Share_%"],
        width,
        label="Revenue Share (%)",
        color="#55A868",
    )

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(profile["Segment"], fontsize=10)
    ax.set_ylabel("Percentage of Total (%)")
    ax.set_ylim(0, max(profile["Rev_Share_%"].max(), profile["Cust_Share_%"].max()) + 12)
    ax.set_title("KlusterIQ: Customer Share vs. Revenue Share by Segment", fontsize=13)
    ax.legend()

    plt.tight_layout()
    p1 = FIGURES_DIR / "06_segment_revenue_vs_customers.png"
    plt.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Normalized RFM Snake Plot
    snake_df = rfm_scaled[RFM_COLS].copy()
    snake_df["Segment"] = rfm_segmented["Segment"].values
    snake_melted = snake_df.melt(
        id_vars="Segment",
        value_vars=RFM_COLS,
        var_name="Metric",
        value_name="Standardized Value (z-score)",
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.lineplot(
        data=snake_melted,
        x="Metric",
        y="Standardized Value (z-score)",
        hue="Segment",
        hue_order=profile["Segment"].tolist(),
        marker="o",
        linewidth=2.5,
        errorbar=None,
        ax=ax,
    )
    ax.axhline(0, color="grey", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_title("KlusterIQ: RFM Snake Plot (Standardized Segment Profiles)", fontsize=13)
    ax.set_ylabel("Mean Standardized Score (z-score)")
    ax.set_xlabel("RFM Dimension")
    ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    p2 = FIGURES_DIR / "07_segment_rfm_snake_plot.png"
    plt.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved figure -> {p1}")
    print(f"Saved figure -> {p2}")


def run_phase6() -> None:
    if not RFM_CLUSTERED_PATH.exists() or not RFM_SCALED_PATH.exists():
        raise FileNotFoundError("Missing clustered or scaled RFM data. Run Phases 4 & 5 first.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    rfm = pd.read_csv(RFM_CLUSTERED_PATH)
    rfm_scaled = pd.read_csv(RFM_SCALED_PATH)
    assert (rfm["Customer ID"].values == rfm_scaled["Customer ID"].values).all(), (
        "Customer ID alignment mismatch!"
    )

    # 1. Assign deterministic business names
    seg_map = assign_segment_names(rfm)
    rfm["Segment"] = rfm["Cluster"].map(seg_map)

    # 2. Profile & strategy
    profile = build_cluster_profiles(rfm)

    # 3. Validation & stability
    X = rfm_scaled[RFM_COLS].values
    run_stability_validation(X, rfm["Cluster"].values, seg_map)

    # 4. Save figures & artifacts
    save_profiling_plots(profile, rfm_scaled, rfm)

    rfm.to_csv(RFM_SEGMENTED_PATH, index=False)
    profile.to_csv(PROFILE_SUMMARY_PATH, index=False)

    # Save segment map + playbook metadata as JSON for Streamlit
    segment_artifact = {
        str(cid): {
            "name": name,
            "action": SEGMENT_PLAYBOOK[name]["action"],
            "kpi": SEGMENT_PLAYBOOK[name]["kpi"],
        }
        for cid, name in seg_map.items()
    }
    with open(SEGMENT_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(segment_artifact, f, indent=2)

    print("\n" + "=" * 75)
    print(f"Saved segmented RFM data  -> {RFM_SEGMENTED_PATH}")
    print(f"Saved profile summary CSV -> {PROFILE_SUMMARY_PATH}")
    print(f"Saved segment map JSON    -> {SEGMENT_MAP_PATH}")
    print("PHASE 6 COMPLETE.")
    print("=" * 75)


if __name__ == "__main__":
    run_phase6()