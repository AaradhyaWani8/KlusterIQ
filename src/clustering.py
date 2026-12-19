import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

matplotlib.use("Agg")  # Save figures cleanly without blocking the terminal
import matplotlib.pyplot as plt

from src.config import RAW_DATA_PATH

PROJECT_ROOT = RAW_DATA_PATH.parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RFM_FEATURES_PATH = PROCESSED_DIR / "rfm_features.csv"
RFM_SCALED_PATH = PROCESSED_DIR / "rfm_scaled.csv"
RFM_CLUSTERED_PATH = PROCESSED_DIR / "rfm_clustered.csv"

KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
PCA_MODEL_PATH = MODELS_DIR / "pca_model.joblib"

RFM_COLS = ["Recency", "Frequency", "Monetary"]
RANDOM_STATE = 42
FINAL_K = 4  # Standard 4-tier RFM segmentation (verified against k=2..10 metrics)


def evaluate_kmeans_range(X: np.ndarray, k_range=range(2, 11)) -> pd.DataFrame:
    """Run K-Means across a range of k and log internal validation metrics."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        rows.append(
            {
                "k": k,
                "Inertia": round(km.inertia_, 2),
                "Silhouette": round(silhouette_score(X, labels), 4),
                "Davies_Bouldin": round(davies_bouldin_score(X, labels), 4),
                "Calinski_Harabasz": round(calinski_harabasz_score(X, labels), 2),
            }
        )

    results_df = pd.DataFrame(rows)
    print("\n" + "=" * 65)
    print("PHASE 5: K-MEANS HYPERPARAMETER SWEEP (k = 2 to 10)")
    print("=" * 65)
    print(results_df.to_string(index=False))
    return results_df


def compare_algorithms(X: np.ndarray, k: int = FINAL_K) -> dict:
    """Compare K-Means, Hierarchical (Ward), and DBSCAN on the same scaled data."""
    print("\n" + "=" * 65)
    print(f"PHASE 5: ALGORITHM COMPARISON (k = {k} vs. DBSCAN)")
    print("=" * 65)

    # 1. K-Means
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    km_labels = km.fit_predict(X)

    # 2. Hierarchical (Ward linkage)
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward")
    hc_labels = hc.fit_predict(X)

    # 3. DBSCAN (lightweight eps sweep to find best non-trivial clustering)
    best_db = {"eps": None, "labels": None, "sil": -1.0, "n_clusters": 0, "noise_pct": 100.0}
    for eps in [0.3, 0.4, 0.5, 0.6, 0.7]:
        db = DBSCAN(eps=eps, min_samples=15)
        labels = db.fit_predict(X)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_pct = (labels == -1).mean() * 100
        if n_clusters >= 2:
            mask = labels != -1
            sil = silhouette_score(X[mask], labels[mask]) if mask.sum() > n_clusters else -1.0
            if sil > best_db["sil"]:
                best_db = {
                    "eps": eps,
                    "labels": labels,
                    "sil": sil,
                    "n_clusters": n_clusters,
                    "noise_pct": noise_pct,
                }

    # If DBSCAN never found >= 2 clusters, fall back to eps=0.5 for reporting
    if best_db["labels"] is None:
        db = DBSCAN(eps=0.5, min_samples=15)
        labels = db.fit_predict(X)
        best_db = {
            "eps": 0.5,
            "labels": labels,
            "sil": np.nan,
            "n_clusters": len(set(labels)) - (1 if -1 in labels else 0),
            "noise_pct": (labels == -1).mean() * 100,
        }

    # Compute comparison table
    db_labels = best_db["labels"]
    db_mask = db_labels != -1
    if best_db["n_clusters"] >= 2 and db_mask.sum() > best_db["n_clusters"]:
        db_sil = round(silhouette_score(X[db_mask], db_labels[db_mask]), 4)
        db_dbi = round(davies_bouldin_score(X[db_mask], db_labels[db_mask]), 4)
        db_chi = round(calinski_harabasz_score(X[db_mask], db_labels[db_mask]), 2)
    else:
        db_sil, db_dbi, db_chi = np.nan, np.nan, np.nan

    comp_df = pd.DataFrame(
        [
            {
                "Algorithm": f"K-Means (k={k})",
                "Clusters": k,
                "Noise_%": 0.0,
                "Silhouette": round(silhouette_score(X, km_labels), 4),
                "Davies_Bouldin": round(davies_bouldin_score(X, km_labels), 4),
                "Calinski_Harabasz": round(calinski_harabasz_score(X, km_labels), 2),
            },
            {
                "Algorithm": f"Hierarchical Ward (k={k})",
                "Clusters": k,
                "Noise_%": 0.0,
                "Silhouette": round(silhouette_score(X, hc_labels), 4),
                "Davies_Bouldin": round(davies_bouldin_score(X, hc_labels), 4),
                "Calinski_Harabasz": round(calinski_harabasz_score(X, hc_labels), 2),
            },
            {
                "Algorithm": f"DBSCAN (eps={best_db['eps']})",
                "Clusters": best_db["n_clusters"],
                "Noise_%": round(best_db["noise_pct"], 2),
                "Silhouette": db_sil,
                "Davies_Bouldin": db_dbi,
                "Calinski_Harabasz": db_chi,
            },
        ]
    )
    print(comp_df.to_string(index=False))

    # Print cluster size breakdown for K-Means
    print(f"\nK-Means (k={k}) Cluster Size Distribution:")
    counts = pd.Series(km_labels).value_counts().sort_index()
    for cid, cnt in counts.items():
        print(f"  - Cluster {cid}: {cnt:>5,} customers ({cnt / len(X) * 100:.2f}%)")

    return {
        "kmeans_model": km,
        "kmeans_labels": km_labels,
        "hc_labels": hc_labels,
        "dbscan_labels": db_labels,
        "dbscan_eps": best_db["eps"],
    }


def run_pca(X: np.ndarray) -> tuple[PCA, np.ndarray]:
    """Fit 3-component PCA to inspect variance explained and enable 2D/3D plots."""
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)

    print("\n" + "=" * 65)
    print("PHASE 5: PCA VARIANCE EXPLAINED & LOADINGS")
    print("=" * 65)
    var_ratio = pca.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)
    for i in range(3):
        print(
            f"  - PC{i + 1}: {var_ratio[i] * 100:>5.2f}% variance "
            f"(Cumulative: {cum_var[i] * 100:>6.2f}%)"
        )

    loadings = pd.DataFrame(
        pca.components_.T,
        index=RFM_COLS,
        columns=["PC1", "PC2", "PC3"],
    ).round(3)
    print("\nPCA Feature Loadings:")
    print(loadings.to_string())

    return pca, X_pca


def save_clustering_plots(
    k_results: pd.DataFrame,
    pca: PCA,
    X_pca: np.ndarray,
    models_out: dict,
) -> None:
    """Save Elbow/Silhouette, 2D+3D PCA clusters, and 3-algorithm comparison plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Plot 1: Elbow Method (Inertia) & Silhouette Score
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(k_results["k"], k_results["Inertia"], marker="o", linewidth=2, color="#4C72B0")
    axes[0].axvline(FINAL_K, color="#C44E52", linestyle="--", label=f"Selected k={FINAL_K}")
    axes[0].set_title("K-Means Elbow Curve (Inertia)", fontsize=12)
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Within-Cluster SSE (Inertia)")
    axes[0].legend()

    axes[1].plot(k_results["k"], k_results["Silhouette"], marker="o", linewidth=2, color="#55A868")
    axes[1].axvline(FINAL_K, color="#C44E52", linestyle="--", label=f"Selected k={FINAL_K}")
    axes[1].set_title("K-Means Silhouette Score by k", fontsize=12)
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score (Higher is Better)")
    axes[1].legend()

    fig.suptitle("KlusterIQ: Selecting Optimal k for K-Means", fontsize=14, y=1.02)
    plt.tight_layout()
    p1 = FIGURES_DIR / "03_kmeans_elbow_silhouette.png"
    plt.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: 2D & 3D PCA Projection of Final K-Means Clusters
    km_labels = models_out["kmeans_labels"]
    centroids_pca = pca.transform(models_out["kmeans_model"].cluster_centers_)
    palette = sns.color_palette("Set2", n_colors=FINAL_K)

    fig = plt.figure(figsize=(14, 6))

    # 2D Subplot
    ax1 = fig.add_subplot(1, 2, 1)
    for cid in range(FINAL_K):
        mask = km_labels == cid
        ax1.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=18,
            alpha=0.65,
            color=palette[cid],
            label=f"Cluster {cid}",
        )
    ax1.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        s=180,
        c="black",
        marker="X",
        label="Centroids",
    )
    ax1.set_title(
        f"2D PCA Projection ({(pca.explained_variance_ratio_[:2].sum() * 100):.1f}% Variance)",
        fontsize=12,
    )
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax1.legend()

    # 3D Subplot
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    for cid in range(FINAL_K):
        mask = km_labels == cid
        ax2.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            X_pca[mask, 2],
            s=14,
            alpha=0.55,
            color=palette[cid],
            label=f"Cluster {cid}",
        )
    ax2.set_title("3D PCA Projection (100% Variance)", fontsize=12)
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_zlabel("PC3")

    fig.suptitle(f"KlusterIQ: K-Means Customer Segments (k={FINAL_K})", fontsize=14, y=1.01)
    plt.tight_layout()
    p2 = FIGURES_DIR / "04_pca_clusters_2d_3d.png"
    plt.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Side-by-Side 2D PCA Comparison (K-Means vs. Hierarchical vs. DBSCAN)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    algo_views = [
        (f"K-Means (k={FINAL_K})", models_out["kmeans_labels"]),
        (f"Hierarchical Ward (k={FINAL_K})", models_out["hc_labels"]),
        (f"DBSCAN (eps={models_out['dbscan_eps']})", models_out["dbscan_labels"]),
    ]

    for ax, (title, labels) in zip(axes, algo_views):
        unique_lbls = sorted(set(labels))
        for lbl in unique_lbls:
            mask = labels == lbl
            if lbl == -1:
                ax.scatter(
                    X_pca[mask, 0],
                    X_pca[mask, 1],
                    s=12,
                    alpha=0.4,
                    color="lightgrey",
                    label="Noise (-1)",
                )
            else:
                ax.scatter(
                    X_pca[mask, 0],
                    X_pca[mask, 1],
                    s=15,
                    alpha=0.65,
                    label=f"C{lbl}",
                )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8, markerscale=1.4)

    fig.suptitle("KlusterIQ: Clustering Algorithm Comparison in 2D PCA Space", fontsize=14, y=1.02)
    plt.tight_layout()
    p3 = FIGURES_DIR / "05_model_comparison_pca.png"
    plt.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved figure -> {p1}")
    print(f"Saved figure -> {p2}")
    print(f"Saved figure -> {p3}")


def run_phase5() -> None:
    if not RFM_SCALED_PATH.exists() or not RFM_FEATURES_PATH.exists():
        raise FileNotFoundError("Missing RFM files. Run Phases 3 and 4 first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rfm_raw = pd.read_csv(RFM_FEATURES_PATH)
    rfm_scaled = pd.read_csv(RFM_SCALED_PATH)

    # Confirm exact row alignment before merging cluster labels back
    assert (rfm_raw["Customer ID"].values == rfm_scaled["Customer ID"].values).all(), (
        "Customer ID alignment mismatch between raw and scaled RFM tables!"
    )

    X = rfm_scaled[RFM_COLS].values

    k_results = evaluate_kmeans_range(X)
    models_out = compare_algorithms(X, k=FINAL_K)
    pca, X_pca = run_pca(X)
    save_clustering_plots(k_results, pca, X_pca, models_out)

    # Save clustered dataset + fitted models
    rfm_clustered = rfm_raw.copy()
    rfm_clustered["Cluster"] = models_out["kmeans_labels"]
    rfm_clustered["PC1"] = np.round(X_pca[:, 0], 4)
    rfm_clustered["PC2"] = np.round(X_pca[:, 1], 4)
    rfm_clustered["PC3"] = np.round(X_pca[:, 2], 4)

    rfm_clustered.to_csv(RFM_CLUSTERED_PATH, index=False)
    joblib.dump(models_out["kmeans_model"], KMEANS_MODEL_PATH)
    joblib.dump(pca, PCA_MODEL_PATH)

    print("\n" + "=" * 65)
    print(f"Saved clustered RFM data -> {RFM_CLUSTERED_PATH}")
    print(f"Saved K-Means model      -> {KMEANS_MODEL_PATH}")
    print(f"Saved PCA model          -> {PCA_MODEL_PATH}")
    print("PHASE 5 COMPLETE.")
    print("=" * 65)


if __name__ == "__main__":
    run_phase5()