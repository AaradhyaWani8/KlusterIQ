import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="KlusterIQ | Customer Segmentation & Retention Engine",
    page_icon="📊",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SCALER_PATH = MODELS_DIR / "rfm_scaler.joblib"
KMEANS_PATH = MODELS_DIR / "kmeans_model.joblib"
PCA_PATH = MODELS_DIR / "pca_model.joblib"
SEGMENT_MAP_PATH = MODELS_DIR / "segment_map.json"
PROFILE_PATH = REPORTS_DIR / "cluster_profile_summary.csv"


@st.cache_resource
def load_models():
    scaler = joblib.load(SCALER_PATH)
    kmeans = joblib.load(KMEANS_PATH)
    pca = joblib.load(PCA_PATH)
    with open(SEGMENT_MAP_PATH, "r", encoding="utf-8") as f:
        segment_map = json.load(f)
    return scaler, kmeans, pca, segment_map


@st.cache_data
def load_profile_summary():
    return pd.read_csv(PROFILE_PATH)


def predict_rfm(df_rfm: pd.DataFrame, scaler, kmeans, pca, segment_map) -> pd.DataFrame:
    """Apply exact training-time log1p -> StandardScaler -> K-Means pipeline."""
    X_raw = df_rfm[["Recency", "Frequency", "Monetary"]].astype(float)
    X_log = np.log1p(X_raw)
    X_scaled = scaler.transform(X_log)

    clusters = kmeans.predict(X_scaled)
    coords = pca.transform(X_scaled)

    out = df_rfm.copy()
    out["Cluster"] = clusters
    out["Segment"] = [segment_map[str(c)]["name"] for c in clusters]
    out["Recommended_Action"] = [segment_map[str(c)]["action"] for c in clusters]
    out["Primary_KPI"] = [segment_map[str(c)]["kpi"] for c in clusters]
    out["PC1"] = np.round(coords[:, 0], 3)
    out["PC2"] = np.round(coords[:, 1], 3)
    return out


# Validate artifacts before rendering
missing = [
    p.name
    for p in (SCALER_PATH, KMEANS_PATH, PCA_PATH, SEGMENT_MAP_PATH, PROFILE_PATH)
    if not p.exists()
]
if missing:
    st.error(
        f"Missing required model/report artifacts: {', '.join(missing)}. "
        "Run Phases 4–6 (`eda_and_scaling`, `clustering`, `profiling_and_validation`) first."
    )
    st.stop()

scaler, kmeans, pca, segment_map = load_models()
profile_df = load_profile_summary()

# --- Header ---
st.title("KlusterIQ — Customer Segmentation & Retention Engine")
st.caption(
    "End-to-end RFM behavioral clustering on 1.06M+ retail transactions "
    "(UCI Online Retail II) | K-Means (k=4) | 10-Seed ARI Stability: 0.9964"
)

# --- Top-Line KPI Strip ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers Modeled", f"{int(profile_df['Customers'].sum()):,}")
k2.metric("Champions Revenue Share", "73.48%", "20.28% of user base")
k3.metric("At-Risk Revenue Pool", "16.55%", "1,452 lapsed buyers")
k4.metric("Cluster Stability (ARI)", "0.9964", "0.9891 on 80% subsamples")

st.divider()

tab1, tab2, tab3 = st.tabs(
    [
        "Executive Overview & Playbook",
        "Live Customer Scorer (Single & Batch)",
        "Model Diagnostics & Validation",
    ]
)

# ==============================================================================
# TAB 1: EXECUTIVE OVERVIEW
# ==============================================================================
with tab1:
    st.subheader("Segment Revenue Attribution & Behavioral Profiles")

    display_df = profile_df[
        [
            "Segment",
            "Customers",
            "Cust_Share_%",
            "Rev_Share_%",
            "Recency_Med",
            "Frequency_Med",
            "Monetary_Med",
            "AOV_Med",
        ]
    ].rename(
        columns={
            "Cust_Share_%": "Customer Share (%)",
            "Rev_Share_%": "Revenue Share (%)",
            "Recency_Med": "Median Recency (Days)",
            "Frequency_Med": "Median Orders",
            "Monetary_Med": "Median Spend (£)",
            "AOV_Med": "Median AOV (£)",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    rev_fig = FIGURES_DIR / "06_segment_revenue_vs_customers.png"
    snake_fig = FIGURES_DIR / "07_segment_rfm_snake_plot.png"
    if rev_fig.exists():
        c1.image(str(rev_fig), caption="Customer Share vs. Revenue Share by Segment")
    if snake_fig.exists():
        c2.image(str(snake_fig), caption="Standardized RFM Snake Plot")

    st.subheader("Targeted Retention Playbook")
    for _, row in profile_df.iterrows():
        cid = str(int(row["Cluster"]))
        meta = segment_map[cid]
        with st.expander(
            f"{meta['name']} — {row['Cust_Share_%']:.2f}% of Customers | {row['Rev_Share_%']:.2f}% of Revenue",
            expanded=(meta["name"] in ("Champions", "At-Risk")),
        ):
            st.markdown(f"**Recommended Action:** {meta['action']}")
            st.markdown(f"**Primary KPI:** `{meta['kpi']}`")

# ==============================================================================
# TAB 2: LIVE CUSTOMER SCORER (SINGLE + BATCH)
# ==============================================================================
with tab2:
    st.subheader("Real-Time Inference (Single Customer)")
    st.write(
        "Enter a customer's RFM metrics to classify them through the exact "
        "`log1p` → `StandardScaler` → `K-Means (k=4)` production pipeline."
    )

    col_r, col_f, col_m = st.columns(3)
    recency = col_r.number_input("Recency (days since last purchase)", min_value=1, max_value=1000, value=20)
    frequency = col_f.number_input("Frequency (total unique orders)", min_value=1, max_value=500, value=8)
    monetary = col_m.number_input("Monetary (total spend in £)", min_value=1.0, max_value=1_000_000.0, value=2500.0, step=50.0)

    if st.button("Classify Customer", type="primary"):
        single_df = pd.DataFrame(
            [{"Recency": recency, "Frequency": frequency, "Monetary": monetary}]
        )
        res = predict_rfm(single_df, scaler, kmeans, pca, segment_map).iloc[0]

        st.success(f"**Predicted Segment:** {res['Segment']} (Cluster {res['Cluster']})")
        m1, m2, m3 = st.columns(3)
        m1.metric("Implied AOV", f"£{monetary / frequency:,.2f}")
        m2.metric("PCA Axis 1 (Value/Engagement)", f"{res['PC1']:.3f}")
        m3.metric("PCA Axis 2 (Recency/Lapse)", f"{res['PC2']:.3f}")

        st.info(f"**Recommended Action:** {res['Recommended_Action']}")
        st.caption(f"Primary KPI to track: {res['Primary_KPI']}")

    st.divider()
    st.subheader("Batch Scoring (CSV Upload)")
    st.write("Upload a CSV with columns `Recency`, `Frequency`, and `Monetary` (optional: `Customer ID`).")

    sample_csv = pd.DataFrame(
        [
            {"Customer ID": 10001, "Recency": 10, "Frequency": 15, "Monetary": 6200.0},
            {"Customer ID": 10002, "Recency": 210, "Frequency": 4, "Monetary": 1350.0},
            {"Customer ID": 10003, "Recency": 22, "Frequency": 3, "Monetary": 680.0},
            {"Customer ID": 10004, "Recency": 450, "Frequency": 1, "Monetary": 210.0},
        ]
    )
    st.download_button(
        "Download Sample CSV Template",
        data=sample_csv.to_csv(index=False).encode("utf-8"),
        file_name="klusteriq_sample_input.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload customer RFM CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        required_cols = {"Recency", "Frequency", "Monetary"}
        if not required_cols.issubset(batch_df.columns):
            st.error(f"CSV must contain columns: {sorted(required_cols)}")
        elif (batch_df[["Recency", "Frequency", "Monetary"]] <= 0).any().any():
            st.error("Recency, Frequency, and Monetary must all be strictly positive (> 0).")
        else:
            scored = predict_rfm(batch_df, scaler, kmeans, pca, segment_map)
            st.dataframe(scored.head(50), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Segmented Customers CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="klusteriq_segmented_output.csv",
                mime="text/csv",
            )

# ==============================================================================
# TAB 3: MODEL DIAGNOSTICS & VALIDATION
# ==============================================================================
with tab3:
    st.subheader("Why K-Means (k=4) Won")
    st.markdown(
        """
        * **Optimal $k$ Selection:** Swept $k=2\\text{–}10$; $k=4$ achieved a local Silhouette rebound (**0.3650**) and Davies-Bouldin improvement (**0.9328**), balancing statistical separation with actionable 4-tier marketing playbooks.
        * **Algorithm Benchmark:** K-Means (**0.3650** Silhouette, **5026.24** Calinski-Harabasz) outperformed Hierarchical Ward (**0.3117** / **4029.66**) and DBSCAN (`eps=0.4`, 2 clusters, **3.77%** noise, **0.2828**).
        * **Reproducibility & Stability:** Mean Adjusted Rand Index (ARI) of **0.9964** across 10 random seeds and **0.9891** across five 80% random subsamples.
        """
    )

    d1, d2 = st.columns(2)
    f_elbow = FIGURES_DIR / "03_kmeans_elbow_silhouette.png"
    f_pca = FIGURES_DIR / "04_pca_clusters_2d_3d.png"
    f_comp = FIGURES_DIR / "05_model_comparison_pca.png"
    f_dist = FIGURES_DIR / "01_rfm_raw_vs_log_distributions.png"

    if f_elbow.exists():
        d1.image(str(f_elbow), caption="Elbow Curve & Silhouette Score (k=2..10)")
    if f_pca.exists():
        d2.image(str(f_pca), caption="2D & 3D PCA Projections (95.16% Variance in 2D)")

    d3, d4 = st.columns(2)
    if f_comp.exists():
        d3.image(str(f_comp), caption="K-Means vs. Hierarchical Ward vs. DBSCAN")
    if f_dist.exists():
        d4.image(str(f_dist), caption="RFM Distributions Before vs. After log1p + Scaling")