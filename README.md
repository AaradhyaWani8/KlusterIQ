# KlusterIQ — Customer Segmentation & Retention Engine

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Clustering%20%7C%20PCA-orange?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)

> **Intern ID:** CIS1079

> > **Live Interactive Dashboard:** [KlusterIQ Live App](https://klusteriq.streamlit.app/)

**KlusterIQ** is an end-to-end unsupervised machine learning pipeline and interactive retention engine built on **1,067,371 real retail transactions** (UCI Online Retail II, 2009–2011). It segments **5,834 customers** into four stable, revenue-attributed behavioral tiers and maps each segment to an actionable marketing playbook.

---

## Executive Summary & Key Findings

* **Extreme Revenue Concentration:** Just **20.28% of customers (`Champions`, 1,183 buyers)** generate **73.48% of total revenue** (median £4,861.72 spend, 13 orders, 16-day recency).
* **High-Value Churn Leak:** **24.89% of customers (`At-Risk`, 1,452 buyers)** account for **16.55% of revenue** (median £1,443.45 spend, 4 orders) but have been inactive for a median of **183 days**—representing the highest-ROI win-back opportunity.
* **Wasted Ad-Spend Identification:** **33.53% of the customer base (`Hibernating / Lost`, 1,956 buyers)** ordered once, lapsed for **401+ days**, and contribute only **3.72% of revenue**—candidates for paid-retargeting suppression.
* **Verified Cluster Stability:** Achieved **0.9964 mean Adjusted Rand Index (ARI)** across 10 random initializations and **0.9891 mean ARI** across five 80% random subsamples.

---

## Segment Profiles & Retention Playbook

| Segment | Customers | Customer Share | Revenue Share | Median Recency | Median Frequency | Median Monetary | Recommended Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Champions** | 1,183 | 20.28% | **73.48%** | 16 days | 13 | £4,861.72 | VIP perks, early access, dedicated support (avoid over-discounting) |
| **At-Risk** | 1,452 | 24.89% | **16.55%** | 183 days | 4 | £1,443.45 | Time-bound personalized win-back offers within 30–60 days |
| **Potential Loyalists** | 1,243 | 21.31% | **6.25%** | 24 days | 3 | £708.26 | Cross-sell bundles, free-shipping thresholds, tiered loyalty nudges |
| **Hibernating / Lost** | 1,956 | 33.53% | **3.72%** | 401 days | 1 | £269.79 | Low-cost automated email only; suppress from paid retargeting |

![Customer Share vs Revenue Share](reports/figures/06_segment_revenue_vs_customers.png)

---

## Engineering & Modeling Methodology

### 1. Data Quality Audit & Mirror-Cancellation Neutralization
* Audited **1,067,371** rows across both Excel sheets (`Year 2009-2010` and `Year 2010-2011`).
* Removed **34,335** exact duplicates, **235,151** guest/null `Customer ID` rows, **68** non-positive quantity/price anomalies, and **2,391** explicit non-product service/accounting codes (`POST`, `M`, `BANK CHARGES`, `AMAZONFEE`) while preserving genuine letter-only product SKUs (`DCGSSGIRL`, `DCGSSBOY`).
* Implemented a vectorized 1-to-1 `(Customer ID, StockCode, Quantity)` cancellation matcher that neutralized **7,067 matched mirror orders** alongside **18,390** cancellations—preventing cancelled mega-orders (such as the infamous `±80,995`-unit order on `Customer ID 12346`) from inflating VIP spend.
* Retained **769,969 verified transactions (72.14%)** across **5,834 unique customers**.

### 2. Skew Compression & Feature Scaling
* Retained high-value B2B wholesalers rather than clipping/deleting outliers (top 1% of buyers drive **30.98%** of revenue).
* Applied `log1p` transformation + `StandardScaler`, reducing **Monetary skewness from `26.64` → `0.26`** and **Frequency skewness from `12.02` → `1.01`** ($\mu = 0.0, \sigma = 1.0$).

### 3. Algorithm Benchmarking & PCA Validation
Benchmarked K-Means ($k=2\text{–}10$), Hierarchical Ward, and DBSCAN (`eps` sweep) on the same scaled RFM matrix:

| Algorithm | Clusters | Noise % | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **K-Means ($k=4$)** | **4** | **0.00%** | **0.3650** | **0.9328** | **5,026.24** |
| Hierarchical Ward ($k=4$) | 4 | 0.00% | 0.3117 | 1.0551 | 4,029.66 |
| DBSCAN (`eps=0.4`) | 2 | 3.77% | 0.2828 | 0.9980 | 2,899.51 |

* **PCA Projection:** PC1 (`76.36%`, Customer Value/Engagement) and PC2 (`18.80%`, Recency/Lapse) capture **95.16% of total variance** in 2D.

![PCA 2D and 3D Clusters](reports/figures/04_pca_clusters_2d_3d.png)

---

## Project Architecture

```text
KlusterIQ/
├── app.py                              # Streamlit dashboard (Executive Overview + Live Single/Batch Scorer)
├── requirements.txt                    # Python dependencies
├── src/
│   ├── config.py                       # Centralized paths & constants
│   ├── data_audit.py                   # Phase 2: Schema, null, duplicate & anomaly audit
│   ├── preprocessing.py                # Phase 3: Cleaning funnel, mirror-cancellation matching & RFM engineering
│   ├── eda_and_scaling.py              # Phase 4: Skew/Pareto EDA, log1p + StandardScaler
│   ├── clustering.py                   # Phase 5: K-Means sweep, Ward/DBSCAN benchmark & PCA
│   └── profiling_and_validation.py     # Phase 6: Revenue attribution, deterministic naming & ARI stability
├── models/                             # Persisted scaler, K-Means, PCA (.joblib) & segment_map.json
└── reports/
    ├── cluster_profile_summary.csv     # Segment-level aggregated metrics
    └── figures/                        # 7 publication-ready diagnostic & business charts