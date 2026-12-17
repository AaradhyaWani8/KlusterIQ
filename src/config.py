from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_retail.csv"
RFM_DATA_PATH = PROCESSED_DATA_DIR / "rfm_features.csv"

# Artifact & reporting paths
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

# Reproducibility
RANDOM_STATE = 42

# Ensure output directories exist
for folder in [PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR]:
  folder.mkdir(parents=True, exist_ok=True)