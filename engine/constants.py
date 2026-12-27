"""Shared constants, source metadata, and Brazil geographic mappings."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RAW_ZIP_PATH = RAW_DIR / "olist_brazilian_ecommerce.zip"
RAW_MANIFEST_PATH = RAW_DIR / "download_manifest.json"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "model.joblib"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.json"

MANIFEST_PATH = DERIVED_DIR / "manifest.json"
EDA_SUMMARY_PATH = DERIVED_DIR / "eda_summary.json"
EVALUATION_PATH = DERIVED_DIR / "evaluation.json"
DAILY_ROUTE_BINS_PATH = DERIVED_DIR / "daily_route_bins.json"
STATUS_DAILY_PATH = DERIVED_DIR / "status_daily.json"
TIMELINE_SUMMARY_PATH = DERIVED_DIR / "timeline_summary.json"
ROUTE_SUMMARY_PATH = DERIVED_DIR / "route_summary.json"

SOURCE_NAME = "Olist Brazilian E-Commerce Public Dataset (v2)"
SOURCE_URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
SOURCE_PAGE_URL = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
SOURCE_LICENSE = "CC BY-NC-SA 4.0 (Non-Commercial, Attribution, ShareAlike)"
SOURCE_ATTRIBUTION = (
    "Olist & André Sionek (2018), Brazilian E-Commerce Public Dataset by Olist (v2), Kaggle. "
    "Licensed under CC BY-NC-SA 4.0. Only compact aggregated derived evidence is distributed."
)

REQUIRED_CSV_FILES = (
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
)

OPTIONAL_CSV_FILES = ("olist_order_reviews_dataset.csv",)

# Brazilian IBGE 5 macro-regions mapped from 2-letter UF state codes
STATE_TO_REGION: dict[str, str] = {
    # North (N)
    "AC": "N",
    "AP": "N",
    "AM": "N",
    "PA": "N",
    "RO": "N",
    "RR": "N",
    "TO": "N",
    # Northeast (NE)
    "AL": "NE",
    "BA": "NE",
    "CE": "NE",
    "MA": "NE",
    "PB": "NE",
    "PE": "NE",
    "PI": "NE",
    "RN": "NE",
    "SE": "NE",
    # Center-West (CW)
    "DF": "CW",
    "GO": "CW",
    "MT": "CW",
    "MS": "CW",
    # Southeast (SE)
    "ES": "SE",
    "MG": "SE",
    "RJ": "SE",
    "SP": "SE",
    # South (S)
    "PR": "S",
    "RS": "S",
    "SC": "S",
}

REGION_LABELS: dict[str, str] = {
    "N": "North",
    "NE": "Northeast",
    "CW": "Center-West",
    "SE": "Southeast",
    "S": "South",
    "UNK": "Unknown",
}

# Fixed number of equal-width probability bins used for compact offline aggregation
NUM_PROB_BINS = 1000

# Maturity buffer in calendar days past promised date to avoid right-censoring
# Fast deliveries finish before promised date; late deliveries can take weeks.
MATURITY_BUFFER_DAYS = 28

# Minimum temporal slice counts / seeds
RANDOM_SEED = 42

# Review simulation economics / assumptions (transparently documented)
DEFAULT_REVIEW_CAPACITY_PCT = 15
DEFAULT_CATCH_EFFECTIVENESS = 0.35  # illustrative assumption noted clearly in docs & note

# Temporal split fractions over eligible matured orders ordered by handoff calendar date
TRAIN_FRACTION = 0.60
VAL_FRACTION = 0.20
# TEST_FRACTION = 0.20 (remainder)

# Core route groups kept explicitly for filtering; smaller pairs grouped into "Other"
# Determined dynamically in artifacts.py by volume while always keeping major corridors.
MAJOR_CORRIDOR_MIN_TEST_ORDERS = 200
