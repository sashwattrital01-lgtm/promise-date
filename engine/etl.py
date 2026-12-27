"""ETL pipeline: validate, aggregate multi-seller orders to 1 row/order, and label cohorts."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.constants import (
    MATURITY_BUFFER_DAYS,
    RAW_ZIP_PATH,
    REGION_LABELS,
    REQUIRED_CSV_FILES,
    STATE_TO_REGION,
)

TIMESTAMP_COLS = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)

EARTH_RADIUS_KM = 6371.0088


@dataclass
class ETLResult:
    """In-memory order-level modeling table and audit metadata (never persisted raw)."""

    orders: pd.DataFrame
    audit: dict[str, Any]
    snapshot_date: pd.Timestamp
    maturity_cutoff_date: pd.Timestamp


def _read_csv_from_zip(zf: zipfile.ZipFile, name: str, **kwargs: Any) -> pd.DataFrame:
    with zf.open(name) as fh:
        return pd.read_csv(fh, **kwargs)


def _haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized great-circle distance in km (NaN-safe)."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def _build_geo_lookup(geo_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic median lat/lng lookup by zip prefix and fallback by state."""
    g = geo_df.copy()
    # Filter to Brazil bounding box (removes bad geocodes)
    valid = (
        g["geolocation_lat"].between(-34.5, 5.5)
        & g["geolocation_lng"].between(-74.5, -32.0)
        & g["geolocation_zip_code_prefix"].notna()
    )
    g = g.loc[valid].copy()
    zip_geo = (
        g.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(
            lat=("geolocation_lat", "median"),
            lng=("geolocation_lng", "median"),
        )
        .rename(columns={"geolocation_zip_code_prefix": "zip_prefix"})
    )
    state_geo = (
        g.groupby("geolocation_state", as_index=False)
        .agg(
            state_lat=("geolocation_lat", "median"),
            state_lng=("geolocation_lng", "median"),
        )
        .rename(columns={"geolocation_state": "state"})
    )
    return zip_geo, state_geo


def _map_state_to_region(series: pd.Series) -> pd.Series:
    return series.astype(str).str.upper().str.strip().map(STATE_TO_REGION).fillna("UNK")


def build_order_table(
    zip_path: Path = RAW_ZIP_PATH,
    maturity_buffer_days: int = MATURITY_BUFFER_DAYS,
) -> ETLResult:
    """Load Olist CSVs from validated ZIP and produce strictly one row per order."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Raw ZIP not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        present = set(zf.namelist())
        missing = [name for name in REQUIRED_CSV_FILES if name not in present]
        if missing:
            raise ValueError(f"Missing required CSVs in ZIP: {missing}")

        orders_raw = _read_csv_from_zip(zf, "olist_orders_dataset.csv")
        items_raw = _read_csv_from_zip(zf, "olist_order_items_dataset.csv")
        payments_raw = _read_csv_from_zip(zf, "olist_order_payments_dataset.csv")
        customers_raw = _read_csv_from_zip(zf, "olist_customers_dataset.csv")
        sellers_raw = _read_csv_from_zip(zf, "olist_sellers_dataset.csv")
        products_raw = _read_csv_from_zip(zf, "olist_products_dataset.csv")
        geo_raw = _read_csv_from_zip(zf, "olist_geolocation_dataset.csv")
        cat_trans = _read_csv_from_zip(zf, "product_category_name_translation.csv")
        reviews_rows = 0
        if "olist_order_reviews_dataset.csv" in present:
            # Count rows for EDA transparency only; never joined into features!
            with zf.open("olist_order_reviews_dataset.csv") as fh:
                reviews_rows = max(sum(1 for _ in fh) - 1, 0)

    # Validate primary key uniqueness
    if orders_raw["order_id"].isna().any():
        raise ValueError("Null order_id detected in olist_orders_dataset.csv")
    duplicate_order_ids = int(orders_raw["order_id"].duplicated().sum())
    if duplicate_order_ids > 0:
        raise ValueError(f"Duplicate order_id rows in orders table: {duplicate_order_ids}")

    # Parse timestamps (Olist timestamps are local naive Brazil timestamps)
    orders = orders_raw.copy()
    for col in TIMESTAMP_COLS:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

    # Determine snapshot date from latest observed timestamp across the order ledger
    observed_maxes = [
        orders[col].max()
        for col in (
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
        )
        if orders[col].notna().any()
    ]
    snapshot_date = max(observed_maxes).normalize()
    maturity_cutoff_date = snapshot_date - pd.Timedelta(days=maturity_buffer_days)

    # Clean geolocation lookups
    zip_geo, state_geo = _build_geo_lookup(geo_raw)

    # Attach customer state & coordinates (1:1 on customer_id)
    customers = customers_raw[
        ["customer_id", "customer_zip_code_prefix", "customer_state"]
    ].drop_duplicates(subset=["customer_id"])
    customers = customers.merge(
        zip_geo.rename(
            columns={"zip_prefix": "customer_zip_code_prefix", "lat": "cust_lat", "lng": "cust_lng"}
        ),
        on="customer_zip_code_prefix",
        how="left",
    ).merge(
        state_geo.rename(
            columns={
                "state": "customer_state",
                "state_lat": "cust_state_lat",
                "state_lng": "cust_state_lng",
            }
        ),
        on="customer_state",
        how="left",
    )
    customers["cust_geo_missing"] = customers["cust_lat"].isna().astype(int)
    customers["cust_lat"] = customers["cust_lat"].fillna(customers["cust_state_lat"])
    customers["cust_lng"] = customers["cust_lng"].fillna(customers["cust_state_lng"])
    customers["customer_region"] = _map_state_to_region(customers["customer_state"])

    # Attach seller state & coordinates
    sellers = sellers_raw[["seller_id", "seller_zip_code_prefix", "seller_state"]].drop_duplicates(
        subset=["seller_id"]
    )
    sellers = sellers.merge(
        zip_geo.rename(
            columns={"zip_prefix": "seller_zip_code_prefix", "lat": "sell_lat", "lng": "sell_lng"}
        ),
        on="seller_zip_code_prefix",
        how="left",
    ).merge(
        state_geo.rename(
            columns={
                "state": "seller_state",
                "state_lat": "sell_state_lat",
                "state_lng": "sell_state_lng",
            }
        ),
        on="seller_state",
        how="left",
    )
    sellers["sell_geo_missing"] = sellers["sell_lat"].isna().astype(int)
    sellers["sell_lat"] = sellers["sell_lat"].fillna(sellers["sell_state_lat"])
    sellers["sell_lng"] = sellers["sell_lng"].fillna(sellers["sell_state_lng"])
    sellers["seller_region"] = _map_state_to_region(sellers["seller_state"])

    # Product metadata with English category translation (note Olist CSV typo 'lenght')
    products = products_raw[
        [
            "product_id",
            "product_category_name",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
    ].drop_duplicates(subset=["product_id"])
    cat_map = cat_trans.drop_duplicates(subset=["product_category_name"]).set_index(
        "product_category_name"
    )["product_category_name_english"]
    products["category_en"] = (
        products["product_category_name"].map(cat_map).fillna("unknown").astype(str)
    )
    products["product_volume_cm3"] = (
        products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    )
    products["product_max_dim_cm"] = products[
        ["product_length_cm", "product_height_cm", "product_width_cm"]
    ].max(axis=1)
    products["meta_missing"] = (
        products["product_weight_g"].isna()
        | products["product_length_cm"].isna()
        | products["product_height_cm"].isna()
        | products["product_width_cm"].isna()
    ).astype(int)

    # Enrich item rows with product, seller, and customer coords to compute per-item distances
    items = items_raw.copy()
    items["shipping_limit_date"] = pd.to_datetime(items["shipping_limit_date"], errors="coerce")
    items = items.merge(
        products[
            [
                "product_id",
                "category_en",
                "product_weight_g",
                "product_volume_cm3",
                "product_max_dim_cm",
                "meta_missing",
            ]
        ],
        on="product_id",
        how="left",
    ).merge(
        sellers[
            [
                "seller_id",
                "seller_state",
                "seller_region",
                "sell_lat",
                "sell_lng",
                "sell_geo_missing",
            ]
        ],
        on="seller_id",
        how="left",
    )
    order_cust = orders[["order_id", "customer_id"]].merge(
        customers[["customer_id", "customer_state", "cust_lat", "cust_lng"]],
        on="customer_id",
        how="left",
    )
    items = items.merge(
        order_cust[["order_id", "customer_state", "cust_lat", "cust_lng"]],
        on="order_id",
        how="left",
    )
    items["item_haversine_km"] = _haversine_km(
        items["sell_lat"].to_numpy(dtype=float),
        items["sell_lng"].to_numpy(dtype=float),
        items["cust_lat"].to_numpy(dtype=float),
        items["cust_lng"].to_numpy(dtype=float),
    )
    items["item_is_same_state"] = (
        items["seller_state"].notna()
        & items["customer_state"].notna()
        & (items["seller_state"] == items["customer_state"])
    ).astype(int)
    items["item_value"] = items["price"].fillna(0.0) + items["freight_value"].fillna(0.0)

    # Aggregate items to strictly ONE ROW per order
    item_agg = items.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "count"),
        unique_product_count=("product_id", "nunique"),
        unique_seller_count=("seller_id", "nunique"),
        unique_seller_state_count=("seller_state", "nunique"),
        unique_category_count=("category_en", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        max_item_price=("price", "max"),
        total_weight_g=("product_weight_g", "sum"),
        max_item_weight_g=("product_weight_g", "max"),
        total_volume_cm3=("product_volume_cm3", "sum"),
        max_dim_cm=("product_max_dim_cm", "max"),
        missing_product_meta_frac=("meta_missing", "mean"),
        min_shipping_limit_date=("shipping_limit_date", "min"),
        max_shipping_limit_date=("shipping_limit_date", "max"),
        mean_seller_haversine_km=("item_haversine_km", "mean"),
        max_seller_haversine_km=("item_haversine_km", "max"),
        min_seller_haversine_km=("item_haversine_km", "min"),
        any_cross_state_item=("item_is_same_state", lambda s: int((s == 0).any())),
        seller_geo_missing_frac=("sell_geo_missing", "mean"),
    )
    item_agg["is_multi_seller"] = (item_agg["unique_seller_count"] > 1).astype(int)
    item_agg["is_multi_seller_state"] = (item_agg["unique_seller_state_count"] > 1).astype(int)

    # Deterministic primary seller (highest total order value per seller, tie-broken by seller_id)
    seller_order_val = (
        items.groupby(["order_id", "seller_id", "seller_state", "seller_region"], as_index=False)[
            "item_value"
        ]
        .sum()
        .sort_values(["order_id", "item_value", "seller_id"], ascending=[True, False, True])
        .drop_duplicates(subset=["order_id"], keep="first")
        .rename(
            columns={
                "seller_state": "primary_seller_state",
                "seller_region": "primary_seller_region",
            }
        )[["order_id", "primary_seller_state", "primary_seller_region"]]
    )
    # Deterministic primary seller distance (matching highest-value item row)
    primary_item = (
        items.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates(subset=["order_id"], keep="first")
        .rename(
            columns={
                "category_en": "primary_category",
                "item_haversine_km": "primary_haversine_km",
            }
        )[["order_id", "primary_category", "primary_haversine_km"]]
    )

    # Aggregate payments to strictly ONE ROW per order
    pay_agg = payments_raw.groupby("order_id", as_index=False).agg(
        payment_total_value=("payment_value", "sum"),
        payment_count=("payment_sequential", "count"),
        max_installments=("payment_installments", "max"),
    )
    primary_pay = (
        payments_raw.sort_values(
            ["order_id", "payment_value", "payment_sequential"], ascending=[True, False, True]
        )
        .drop_duplicates(subset=["order_id"], keep="first")
        .rename(columns={"payment_type": "primary_payment_type"})[
            ["order_id", "primary_payment_type"]
        ]
    )

    # Merge onto orders spine (left joins guarantee exact 1:1 row preservation)
    df = (
        orders.merge(
            customers[["customer_id", "customer_state", "customer_region", "cust_geo_missing"]],
            on="customer_id",
            how="left",
        )
        .merge(item_agg, on="order_id", how="left")
        .merge(seller_order_val, on="order_id", how="left")
        .merge(primary_item, on="order_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
        .merge(primary_pay, on="order_id", how="left")
    )

    if len(df) != len(orders_raw):
        raise AssertionError(
            f"ETL join violated 1-row-per-order invariant: {len(df)} != {len(orders_raw)}"
        )
    if df["order_id"].nunique() != len(df):
        raise AssertionError("ETL output contains duplicate order_id values")

    # Calendar-day columns (Brazil local naive date; on-time includes ANY time on promised date)
    df["purchase_day"] = df["order_purchase_timestamp"].dt.normalize()
    df["approved_day"] = df["order_approved_at"].dt.normalize()
    df["handoff_day"] = df["order_delivered_carrier_date"].dt.normalize()
    df["promised_day"] = df["order_estimated_delivery_date"].dt.normalize()
    df["delivered_day"] = df["order_delivered_customer_date"].dt.normalize()

    # Core durations (in days or hours)
    df["slack_days"] = (df["promised_day"] - df["handoff_day"]).dt.days
    df["promised_total_days"] = (df["promised_day"] - df["purchase_day"]).dt.days
    df["transit_days"] = (df["delivered_day"] - df["handoff_day"]).dt.days
    df["delay_days"] = (df["delivered_day"] - df["promised_day"]).dt.days
    df["approval_lag_hours"] = (
        df["order_approved_at"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0
    df["handling_lag_hours"] = (
        df["order_delivered_carrier_date"] - df["order_approved_at"]
    ).dt.total_seconds() / 3600.0
    df["purchase_to_handoff_days"] = (
        df["order_delivered_carrier_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    df["shipping_limit_slack_hours"] = (
        df["min_shipping_limit_date"] - df["order_delivered_carrier_date"]
    ).dt.total_seconds() / 3600.0

    # Anomaly flags
    df["has_carrier_handoff"] = df["order_delivered_carrier_date"].notna()
    df["has_delivered_customer"] = df["order_delivered_customer_date"].notna()
    df["has_promised"] = df["order_estimated_delivery_date"].notna()
    df["has_items"] = df["item_count"].fillna(0) > 0
    df["anom_delivered_before_carrier"] = (
        df["has_carrier_handoff"]
        & df["has_delivered_customer"]
        & (df["order_delivered_customer_date"] < df["order_delivered_carrier_date"])
    )
    df["anom_carrier_before_purchase"] = df["has_carrier_handoff"] & (
        df["order_delivered_carrier_date"] < df["order_purchase_timestamp"]
    )
    df["approval_after_handoff"] = (
        df["has_carrier_handoff"]
        & df["order_approved_at"].notna()
        & (df["order_delivered_carrier_date"] < df["order_approved_at"])
    ).astype(int)
    df["missing_approval"] = df["order_approved_at"].isna().astype(int)

    # Route labels
    df["primary_seller_region"] = df["primary_seller_region"].fillna("UNK")
    df["customer_region"] = df["customer_region"].fillna("UNK")
    df["route_pair"] = df["primary_seller_region"] + "->" + df["customer_region"]
    df["is_same_state"] = (
        df["primary_seller_state"].notna()
        & df["customer_state"].notna()
        & (df["primary_seller_state"] == df["customer_state"])
    ).astype(int)
    df["is_same_region"] = (df["primary_seller_region"] == df["customer_region"]).astype(int)

    # Label definition: strictly calendar day comparison
    # Late = delivered calendar day > promised calendar day (same-day any time is ON-TIME)
    df["is_late"] = np.where(
        df["has_delivered_customer"] & df["has_promised"],
        (df["delivered_day"] > df["promised_day"]).astype(int),
        np.nan,
    )
    df["same_day_as_promised"] = (
        df["has_delivered_customer"]
        & df["has_promised"]
        & (df["delivered_day"] == df["promised_day"])
    )
    df["already_overdue_at_handoff"] = (
        df["has_carrier_handoff"] & df["has_promised"] & (df["handoff_day"] > df["promised_day"])
    )
    df["is_matured_at_snapshot"] = df["has_promised"] & (df["promised_day"] <= maturity_cutoff_date)

    # Mutual-exclusion operational cohort bucket (every one of 99,441 orders accounted for!)
    cohort = np.full(len(df), "unresolved_no_handoff", dtype=object)
    has_ho = df["has_carrier_handoff"].to_numpy()
    has_del = df["has_delivered_customer"].to_numpy()
    has_pr = df["has_promised"].to_numpy()
    has_it = df["has_items"].to_numpy()
    anom_dc = df["anom_delivered_before_carrier"].to_numpy()
    anom_cp = df["anom_carrier_before_purchase"].to_numpy()
    overdue = df["already_overdue_at_handoff"].to_numpy()
    matured = df["is_matured_at_snapshot"].to_numpy()
    late_arr = df["is_late"].to_numpy()

    cohort[has_ho & ~has_del] = "unresolved_in_transit_or_canceled"
    cohort[has_ho & has_del & ~has_pr] = "missing_promised_date"
    cohort[has_ho & has_del & has_pr & (anom_dc | anom_cp)] = "excluded_timestamp_anomaly"
    cohort[has_ho & has_del & has_pr & ~(anom_dc | anom_cp) & ~has_it] = "excluded_no_items"
    cohort[has_ho & has_del & has_pr & ~(anom_dc | anom_cp) & has_it & overdue] = (
        "already_overdue_at_handoff"
    )
    cohort[has_ho & has_del & has_pr & ~(anom_dc | anom_cp) & has_it & ~overdue & ~matured] = (
        "immature_right_censored"
    )
    eligible_mask = has_ho & has_del & has_pr & ~(anom_dc | anom_cp) & has_it & ~overdue & matured
    cohort[eligible_mask & (late_arr == 0)] = "eligible_on_time"
    cohort[eligible_mask & (late_arr == 1)] = "eligible_late"
    df["cohort"] = cohort

    # Ratio / derived numeric features (safe divisions)
    df["freight_to_price_ratio"] = np.where(
        df["total_price"].fillna(0) > 0,
        df["total_freight"].fillna(0) / df["total_price"].clip(lower=0.01),
        0.0,
    )
    df["freight_per_item"] = np.where(
        df["item_count"].fillna(0) > 0,
        df["total_freight"].fillna(0) / df["item_count"].clip(lower=1),
        0.0,
    )
    df["dim_weight_ratio"] = np.where(
        df["total_weight_g"].fillna(0) > 0,
        df["total_volume_cm3"].fillna(0) / df["total_weight_g"].clip(lower=1.0),
        np.nan,
    )

    # Audit summary (pure counts — zero raw identifiers)
    cohort_counts = {str(k): int(v) for k, v in df["cohort"].value_counts().items()}
    elig_df = df[df["cohort"].isin(["eligible_on_time", "eligible_late"])]
    overdue_df = df[df["cohort"] == "already_overdue_at_handoff"]
    same_day_elig = int(elig_df["same_day_as_promised"].sum())
    same_day_all_delivered = int((df["has_delivered_customer"] & df["same_day_as_promised"]).sum())
    multi_seller_orders = int((df["unique_seller_count"].fillna(0) > 1).sum())
    multi_seller_state_orders = int((df["unique_seller_state_count"].fillna(0) > 1).sum())
    multi_item_orders = int((df["item_count"].fillna(0) > 1).sum())

    audit: dict[str, Any] = {
        "raw_table_rows": {
            "orders": int(len(orders_raw)),
            "order_items": int(len(items_raw)),
            "order_payments": int(len(payments_raw)),
            "customers": int(len(customers_raw)),
            "sellers": int(len(sellers_raw)),
            "products": int(len(products_raw)),
            "geolocation": int(len(geo_raw)),
            "category_translations": int(len(cat_trans)),
            "order_reviews_excluded": int(reviews_rows),
        },
        "orders_unique": int(df["order_id"].nunique()),
        "duplicate_order_ids": duplicate_order_ids,
        "orders_with_items": int(df["has_items"].sum()),
        "multi_item_orders": multi_item_orders,
        "multi_seller_orders": multi_seller_orders,
        "multi_seller_state_orders": multi_seller_state_orders,
        "max_items_per_order": int(df["item_count"].fillna(0).max()),
        "max_sellers_per_order": int(df["unique_seller_count"].fillna(0).max()),
        "order_status_counts": {
            str(k): int(v) for k, v in df["order_status"].value_counts().items()
        },
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
        "maturity_buffer_days": int(maturity_buffer_days),
        "maturity_cutoff_date": maturity_cutoff_date.strftime("%Y-%m-%d"),
        "estimated_date_midnight_only": bool(
            (df["order_estimated_delivery_date"].dt.strftime("%H:%M:%S") == "00:00:00").all()
        ),
        "same_day_as_promised_all_delivered": same_day_all_delivered,
        "same_day_as_promised_eligible": same_day_elig,
        "cohort_counts": cohort_counts,
        "anomalies": {
            "delivered_before_carrier": int(df["anom_delivered_before_carrier"].sum()),
            "carrier_before_purchase": int(df["anom_carrier_before_purchase"].sum()),
            "approval_after_handoff_flagged": int(df["approval_after_handoff"].sum()),
            "missing_approval_flagged": int(df["missing_approval"].sum()),
            "missing_customer_geo_zip_fallback": int(df["cust_geo_missing"].fillna(0).sum()),
            "missing_seller_geo_zip_fallback_orders": int(
                (df["seller_geo_missing_frac"].fillna(0) > 0).sum()
            ),
        },
        "eligible_summary": {
            "orders": int(len(elig_df)),
            "late_orders": int((elig_df["is_late"] == 1).sum()),
            "on_time_orders": int((elig_df["is_late"] == 0).sum()),
            "late_rate": round(float(elig_df["is_late"].mean()), 6) if len(elig_df) else None,
            "min_handoff_date": elig_df["handoff_day"].min().strftime("%Y-%m-%d"),
            "max_handoff_date": elig_df["handoff_day"].max().strftime("%Y-%m-%d"),
            "min_promised_date": elig_df["promised_day"].min().strftime("%Y-%m-%d"),
            "max_promised_date": elig_df["promised_day"].max().strftime("%Y-%m-%d"),
        },
        "already_overdue_summary": {
            "orders": int(len(overdue_df)),
            "late_orders": int((overdue_df["is_late"] == 1).sum()) if len(overdue_df) else 0,
            "late_rate": round(float(overdue_df["is_late"].mean()), 6) if len(overdue_df) else None,
        },
        "region_labels": REGION_LABELS,
    }

    # Drop raw PII / Kaggle join keys after aggregation checks? Keep order_id ONLY in memory
    # for unit test assertions; artifacts.py never writes order_id or customer_id or seller_id.
    drop_cols = ["customer_id", "order_status"]
    # Keep order_status only temporarily if needed? No, drop from modeling df; already audited.
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return ETLResult(
        orders=df,
        audit=audit,
        snapshot_date=snapshot_date,
        maturity_cutoff_date=maturity_cutoff_date,
    )
