"""Handoff-time-safe feature matrix construction and purged temporal splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from engine.constants import MATURITY_BUFFER_DAYS

# Calendar-month aligned temporal split boundaries (fixed a priori, zero peeking).
# Train ends Mar 2018 (purged at promised <= 2018-03-04 for 28d maturity buffer).
# Val spans Apr-May 2018 (post-Correios-spike, includes May truckers' strike start).
# Test spans Jun-Aug 2018 (held-out out-of-time evaluation, matured by 2018-09-19).
TRAIN_END_DATE = pd.Timestamp("2018-03-31")
VAL_START_DATE = pd.Timestamp("2018-04-01")
VAL_END_DATE = pd.Timestamp("2018-05-31")
TEST_START_DATE = pd.Timestamp("2018-06-01")

NUMERIC_FEATURES: tuple[str, ...] = (
    "slack_days",
    "promised_total_days",
    "approval_lag_hours_clip",
    "handling_lag_hours_clip",
    "purchase_to_handoff_days_clip",
    "shipping_limit_slack_hours_clip",
    "past_shipping_limit",
    "approval_after_handoff",
    "missing_approval",
    "handoff_dow",
    "handoff_hour",
    "handoff_is_weekend",
    "handoff_day_of_month",
    "item_count",
    "unique_product_count",
    "unique_seller_count",
    "is_multi_seller",
    "unique_seller_state_count",
    "is_multi_seller_state",
    "unique_category_count",
    "total_price",
    "total_freight",
    "freight_to_price_ratio",
    "freight_per_item",
    "total_weight_g",
    "max_item_weight_g",
    "total_volume_cm3",
    "max_dim_cm",
    "dim_weight_ratio",
    "missing_product_meta_frac",
    "payment_total_value",
    "payment_count",
    "max_installments",
    "is_same_state",
    "is_same_region",
    "any_cross_state_item",
    "primary_haversine_km",
    "mean_seller_haversine_km",
    "max_seller_haversine_km",
    "cust_geo_missing",
    "seller_geo_missing_frac",
    "required_km_per_day",
    "slack_ratio",
    "trailing_route_share_14d",
    "trailing_volume_surge_14d_vs_60d",
    "trailing_dest_surge_14d_vs_60d",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "primary_seller_region",
    "customer_region",
    "route_pair",
    "customer_state",
    "primary_seller_state",
    "primary_category",
    "primary_payment_type",
)

ALL_MODEL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that MUST NEVER enter the feature matrix (post-handoff or raw IDs)
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "order_id",
        "customer_id",
        "customer_unique_id",
        "seller_id",
        "product_id",
        "customer_zip_code_prefix",
        "seller_zip_code_prefix",
        "order_status",
        "order_delivered_customer_date",
        "delivered_day",
        "transit_days",
        "delay_days",
        "is_late",
        "same_day_as_promised",
        "cohort",
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
    }
)


@dataclass
class TemporalSplits:
    """Strictly purged chronological train / validation / test splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    metadata: dict[str, Any]


def _compute_trailing_volume(
    handoff_days: pd.Series, group_series: pd.Series | None = None, window_days: int = 14
) -> np.ndarray:
    """Count strictly past calendar days [d - window_days, d - 1] (label-free)."""
    days = pd.to_datetime(handoff_days).dt.normalize()
    if group_series is None:
        daily = days.value_counts().sort_index()
        if daily.empty:
            return np.zeros(len(days), dtype=float)
        full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        aligned = daily.reindex(full_idx, fill_value=0)
        # Shift by 1 so day d only sees days strictly < d
        roll = aligned.shift(1, fill_value=0).rolling(window=window_days, min_periods=1).sum()
        return days.map(roll).fillna(0.0).to_numpy(dtype=float)

    tmp = pd.DataFrame({"day": days, "grp": group_series.fillna("UNK").astype(str)})
    daily = tmp.groupby(["grp", "day"]).size().unstack(fill_value=0)
    if daily.empty:
        return np.zeros(len(days), dtype=float)
    full_idx = pd.date_range(daily.columns.min(), daily.columns.max(), freq="D")
    daily = daily.reindex(columns=full_idx, fill_value=0)
    roll = daily.T.shift(1, fill_value=0).rolling(window=window_days, min_periods=1).sum().T
    lookup = roll.stack()
    idx = pd.MultiIndex.from_arrays([tmp["grp"], tmp["day"]])
    return lookup.reindex(idx, fill_value=0.0).to_numpy(dtype=float)


def build_feature_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free handoff-time features across all orders with a carrier handoff."""
    # Compute strictly past, label-free STATIONARY volume ratios (no raw secular growth trend!)
    # Raw marketplace volume grew 10x in 2017-2018; ratios stay centered near 1.0 under drift.
    has_ho = orders_df["handoff_day"].notna()
    ho_orders = orders_df.loc[has_ho].copy()
    vol14_all = _compute_trailing_volume(ho_orders["handoff_day"], window_days=14)
    vol60_all = _compute_trailing_volume(ho_orders["handoff_day"], window_days=60)
    vol14_dest = _compute_trailing_volume(
        ho_orders["handoff_day"], ho_orders["customer_region"], window_days=14
    )
    vol60_dest = _compute_trailing_volume(
        ho_orders["handoff_day"], ho_orders["customer_region"], window_days=60
    )
    vol14_route = _compute_trailing_volume(
        ho_orders["handoff_day"], ho_orders["route_pair"], window_days=14
    )
    # Scale 60d to 14d-equivalent baseline rate (60 / 14 = 4.2857); clip extreme ramp-up values
    ho_orders["trailing_route_share_14d"] = vol14_route / np.maximum(vol14_all, 1.0)
    ho_orders["trailing_volume_surge_14d_vs_60d"] = np.clip(
        vol14_all / np.maximum(vol60_all * (14.0 / 60.0), 1.0), 0.25, 4.0
    )
    ho_orders["trailing_dest_surge_14d_vs_60d"] = np.clip(
        vol14_dest / np.maximum(vol60_dest * (14.0 / 60.0), 1.0), 0.25, 4.0
    )

    # Filter to eligible matured cohort (no already-overdue, no anomalies, matured labels only)
    elig = ho_orders[ho_orders["cohort"].isin(["eligible_on_time", "eligible_late"])].copy()
    elig["y"] = elig["is_late"].astype(int)

    # Safe handoff-time numeric transforms
    elig["approval_lag_hours_clip"] = elig["approval_lag_hours"].clip(lower=0.0, upper=720.0)
    elig["handling_lag_hours_clip"] = elig["handling_lag_hours"].clip(lower=0.0, upper=720.0)
    elig["purchase_to_handoff_days_clip"] = elig["purchase_to_handoff_days"].clip(
        lower=0.0, upper=60.0
    )
    elig["shipping_limit_slack_hours_clip"] = elig["shipping_limit_slack_hours"].clip(
        lower=-720.0, upper=720.0
    )
    elig["past_shipping_limit"] = (elig["shipping_limit_slack_hours"] < 0).astype(int)
    elig["handoff_dow"] = elig["order_delivered_carrier_date"].dt.dayofweek.astype(float)
    elig["handoff_hour"] = elig["order_delivered_carrier_date"].dt.hour.astype(float)
    elig["handoff_is_weekend"] = (elig["handoff_dow"] >= 5).astype(int)
    elig["handoff_day_of_month"] = elig["order_delivered_carrier_date"].dt.day.astype(float)

    elig["required_km_per_day"] = elig["primary_haversine_km"] / elig["slack_days"].clip(lower=0.5)
    elig["slack_ratio"] = elig["slack_days"] / elig["promised_total_days"].clip(lower=1.0)

    # Clean categoricals as plain object strings for sklearn compatibility under pandas 3
    for col in CATEGORICAL_FEATURES:
        elig[col] = elig[col].fillna("unknown").astype(object)

    # Enforce strict no-leakage invariant on feature list
    overlap = set(ALL_MODEL_FEATURES) & FORBIDDEN_LEAKAGE_COLUMNS
    if overlap:
        raise AssertionError(f"Forbidden leakage columns in feature set: {sorted(overlap)}")

    # Sort deterministically by handoff timestamp then order_id
    elig = elig.sort_values(
        ["order_delivered_carrier_date", "order_id"], kind="mergesort"
    ).reset_index(drop=True)
    return elig


def make_temporal_splits(
    elig_df: pd.DataFrame,
    maturity_buffer_days: int = MATURITY_BUFFER_DAYS,
    train_end: pd.Timestamp = TRAIN_END_DATE,
    val_start: pd.Timestamp = VAL_START_DATE,
    val_end: pd.Timestamp = VAL_END_DATE,
    test_start: pd.Timestamp = TEST_START_DATE,
) -> TemporalSplits:
    """Split eligible matured orders chronologically with 28-day maturity purge gaps."""
    buf = pd.Timedelta(days=maturity_buffer_days)
    train_maturity_cap = val_start - buf
    val_maturity_cap = test_start - buf

    train_window = elig_df["handoff_day"] <= train_end
    train_mask = train_window & (elig_df["promised_day"] <= train_maturity_cap)
    train_purged = int((train_window & ~train_mask).sum())

    val_window = (elig_df["handoff_day"] >= val_start) & (elig_df["handoff_day"] <= val_end)
    val_mask = val_window & (elig_df["promised_day"] <= val_maturity_cap)
    val_purged = int((val_window & ~val_mask).sum())

    test_mask = elig_df["handoff_day"] >= test_start

    train_df = elig_df.loc[train_mask].copy().reset_index(drop=True)
    val_df = elig_df.loc[val_mask].copy().reset_index(drop=True)
    test_df = elig_df.loc[test_mask].copy().reset_index(drop=True)

    # Hard leakage assertions
    if train_df["handoff_day"].max() >= val_df["handoff_day"].min():
        raise AssertionError("Temporal leakage: train handoff overlaps validation")
    if val_df["handoff_day"].max() >= test_df["handoff_day"].min():
        raise AssertionError("Temporal leakage: validation handoff overlaps test")
    if train_df["promised_day"].max() > train_maturity_cap:
        raise AssertionError("Maturity leakage: train order not matured before validation start")
    if val_df["promised_day"].max() > val_maturity_cap:
        raise AssertionError("Maturity leakage: validation order not matured before test start")

    def _split_stats(part: pd.DataFrame) -> dict[str, Any]:
        return {
            "orders": int(len(part)),
            "late_orders": int(part["y"].sum()),
            "on_time_orders": int((part["y"] == 0).sum()),
            "late_rate_pct": round(float(part["y"].mean()) * 100.0, 2),
            "handoff_start": part["handoff_day"].min().strftime("%Y-%m-%d"),
            "handoff_end": part["handoff_day"].max().strftime("%Y-%m-%d"),
            "promised_end": part["promised_day"].max().strftime("%Y-%m-%d"),
        }

    metadata = {
        "strategy": "Calendar-month chronological split with 28-day promised-date maturity purge",
        "maturity_buffer_days": int(maturity_buffer_days),
        "train_maturity_cap": train_maturity_cap.strftime("%Y-%m-%d"),
        "val_maturity_cap": val_maturity_cap.strftime("%Y-%m-%d"),
        "purged_for_maturity": {
            "train_tail_purged": train_purged,
            "val_tail_purged": val_purged,
            "total_purged": train_purged + val_purged,
        },
        "train": _split_stats(train_df),
        "val": _split_stats(val_df),
        "test": _split_stats(test_df),
    }
    return TemporalSplits(train=train_df, val=val_df, test=test_df, metadata=metadata)
