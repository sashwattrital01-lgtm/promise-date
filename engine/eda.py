"""Reproducible scripted EDA producing compact, aggregate-only JSON findings."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from engine.etl import ETLResult


def run_eda(etl: ETLResult) -> dict[str, Any]:
    """Compute scripted EDA summaries over the aggregated order table."""
    df = etl.orders
    elig = df[df["cohort"].isin(["eligible_on_time", "eligible_late"])].copy()
    elig["y"] = elig["is_late"].astype(int)

    # Monthly overview (by handoff month)
    elig["handoff_month"] = elig["handoff_day"].dt.strftime("%Y-%m")
    monthly_df = (
        elig.groupby("handoff_month", as_index=False)
        .agg(
            orders=("y", "size"),
            late_orders=("y", "sum"),
            late_rate=("y", "mean"),
            median_slack_days=("slack_days", "median"),
            median_transit_days=("transit_days", "median"),
            median_distance_km=("primary_haversine_km", "median"),
        )
        .sort_values("handoff_month")
    )
    monthly = [
        {
            "month": row["handoff_month"],
            "orders": int(row["orders"]),
            "late_orders": int(row["late_orders"]),
            "late_rate_pct": round(float(row["late_rate"]) * 100.0, 2),
            "median_slack_days": round(float(row["median_slack_days"]), 1),
            "median_transit_days": round(float(row["median_transit_days"]), 1),
            "median_distance_km": (
                round(float(row["median_distance_km"]), 1)
                if pd.notna(row["median_distance_km"])
                else None
            ),
        }
        for _, row in monthly_df.iterrows()
    ]

    # Slack bucket late rates (monotonicity check for slack baseline)
    slack_bins = [-1, 2, 5, 8, 12, 16, 21, 28, 40, 1000]
    slack_labels = ["0-2d", "3-5d", "6-8d", "9-12d", "13-16d", "17-21d", "22-28d", "29-40d", "41d+"]
    elig["slack_bucket"] = pd.cut(
        elig["slack_days"], bins=slack_bins, labels=slack_labels, include_lowest=True
    )
    slack_profile = []
    for label, grp in elig.groupby("slack_bucket", observed=True):
        slack_profile.append(
            {
                "bucket": str(label),
                "orders": int(len(grp)),
                "late_orders": int(grp["y"].sum()),
                "late_rate_pct": round(float(grp["y"].mean()) * 100.0, 2),
            }
        )

    # Distance bucket late rates
    dist_bins = [0, 100, 300, 600, 1000, 1500, 2500, 10000]
    dist_labels = [
        "0-100km",
        "100-300km",
        "300-600km",
        "600-1000km",
        "1000-1500km",
        "1500-2500km",
        "2500km+",
    ]
    elig["dist_bucket"] = pd.cut(
        elig["primary_haversine_km"], bins=dist_bins, labels=dist_labels, include_lowest=True
    )
    distance_profile = []
    for label, grp in elig.groupby("dist_bucket", observed=True):
        distance_profile.append(
            {
                "bucket": str(label),
                "orders": int(len(grp)),
                "late_orders": int(grp["y"].sum()),
                "late_rate_pct": round(float(grp["y"].mean()) * 100.0, 2),
                "median_slack_days": round(float(grp["slack_days"].median()), 1),
            }
        )

    # Multi-seller vs single-seller comparison
    ms_profile = []
    for is_ms, label in [(0, "Single seller"), (1, "Multi-seller (2+)")]:
        grp = elig[elig["is_multi_seller"] == is_ms]
        ms_profile.append(
            {
                "segment": label,
                "orders": int(len(grp)),
                "late_orders": int(grp["y"].sum()),
                "late_rate_pct": round(float(grp["y"].mean()) * 100.0, 2) if len(grp) else None,
                "avg_items": round(float(grp["item_count"].mean()), 2) if len(grp) else None,
                "median_handling_lag_h": (
                    round(float(grp["handling_lag_hours"].clip(lower=0).median()), 1)
                    if len(grp)
                    else None
                ),
            }
        )

    # Top macro-region routes
    route_df = (
        elig.groupby("route_pair", as_index=False)
        .agg(
            orders=("y", "size"),
            late_orders=("y", "sum"),
            late_rate=("y", "mean"),
            median_slack_days=("slack_days", "median"),
            median_transit_days=("transit_days", "median"),
            median_distance_km=("primary_haversine_km", "median"),
        )
        .sort_values("orders", ascending=False)
        .head(15)
    )
    top_routes = [
        {
            "route": str(r["route_pair"]),
            "orders": int(r["orders"]),
            "late_orders": int(r["late_orders"]),
            "late_rate_pct": round(float(r["late_rate"]) * 100.0, 2),
            "median_slack_days": round(float(r["median_slack_days"]), 1),
            "median_transit_days": round(float(r["median_transit_days"]), 1),
            "median_distance_km": (
                round(float(r["median_distance_km"]), 1)
                if pd.notna(r["median_distance_km"])
                else None
            ),
        }
        for _, r in route_df.iterrows()
    ]

    # Same-state vs cross-state
    scope_profile = []
    for flag, label in [(1, "Intra-state"), (0, "Inter-state")]:
        grp = elig[elig["is_same_state"] == flag]
        scope_profile.append(
            {
                "scope": label,
                "orders": int(len(grp)),
                "late_orders": int(grp["y"].sum()),
                "late_rate_pct": round(float(grp["y"].mean()) * 100.0, 2) if len(grp) else None,
                "median_transit_days": round(float(grp["transit_days"].median()), 1)
                if len(grp)
                else None,
                "median_slack_days": round(float(grp["slack_days"].median()), 1)
                if len(grp)
                else None,
            }
        )

    # Numeric feature missingness and quantiles over eligible cohort
    inspect_cols = [
        "slack_days",
        "promised_total_days",
        "transit_days",
        "approval_lag_hours",
        "handling_lag_hours",
        "shipping_limit_slack_hours",
        "primary_haversine_km",
        "total_weight_g",
        "total_volume_cm3",
        "total_price",
        "total_freight",
        "item_count",
        "unique_seller_count",
    ]
    feature_stats = []
    for col in inspect_cols:
        s = pd.to_numeric(elig[col], errors="coerce")
        valid = s.dropna()
        if len(valid) == 0:
            continue
        q = np.quantile(valid.to_numpy(dtype=float), [0.05, 0.25, 0.5, 0.75, 0.95])
        feature_stats.append(
            {
                "feature": col,
                "missing_pct": round(float(s.isna().mean()) * 100.0, 2),
                "p05": round(float(q[0]), 2),
                "p25": round(float(q[1]), 2),
                "median": round(float(q[2]), 2),
                "p75": round(float(q[3]), 2),
                "p95": round(float(q[4]), 2),
            }
        )

    # Calendar-day vs midnight timestamp impact proof
    same_day_count = etl.audit["same_day_as_promised_eligible"]
    naive_ts_late = int((elig["y"] == 1).sum()) + same_day_count
    day_late = int((elig["y"] == 1).sum())

    # Day-of-week handoff late rates
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    elig["dow"] = elig["handoff_day"].dt.dayofweek
    dow_profile = [
        {
            "day": dow_names[int(d)],
            "orders": int(len(grp)),
            "late_rate_pct": round(float(grp["y"].mean()) * 100.0, 2),
        }
        for d, grp in elig.groupby("dow")
    ]

    # Top 10 customer states late rate
    state_df = (
        elig.groupby("customer_state", as_index=False)
        .agg(
            orders=("y", "size"), late_rate=("y", "mean"), median_transit=("transit_days", "median")
        )
        .sort_values("orders", ascending=False)
        .head(10)
    )
    top_customer_states = [
        {
            "state": str(r["customer_state"]),
            "orders": int(r["orders"]),
            "late_rate_pct": round(float(r["late_rate"]) * 100.0, 2),
            "median_transit_days": round(float(r["median_transit"]), 1),
        }
        for _, r in state_df.iterrows()
    ]

    return {
        "audit": etl.audit,
        "target_definition_check": {
            "rule": "Late iff delivery_calendar_date > promised_calendar_date (same-day any time is on-time).",
            "estimated_timestamp_always_midnight": etl.audit["estimated_date_midnight_only"],
            "calendar_day_late_count": day_late,
            "calendar_day_late_rate_pct": round(day_late / len(elig) * 100.0, 2),
            "same_day_orders_correctly_on_time": same_day_count,
            "naive_timestamp_late_count": naive_ts_late,
            "naive_timestamp_late_rate_pct": round(naive_ts_late / len(elig) * 100.0, 2),
            "naive_overcount_pct_of_true_late": round(same_day_count / max(day_late, 1) * 100.0, 2),
        },
        "monthly_trend": monthly,
        "slack_profile": slack_profile,
        "distance_profile": distance_profile,
        "multi_seller_profile": ms_profile,
        "shipping_scope_profile": scope_profile,
        "handoff_dow_profile": dow_profile,
        "top_routes": top_routes,
        "top_customer_states": top_customer_states,
        "feature_quantiles": feature_stats,
    }
