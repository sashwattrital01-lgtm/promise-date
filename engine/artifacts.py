"""Generate compact, aggregate-only derived artifacts (zero raw records, IDs, or PII)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from engine.constants import (
    ARTIFACTS_DIR,
    DAILY_ROUTE_BINS_PATH,
    DERIVED_DIR,
    EDA_SUMMARY_PATH,
    EVALUATION_PATH,
    MAJOR_CORRIDOR_MIN_TEST_ORDERS,
    MANIFEST_PATH,
    MODEL_ARTIFACT_PATH,
    MODEL_CARD_PATH,
    NUM_PROB_BINS,
    ROUTE_SUMMARY_PATH,
    SOURCE_ATTRIBUTION,
    SOURCE_LICENSE,
    SOURCE_NAME,
    SOURCE_PAGE_URL,
    SOURCE_URL,
    STATUS_DAILY_PATH,
    TIMELINE_SUMMARY_PATH,
)
from engine.etl import ETLResult
from engine.ingest import compute_sha256
from engine.modeling import TrainingResult, compute_metrics


def _assign_route_group(route_series: pd.Series, major_routes: set[str]) -> pd.Series:
    return route_series.where(route_series.isin(major_routes), "Other")


def _prob_to_bin(probs: np.ndarray, n_bins: int = NUM_PROB_BINS) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0 - 1e-12)
    return np.floor(clipped * n_bins).astype(int)


def _write_json(path: Path, payload: Any, *, compact: bool = False) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    else:
        text = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": compute_sha256(path),
    }


def _safe_float(val: Any, digits: int = 4) -> float | None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    f = float(val)
    return round(f, digits) if np.isfinite(f) else None


def _build_route_summary(
    test_df: pd.DataFrame, overdue_test_df: pd.DataFrame, major_routes: list[str]
) -> dict[str, Any]:
    ref_brier = float(np.mean((test_df["p_slack"].mean() - test_df["y"]) ** 2))
    rows: list[dict[str, Any]] = []
    for route in [*major_routes, "Other"]:
        grp = test_df[test_df["route_group"] == route]
        if grp.empty:
            continue
        ov_cnt = int((overdue_test_df["route_group"] == route).sum())
        y = grp["y"].to_numpy(dtype=int)
        pm = grp["p_model"].to_numpy(dtype=float)
        pb = grp["p_slack"].to_numpy(dtype=float)
        mm = compute_metrics(y, pm, ref_brier=ref_brier)
        mb = compute_metrics(y, pb, ref_brier=ref_brier)
        rows.append(
            {
                "route": route,
                "orders": int(len(grp)),
                "late_orders": int(y.sum()),
                "late_rate_pct": mm["observed_rate_pct"],
                "mean_pred_pct": mm["mean_pred_pct"],
                "mean_baseline_pred_pct": mb["mean_pred_pct"],
                "brier_model": mm["brier"],
                "brier_baseline": mb["brier"],
                "ap_model": mm["average_precision"],
                "ap_baseline": mb["average_precision"],
                "ece_model": mm["ece"],
                "median_slack_days": _safe_float(grp["slack_days"].median(), 1),
                "median_transit_days": _safe_float(grp["transit_days"].median(), 1),
                "median_distance_km": _safe_float(grp["primary_haversine_km"].median(), 1),
                "multi_seller_pct": _safe_float(grp["is_multi_seller"].mean() * 100.0, 2),
                "already_overdue_count": ov_cnt,
            }
        )
    rows.sort(key=lambda r: r["orders"], reverse=True)
    return {
        "major_routes": major_routes,
        "test_window": {
            "start": test_df["handoff_day"].min().strftime("%Y-%m-%d"),
            "end": test_df["handoff_day"].max().strftime("%Y-%m-%d"),
        },
        "routes": rows,
    }


def _build_daily_route_bins(test_df: pd.DataFrame, major_routes: list[str]) -> dict[str, Any]:
    """Column-oriented compact aggregation by (date, route, scope, prob_bin)."""
    dates = sorted(test_df["handoff_day"].dt.strftime("%Y-%m-%d").unique().tolist())
    routes = [*major_routes, "Other"]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    route_to_idx = {r: i for i, r in enumerate(routes)}

    work = pd.DataFrame(
        {
            "d_idx": test_df["handoff_day"].dt.strftime("%Y-%m-%d").map(date_to_idx).astype(int),
            "r_idx": test_df["route_group"].map(route_to_idx).astype(int),
            "same_state": test_df["is_same_state"].astype(int),
            "m_bin": _prob_to_bin(test_df["p_model"].to_numpy(dtype=float), NUM_PROB_BINS),
            "b_bin": _prob_to_bin(test_df["p_slack"].to_numpy(dtype=float), NUM_PROB_BINS),
            "y": test_df["y"].astype(int),
            "p_m": test_df["p_model"].astype(float),
            "p_b": test_df["p_slack"].astype(float),
            "brier_m": (test_df["p_model"] - test_df["y"]) ** 2,
            "brier_b": (test_df["p_slack"] - test_df["y"]) ** 2,
            "slack_d": test_df["slack_days"].astype(float),
            "transit_d": test_df["transit_days"].astype(float),
            "delay_d_late": np.where(test_df["y"] == 1, test_df["delay_days"].astype(float), 0.0),
        }
    )

    m_grp = (
        work.groupby(["d_idx", "r_idx", "same_state", "m_bin"], as_index=False)
        .agg(
            n=("y", "size"),
            n_late=("y", "sum"),
            sum_p=("p_m", "sum"),
            sum_brier=("brier_m", "sum"),
            sum_slack=("slack_d", "sum"),
            sum_transit=("transit_d", "sum"),
            sum_delay_late=("delay_d_late", "sum"),
        )
        .sort_values(["d_idx", "r_idx", "same_state", "m_bin"])
    )
    model_rows = [
        [
            int(r.d_idx),
            int(r.r_idx),
            int(r.same_state),
            int(r.m_bin),
            int(r.n),
            int(r.n_late),
            round(float(r.sum_p), 6),
            round(float(r.sum_brier), 6),
            round(float(r.sum_slack), 2),
            round(float(r.sum_transit), 2),
            round(float(r.sum_delay_late), 2),
        ]
        for r in m_grp.itertuples(index=False)
    ]

    b_grp = (
        work.groupby(["d_idx", "r_idx", "same_state", "b_bin"], as_index=False)
        .agg(
            n=("y", "size"),
            n_late=("y", "sum"),
            sum_p=("p_b", "sum"),
            sum_brier=("brier_b", "sum"),
        )
        .sort_values(["d_idx", "r_idx", "same_state", "b_bin"])
    )
    baseline_rows = [
        [
            int(r.d_idx),
            int(r.r_idx),
            int(r.same_state),
            int(r.b_bin),
            int(r.n),
            int(r.n_late),
            round(float(r.sum_p), 6),
            round(float(r.sum_brier), 6),
        ]
        for r in b_grp.itertuples(index=False)
    ]

    # Also build raw-hgbt bins for diagnostic comparison if needed
    return {
        "schema_version": 1,
        "aggregation_note": (
            "Aggregated counts and sums only by (handoff_date, route_group, same_state, prob_bin). "
            "Contains no raw records or identifiers."
        ),
        "num_prob_bins": NUM_PROB_BINS,
        "dates": dates,
        "routes": routes,
        "model_columns": [
            "d_idx",
            "r_idx",
            "same_state",
            "bin",
            "n",
            "n_late",
            "sum_p_model",
            "sum_brier_model",
            "sum_slack_days",
            "sum_transit_days",
            "sum_delay_days_late",
        ],
        "model_rows": model_rows,
        "baseline_columns": [
            "d_idx",
            "r_idx",
            "same_state",
            "bin",
            "n",
            "n_late",
            "sum_p_baseline",
            "sum_brier_baseline",
        ],
        "baseline_rows": baseline_rows,
    }


def _build_status_daily(
    orders_df: pd.DataFrame,
    major_routes: list[str],
    test_start_date: pd.Timestamp,
) -> dict[str, Any]:
    """Daily non-eligible & eligible cohort counts from test_start_date onward."""
    sub = orders_df[
        orders_df["handoff_day"].notna() & (orders_df["handoff_day"] >= test_start_date)
    ].copy()
    sub["route_group"] = _assign_route_group(sub["route_pair"], set(major_routes))
    dates = sorted(sub["handoff_day"].dt.strftime("%Y-%m-%d").unique().tolist())
    routes = [*major_routes, "Other"]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    route_to_idx = {r: i for i, r in enumerate(routes)}
    cohorts = (
        "eligible_on_time",
        "eligible_late",
        "already_overdue_at_handoff",
        "unresolved_in_transit_or_canceled",
        "immature_right_censored",
        "excluded_timestamp_anomaly",
        "excluded_no_items",
    )

    sub["d_idx"] = sub["handoff_day"].dt.strftime("%Y-%m-%d").map(date_to_idx).astype(int)
    sub["r_idx"] = sub["route_group"].map(route_to_idx).astype(int)
    sub["same_state"] = sub["is_same_state"].astype(int)
    piv = (
        sub.pivot_table(
            index=["d_idx", "r_idx", "same_state"],
            columns="cohort",
            values="order_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=list(cohorts), fill_value=0)
        .reset_index()
        .sort_values(["d_idx", "r_idx", "same_state"])
    )
    rows = [
        [
            int(r["d_idx"]),
            int(r["r_idx"]),
            int(r["same_state"]),
            *[int(r[c]) for c in cohorts],
        ]
        for _, r in piv.iterrows()
    ]
    global_no_handoff = int((orders_df["cohort"] == "unresolved_no_handoff").sum())
    return {
        "schema_version": 1,
        "dates": dates,
        "routes": routes,
        "columns": ["d_idx", "r_idx", "same_state", *cohorts],
        "rows": rows,
        "global_unresolved_no_handoff": global_no_handoff,
    }


def _quantiles_dict(series: pd.Series, digits: int = 1) -> dict[str, float | None]:
    valid = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(valid) == 0:
        return {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None, "mean": None}
    q = np.quantile(valid, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "p10": round(float(q[0]), digits),
        "p25": round(float(q[1]), digits),
        "p50": round(float(q[2]), digits),
        "p75": round(float(q[3]), digits),
        "p90": round(float(q[4]), digits),
        "mean": round(float(np.mean(valid)), digits),
    }


def _build_timeline_summary(
    test_df: pd.DataFrame,
    overdue_test_df: pd.DataFrame,
    major_routes: list[str],
) -> dict[str, Any]:
    """Aggregated order lifecycle stage timelines (purchase -> approval -> handoff -> promise -> delivery)."""
    # 1. Stage distribution profiles by (route_group, outcome)
    combined = pd.concat(
        [
            test_df.assign(
                outcome_group=np.where(test_df["y"] == 1, "Late", "On time"),
            ),
            overdue_test_df.assign(outcome_group="Already overdue"),
        ],
        ignore_index=True,
    )
    combined["approval_d"] = combined["approval_lag_hours"].clip(lower=0.0) / 24.0
    combined["handling_d"] = combined["handling_lag_hours"].clip(lower=0.0) / 24.0
    combined["purchase_to_handoff_d"] = combined["purchase_to_handoff_days"].clip(lower=0.0)
    combined["handoff_to_promised_d"] = combined["slack_days"]
    combined["handoff_to_delivered_d"] = combined["transit_days"]
    combined["purchase_to_delivered_d"] = (
        combined["delivered_day"] - combined["purchase_day"]
    ).dt.days

    def _stage_summary(grp: pd.DataFrame, label: str, route: str) -> dict[str, Any]:
        return {
            "route": route,
            "outcome": label,
            "orders": int(len(grp)),
            "stages": {
                "purchase_to_approval_days": _quantiles_dict(grp["approval_d"], 2),
                "approval_to_handoff_days": _quantiles_dict(grp["handling_d"], 2),
                "purchase_to_handoff_days": _quantiles_dict(grp["purchase_to_handoff_d"], 2),
                "handoff_to_promised_slack_days": _quantiles_dict(grp["handoff_to_promised_d"], 1),
                "handoff_to_delivered_transit_days": _quantiles_dict(
                    grp["handoff_to_delivered_d"], 1
                ),
                "purchase_to_delivered_days": _quantiles_dict(grp["purchase_to_delivered_d"], 1),
                "delay_past_promise_days": _quantiles_dict(grp["delay_days"], 1),
            },
        }

    profiles: list[dict[str, Any]] = []
    for outcome in ("On time", "Late", "Already overdue"):
        sub_o = combined[combined["outcome_group"] == outcome]
        if not sub_o.empty:
            profiles.append(_stage_summary(sub_o, outcome, "ALL"))
        for route in [*major_routes, "Other"]:
            sub_r = sub_o[sub_o["route_group"] == route]
            if len(sub_r) >= 10:
                profiles.append(_stage_summary(sub_r, outcome, route))

    # 2. Risk-tier median lifecycle templates (aggregate cohort medians, NO raw records)
    risk_bins = [0.0, 0.02, 0.05, 0.10, 0.20, 1.01]
    risk_labels = [
        "Very Low (0-2%)",
        "Low (2-5%)",
        "Moderate (5-10%)",
        "Elevated (10-20%)",
        "High (20%+)",
    ]
    t_copy = test_df.copy()
    t_copy["risk_tier"] = pd.cut(
        t_copy["p_model"], bins=risk_bins, labels=risk_labels, include_lowest=True, right=False
    )
    risk_tier_timelines: list[dict[str, Any]] = []
    for tier in risk_labels:
        grp = t_copy[t_copy["risk_tier"] == tier]
        if grp.empty:
            continue
        p2h = float(grp["purchase_to_handoff_days"].clip(lower=0.0).median())
        slack_m = float(grp["slack_days"].median())
        transit_m = float(grp["transit_days"].median())
        app_m = float(grp["approval_lag_hours"].clip(lower=0.0).median()) / 24.0
        risk_tier_timelines.append(
            {
                "risk_tier": tier,
                "orders": int(len(grp)),
                "late_orders": int(grp["y"].sum()),
                "observed_late_rate_pct": round(float(grp["y"].mean()) * 100.0, 2),
                "mean_pred_risk_pct": round(float(grp["p_model"].mean()) * 100.0, 2),
                "median_purchase_to_approval_days": round(app_m, 2),
                "median_purchase_to_handoff_days": round(p2h, 2),
                "median_handoff_to_promised_days": round(slack_m, 1),
                "median_handoff_to_delivered_days": round(transit_m, 1),
                "median_multi_seller_pct": round(float(grp["is_multi_seller"].mean()) * 100.0, 2),
                "typical_buffer_remaining_days": round(slack_m - transit_m, 1),
            }
        )

    # 3. Daily aggregated stage sums for dynamic timeline filtering by (date, route, scope)
    dates = sorted(test_df["handoff_day"].dt.strftime("%Y-%m-%d").unique().tolist())
    routes = [*major_routes, "Other"]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    route_to_idx = {r: i for i, r in enumerate(routes)}
    dt_work = pd.DataFrame(
        {
            "d_idx": test_df["handoff_day"].dt.strftime("%Y-%m-%d").map(date_to_idx).astype(int),
            "r_idx": test_df["route_group"].map(route_to_idx).astype(int),
            "same_state": test_df["is_same_state"].astype(int),
            "app_d": test_df["approval_lag_hours"].clip(lower=0.0).fillna(0.0) / 24.0,
            "hand_d": test_df["handling_lag_hours"].clip(lower=0.0).fillna(0.0) / 24.0,
            "slack_d": test_df["slack_days"].astype(float),
            "transit_d": test_df["transit_days"].astype(float),
            "is_late": test_df["y"].astype(int),
            "delay_late": np.where(test_df["y"] == 1, test_df["delay_days"].astype(float), 0.0),
        }
    )
    d_grp = (
        dt_work.groupby(["d_idx", "r_idx", "same_state"], as_index=False)
        .agg(
            n=("is_late", "size"),
            n_late=("is_late", "sum"),
            sum_app_d=("app_d", "sum"),
            sum_hand_d=("hand_d", "sum"),
            sum_slack_d=("slack_d", "sum"),
            sum_transit_d=("transit_d", "sum"),
            sum_delay_late=("delay_late", "sum"),
        )
        .sort_values(["d_idx", "r_idx", "same_state"])
    )
    daily_stage_rows = [
        [
            int(r.d_idx),
            int(r.r_idx),
            int(r.same_state),
            int(r.n),
            int(r.n_late),
            round(float(r.sum_app_d), 2),
            round(float(r.sum_hand_d), 2),
            round(float(r.sum_slack_d), 1),
            round(float(r.sum_transit_d), 1),
            round(float(r.sum_delay_late), 1),
        ]
        for r in d_grp.itertuples(index=False)
    ]

    return {
        "schema_version": 1,
        "privacy_note": (
            "Purely aggregated stage quantiles, risk-tier medians, and daily cohort sums. "
            "No individual orders, identifiers, zip codes, or raw timestamps are included."
        ),
        "stage_definitions": [
            {"stage": "Purchase", "anchor": "Day 0", "description": "Customer places order"},
            {
                "stage": "Approval",
                "anchor": "order_approved_at",
                "description": "Payment authorization completed (clipped >= 0 when recorded after handoff)",
            },
            {
                "stage": "Carrier Handoff",
                "anchor": "order_delivered_carrier_date",
                "description": "Prediction decision point (risk scored here)",
            },
            {
                "stage": "Promised Calendar Day",
                "anchor": "order_estimated_delivery_date",
                "description": "On-time includes any time on this calendar day",
            },
            {
                "stage": "Actual Delivery Day",
                "anchor": "order_delivered_customer_date",
                "description": "Outcome observed strictly post-handoff (target only)",
            },
        ],
        "profiles": profiles,
        "risk_tier_timelines": risk_tier_timelines,
        "dates": dates,
        "routes": routes,
        "daily_stage_columns": [
            "d_idx",
            "r_idx",
            "same_state",
            "n",
            "n_late",
            "sum_approval_days",
            "sum_handling_days",
            "sum_slack_days",
            "sum_transit_days",
            "sum_delay_days_late",
        ],
        "daily_stage_rows": daily_stage_rows,
    }


def write_all_artifacts(
    *,
    raw_manifest: dict[str, Any],
    etl: ETLResult,
    eda: dict[str, Any],
    training: TrainingResult,
) -> dict[str, Any]:
    """Persist compact derived artifacts and trained model bundle."""
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    test_df = training.test_scored.copy()
    route_counts = test_df["route_pair"].value_counts()
    major_routes = sorted(
        route_counts[route_counts >= MAJOR_CORRIDOR_MIN_TEST_ORDERS].index.tolist(),
        key=lambda r: int(route_counts[r]),
        reverse=True,
    )
    major_set = set(major_routes)
    test_df["route_group"] = _assign_route_group(test_df["route_pair"], major_set)

    test_start_date = pd.Timestamp(training.evaluation["split_metadata"]["test"]["handoff_start"])
    overdue_test_df = etl.orders[
        (etl.orders["cohort"] == "already_overdue_at_handoff")
        & (etl.orders["handoff_day"] >= test_start_date)
    ].copy()
    overdue_test_df["route_group"] = _assign_route_group(overdue_test_df["route_pair"], major_set)

    # Save trained model bundle
    joblib.dump(training.bundle, MODEL_ARTIFACT_PATH, compress=3)
    model_meta = {
        "file": MODEL_ARTIFACT_PATH.name,
        "size_bytes": MODEL_ARTIFACT_PATH.stat().st_size,
        "sha256": compute_sha256(MODEL_ARTIFACT_PATH),
    }

    # Build & write derived JSON files
    route_summary = _build_route_summary(test_df, overdue_test_df, major_routes)
    daily_route_bins = _build_daily_route_bins(test_df, major_routes)
    status_daily = _build_status_daily(etl.orders, major_routes, test_start_date)
    timeline_summary = _build_timeline_summary(test_df, overdue_test_df, major_routes)

    # Attach route breakdown directly to evaluation.json as well
    eval_payload = {
        **training.evaluation,
        "test_route_breakdown": route_summary["routes"],
        "snapshot_date": etl.snapshot_date.strftime("%Y-%m-%d"),
        "maturity_cutoff_date": etl.maturity_cutoff_date.strftime("%Y-%m-%d"),
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "license": SOURCE_LICENSE,
    }

    files_meta = [
        _write_json(EDA_SUMMARY_PATH, eda, compact=False),
        _write_json(EVALUATION_PATH, eval_payload, compact=False),
        _write_json(ROUTE_SUMMARY_PATH, route_summary, compact=False),
        _write_json(DAILY_ROUTE_BINS_PATH, daily_route_bins, compact=True),
        _write_json(STATUS_DAILY_PATH, status_daily, compact=True),
        _write_json(TIMELINE_SUMMARY_PATH, timeline_summary, compact=True),
    ]

    model_card = {
        "model_name": f"promise-date {training.evaluation['selected_model']} late-delivery risk classifier",
        "selected_model": training.evaluation["selected_model"],
        "selected_family": training.evaluation["selected_family"],
        "artifact": model_meta,
        "selected_calibration": training.evaluation["selected_calibration"],
        "feature_count": training.evaluation["feature_count"],
        "numeric_features": training.evaluation["numeric_features"],
        "categorical_features": training.evaluation["categorical_features"],
        "decision_point": "order_delivered_carrier_date (carrier handoff)",
        "target_definition": "1 iff delivery_calendar_date > promised_calendar_date (same-day on-time)",
        "exclusions": [
            "already_overdue_at_handoff (handoff_day > promised_day)",
            "unresolved_in_transit_or_canceled",
            "unresolved_no_handoff",
            "immature_right_censored (promised_day > snapshot_date - 28 days)",
            "excluded_timestamp_anomaly (delivered < carrier or carrier < purchase)",
            "excluded_no_items",
        ],
        "split_metadata": training.evaluation["split_metadata"],
        "test_metrics_selected_model": training.evaluation["metrics"]["selected_model"]["test"],
        "test_metrics_hgbt_calibrated": training.evaluation["metrics"]["hgbt_calibrated"]["test"],
        "test_metrics_hgbt_uncalibrated": training.evaluation["metrics"]["hgbt_uncalibrated"][
            "test"
        ],
        "test_metrics_logistic_regression": training.evaluation["metrics"]["logistic_regression"][
            "test"
        ],
        "test_metrics_slack_baseline": training.evaluation["metrics"]["slack_baseline"]["test"],
        "test_bootstrap_95ci": training.evaluation["test_bootstrap_95ci"],
        "source_sha256": raw_manifest["sha256"],
        "license": SOURCE_LICENSE,
        "attribution": SOURCE_ATTRIBUTION,
        "built_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    model_card_meta = _write_json(MODEL_CARD_PATH, model_card, compact=False)

    manifest = {
        "project": "promise-date",
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "source_page_url": SOURCE_PAGE_URL,
        "license": SOURCE_LICENSE,
        "attribution": SOURCE_ATTRIBUTION,
        "raw_archive": {
            "sha256": raw_manifest["sha256"],
            "size_bytes": raw_manifest["size_bytes"],
            "etag": raw_manifest.get("etag"),
            "last_modified": raw_manifest.get("last_modified"),
            "retrieved_at_utc": raw_manifest["retrieved_at_utc"],
            "member_count": raw_manifest["member_count"],
        },
        "snapshot_date": etl.snapshot_date.strftime("%Y-%m-%d"),
        "maturity_cutoff_date": etl.maturity_cutoff_date.strftime("%Y-%m-%d"),
        "data_time_span": {
            "eligible_handoff_start": etl.audit["eligible_summary"]["min_handoff_date"],
            "eligible_handoff_end": etl.audit["eligible_summary"]["max_handoff_date"],
            "test_handoff_start": training.evaluation["split_metadata"]["test"]["handoff_start"],
            "test_handoff_end": training.evaluation["split_metadata"]["test"]["handoff_end"],
        },
        "no_raw_records_shipped": True,
        "built_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "derived_files": files_meta,
        "model_artifacts": [model_meta, model_card_meta],
    }
    _write_json(MANIFEST_PATH, manifest, compact=False)
    return manifest
