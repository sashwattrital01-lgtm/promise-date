"""Offline evidence service exporting catalog() and analyze(params)."""

from __future__ import annotations

import json
import math
from datetime import date
from functools import lru_cache
from typing import Any

from engine.constants import (
    DAILY_ROUTE_BINS_PATH,
    DEFAULT_CATCH_EFFECTIVENESS,
    DEFAULT_REVIEW_CAPACITY_PCT,
    EDA_SUMMARY_PATH,
    EVALUATION_PATH,
    MANIFEST_PATH,
    REGION_LABELS,
    ROUTE_SUMMARY_PATH,
    SOURCE_ATTRIBUTION,
    SOURCE_LICENSE,
    SOURCE_NAME,
    SOURCE_PAGE_URL,
    SOURCE_URL,
    STATUS_DAILY_PATH,
    TIMELINE_SUMMARY_PATH,
)

CURVE_CAPACITIES_PCT = (5, 10, 15, 20, 25, 30, 40, 50)
SCOPE_OPTIONS = (
    {"value": "all", "label": "All shipments (intra + inter-state)"},
    {"value": "intra_state", "label": "Intra-state only"},
    {"value": "inter_state", "label": "Inter-state only"},
)


def _format_route_label(route: str) -> str:
    if route == "ALL":
        return "All routes"
    if route == "Other":
        return "Other smaller corridors"
    if "->" in route:
        orig, dest = route.split("->", 1)
        o_name = REGION_LABELS.get(orig, orig)
        d_name = REGION_LABELS.get(dest, dest)
        return f"{orig} → {dest} ({o_name} to {d_name})"
    return route


def _load_json(path: Any) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Derived artifact missing at {path}. Run `uv run --locked python -m engine.build`."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_store() -> dict[str, Any]:
    return {
        "manifest": _load_json(MANIFEST_PATH),
        "eda": _load_json(EDA_SUMMARY_PATH),
        "evaluation": _load_json(EVALUATION_PATH),
        "route_summary": _load_json(ROUTE_SUMMARY_PATH),
        "bins": _load_json(DAILY_ROUTE_BINS_PATH),
        "status": _load_json(STATUS_DAILY_PATH),
        "timeline": _load_json(TIMELINE_SUMMARY_PATH),
    }


def clear_artifact_cache() -> None:
    """Clear cached derived artifacts (useful after rebuild or in tests)."""
    _load_store.cache_clear()


def _finite_round(value: float | None, digits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _wilson_ci_pct(
    successes: int, total: int, z: float = 1.959964
) -> tuple[float | None, float | None]:
    """95% Wilson score confidence interval in percent [0, 100]."""
    if total <= 0:
        return None, None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return round(lo, 2), round(hi, 2)


def _parse_iso_date(value: Any, name: str) -> date:
    if not isinstance(value, str):
        raise ValueError(f"Control '{name}' must be an ISO date string (YYYY-MM-DD).")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Control '{name}' is not a valid ISO date: {value!r}") from exc


def _normalize_params(raw_params: dict[str, Any] | None, store: dict[str, Any]) -> dict[str, Any]:
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, dict):
        raise ValueError("params must be a dict.")

    dates = store["bins"]["dates"]
    min_date_s, max_date_s = dates[0], dates[-1]
    min_d = date.fromisoformat(min_date_s)
    max_d = date.fromisoformat(max_date_s)
    valid_routes = {"ALL", *store["bins"]["routes"]}
    valid_scopes = {opt["value"] for opt in SCOPE_OPTIONS}

    defaults = {
        "start_date": min_date_s,
        "end_date": max_date_s,
        "route": "ALL",
        "shipping_scope": "all",
        "review_capacity": DEFAULT_REVIEW_CAPACITY_PCT,
    }
    merged = {**defaults, **{k: v for k, v in raw_params.items() if v is not None}}

    start_d = _parse_iso_date(merged["start_date"], "start_date")
    end_d = _parse_iso_date(merged["end_date"], "end_date")
    if start_d < min_d or start_d > max_d:
        raise ValueError(f"start_date {start_d} outside available test window [{min_d}, {max_d}].")
    if end_d < min_d or end_d > max_d:
        raise ValueError(f"end_date {end_d} outside available test window [{min_d}, {max_d}].")
    if start_d > end_d:
        raise ValueError(f"start_date ({start_d}) must be <= end_date ({end_d}).")

    route = str(merged["route"])
    if route not in valid_routes:
        raise ValueError(f"Unknown route {route!r}. Expected one of {sorted(valid_routes)}.")

    scope = str(merged["shipping_scope"])
    if scope not in valid_scopes:
        raise ValueError(
            f"Unknown shipping_scope {scope!r}. Expected one of {sorted(valid_scopes)}."
        )

    cap_raw = merged["review_capacity"]
    if isinstance(cap_raw, bool) or not isinstance(cap_raw, (int, float)):
        raise ValueError("review_capacity must be a number between 5 and 50.")
    cap_f = float(cap_raw)
    if not math.isfinite(cap_f) or cap_f < 5.0 or cap_f > 50.0:
        raise ValueError(f"review_capacity ({cap_f}) must be finite and within [5, 50].")

    return {
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "route": route,
        "shipping_scope": scope,
        "review_capacity": int(cap_f) if cap_f.is_integer() else round(cap_f, 1),
    }


def _binned_average_precision(bin_n: list[int], bin_late: list[int], num_bins: int) -> float | None:
    """Compute step-wise PR-AUC over probability bins in descending score order."""
    total_pos = sum(bin_late)
    total_n = sum(bin_n)
    if total_n == 0 or total_pos == 0 or total_pos == total_n:
        return None
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    for b in range(num_bins - 1, -1, -1):
        n_b = bin_n[b]
        if n_b == 0:
            continue
        pos_b = bin_late[b]
        tp += pos_b
        fp += n_b - pos_b
        recall = tp / total_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def _binned_top_k_review(
    bin_n: list[int],
    bin_late: list[int],
    num_bins: int,
    capacity_pct: float,
) -> dict[str, Any]:
    """Compute top-K% budgeted review from probability bins with fractional tie-split."""
    total_n = sum(bin_n)
    total_late = sum(bin_late)
    if total_n == 0:
        return {
            "capacity_pct": capacity_pct,
            "reviewed_orders": 0,
            "risk_threshold_pct": None,
            "late_caught": 0.0,
            "recall_pct": None,
            "precision_pct": None,
            "lift": None,
        }
    target_k = max(1.0, total_n * capacity_pct / 100.0)
    target_k = min(target_k, float(total_n))
    remaining = target_k
    caught = 0.0
    cutoff_bin = 0
    for b in range(num_bins - 1, -1, -1):
        n_b = bin_n[b]
        if n_b == 0:
            continue
        if n_b <= remaining:
            caught += bin_late[b]
            remaining -= n_b
            cutoff_bin = b
            if remaining <= 1e-9:
                break
        else:
            frac = remaining / n_b
            caught += bin_late[b] * frac
            cutoff_bin = b
            remaining = 0.0
            break

    recall_pct = (caught / total_late * 100.0) if total_late > 0 else None
    prec_pct = caught / target_k * 100.0
    base_rate = total_late / total_n
    lift = (caught / target_k) / base_rate if base_rate > 0 else None
    return {
        "capacity_pct": capacity_pct,
        "reviewed_orders": int(round(target_k)),
        "risk_threshold_pct": round(cutoff_bin / num_bins * 100.0, 2),
        "late_caught": round(caught, 1),
        "recall_pct": _finite_round(recall_pct, 2),
        "precision_pct": _finite_round(prec_pct, 2),
        "lift": _finite_round(lift, 2),
    }


def _binned_ece_and_reliability(
    bin_n: list[int],
    bin_late: list[int],
    bin_sum_p: list[float],
    num_bins: int,
    coarse_bins: int = 10,
) -> tuple[float | None, list[dict[str, Any]], dict[str, float | None]]:
    """Collapse fine probability bins into 10 reliability bins, ECE, and Brier decomposition."""
    total_n = sum(bin_n)
    total_late = sum(bin_late)
    if total_n == 0:
        return None, [], {"reliability": None, "resolution": None, "uncertainty": None}

    group_size = num_bins // coarse_bins
    base_rate = total_late / total_n
    ece = 0.0
    rel = 0.0
    res = 0.0
    bins_out: list[dict[str, Any]] = []
    for g in range(coarse_bins):
        lo_idx = g * group_size
        hi_idx = num_bins if g == coarse_bins - 1 else (g + 1) * group_size
        n_g = sum(bin_n[lo_idx:hi_idx])
        late_g = sum(bin_late[lo_idx:hi_idx])
        sp_g = sum(bin_sum_p[lo_idx:hi_idx])
        lo_pct = int(round(lo_idx / num_bins * 100))
        hi_pct = int(round(hi_idx / num_bins * 100))
        if n_g == 0:
            bins_out.append(
                {
                    "bin": f"{lo_pct}-{hi_pct}%",
                    "count": 0,
                    "mean_pred_pct": None,
                    "observed_rate_pct": None,
                }
            )
            continue
        p_bar = sp_g / n_g
        y_bar = late_g / n_g
        w = n_g / total_n
        ece += w * abs(y_bar - p_bar)
        rel += w * (p_bar - y_bar) ** 2
        res += w * (y_bar - base_rate) ** 2
        bins_out.append(
            {
                "bin": f"{lo_pct}-{hi_pct}%",
                "count": int(n_g),
                "mean_pred_pct": round(p_bar * 100.0, 2),
                "observed_rate_pct": round(y_bar * 100.0, 2),
            }
        )
    uncertainty = base_rate * (1.0 - base_rate)
    return (
        ece,
        bins_out,
        {
            "reliability": round(rel, 6),
            "resolution": round(res, 6),
            "uncertainty": round(uncertainty, 6),
        },
    )


def _scope_matches(same_state: int, scope: str) -> bool:
    if scope == "all":
        return True
    if scope == "intra_state":
        return same_state == 1
    return same_state == 0


def _aggregate_status_slice(
    status: dict[str, Any], start_date: str, end_date: str, route: str, scope: str
) -> tuple[dict[str, int], dict[str, int]]:
    """Aggregate excluded & eligible cohorts for the filtered window."""
    dates = status["dates"]
    routes = status["routes"]
    r_target = None if route == "ALL" else routes.index(route)
    cols = status["columns"][3:]
    totals = {c: 0 for c in cols}
    overdue_by_route: dict[str, int] = {}
    overdue_pos = cols.index("already_overdue_at_handoff") + 3

    for row in status["rows"]:
        d_s = dates[row[0]]
        if d_s < start_date or d_s > end_date:
            continue
        if r_target is not None and row[1] != r_target:
            continue
        if not _scope_matches(row[2], scope):
            continue
        for i, c in enumerate(cols):
            totals[c] += row[i + 3]
        r_name = routes[row[1]]
        overdue_by_route[r_name] = overdue_by_route.get(r_name, 0) + row[overdue_pos]

    totals["global_unresolved_no_handoff"] = int(status["global_unresolved_no_handoff"])
    return totals, overdue_by_route


def build_timeline_payload(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return filtered order lifecycle timeline summary, daily stage trend, and risk tiers."""
    store = _load_store()
    norm = _normalize_params(params, store)
    tl = store["timeline"]
    dates = tl["dates"]
    routes = tl["routes"]
    r_target = None if norm["route"] == "ALL" else routes.index(norm["route"])

    daily_points = []
    tot_n = 0
    tot_late = 0
    sum_app = 0.0
    sum_hand = 0.0
    sum_slack = 0.0
    sum_transit = 0.0
    sum_delay_late = 0.0

    by_day: dict[str, list[float]] = {}
    for row in tl["daily_stage_rows"]:
        d_s = dates[row[0]]
        if d_s < norm["start_date"] or d_s > norm["end_date"]:
            continue
        if r_target is not None and row[1] != r_target:
            continue
        if not _scope_matches(row[2], norm["shipping_scope"]):
            continue
        acc = by_day.setdefault(d_s, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for i in range(7):
            acc[i] += row[i + 3]
        tot_n += int(row[3])
        tot_late += int(row[4])
        sum_app += row[5]
        sum_hand += row[6]
        sum_slack += row[7]
        sum_transit += row[8]
        sum_delay_late += row[9]

    for d_s in sorted(by_day):
        n_d, n_late_d, s_app, s_hand, s_slack, s_tr, s_del = by_day[d_s]
        if n_d <= 0:
            continue
        daily_points.append(
            {
                "date": d_s,
                "orders": int(n_d),
                "late_orders": int(n_late_d),
                "avg_approval_days": round(s_app / n_d, 2),
                "avg_handling_days": round(s_hand / n_d, 2),
                "avg_slack_days": round(s_slack / n_d, 1),
                "avg_transit_days": round(s_tr / n_d, 1),
                "avg_delay_days_if_late": round(s_del / n_late_d, 1) if n_late_d > 0 else None,
            }
        )

    route_key = norm["route"]
    selected_profiles = [p for p in tl["profiles"] if p["route"] == route_key]
    if not selected_profiles:
        selected_profiles = [p for p in tl["profiles"] if p["route"] == "ALL"]

    return {
        "filters": norm,
        "privacy_note": tl["privacy_note"],
        "stage_definitions": tl["stage_definitions"],
        "filtered_stage_means": {
            "orders": tot_n,
            "late_orders": tot_late,
            "avg_approval_days": round(sum_app / tot_n, 2) if tot_n else None,
            "avg_handling_days": round(sum_hand / tot_n, 2) if tot_n else None,
            "avg_purchase_to_handoff_days": (
                round((sum_app + sum_hand) / tot_n, 2) if tot_n else None
            ),
            "avg_slack_days": round(sum_slack / tot_n, 1) if tot_n else None,
            "avg_transit_days": round(sum_transit / tot_n, 1) if tot_n else None,
            "avg_buffer_days": round((sum_slack - sum_transit) / tot_n, 1) if tot_n else None,
            "avg_delay_days_if_late": round(sum_delay_late / tot_late, 1) if tot_late else None,
        },
        "outcome_profiles": selected_profiles,
        "risk_tier_timelines": tl["risk_tier_timelines"],
        "daily_stage_trend": daily_points,
    }


def catalog() -> dict[str, Any]:
    """Return service catalog metadata and interactive control definitions."""
    store = _load_store()
    manifest = store["manifest"]
    eval_data = store["evaluation"]
    dates = store["bins"]["dates"]
    routes = ["ALL", *store["bins"]["routes"]]
    span = manifest["data_time_span"]
    sel_name = eval_data.get("selected_model", "selected_model")
    sel_cal = eval_data.get("selected_calibration", "none")

    return {
        "title": "Promise Date — Brazilian E-Commerce Delivery Risk",
        "description": (
            f"At carrier handoff, estimate probability of customer delivery after the promised calendar day "
            f"(on-time includes any time on the promised date). Held-out evaluation spans "
            f"{span['test_handoff_start']} to {span['test_handoff_end']} (matured eligible orders: "
            f"{span['eligible_handoff_start']} to {span['eligible_handoff_end']} overall; "
            f"snapshot {manifest['snapshot_date']}, CC BY-NC-SA 4.0)."
        ),
        "source": f"{SOURCE_NAME} — Public Kaggle ZIP (aggregated derived evidence only)",
        "source_url": SOURCE_URL,
        "snapshot": (
            f"Snapshot {manifest['snapshot_date']} | Maturity cutoff {manifest['maturity_cutoff_date']} "
            f"| Model {sel_name} (calibration: {sel_cal})"
        ),
        "methods": [
            "Strict one-row-per-order ETL aggregating multi-item, multi-seller (up to 5 sellers), product dimension, payment, and zip-prefix median haversine distance tables.",
            "Calendar-day target: late iff delivered calendar date > promised calendar date. Olist estimated timestamps are all 00:00:00, so same-day deliveries are correctly treated as on-time.",
            "Operational separation: already-overdue-at-handoff orders, unresolved/in-transit/canceled orders, immature right-censored orders (promised > snapshot - 28d), and timestamp anomalies are reported separately and excluded from training and scoring.",
            "Purged chronological train/validation/test splits using a 28-day promised-date maturity buffer at each boundary; features use only pre-handoff information plus stationary label-free 14d/60d surge and route-share ratios (reviews and final status strictly excluded).",
            "Out-of-sample model and calibration selection (HGBT and L2 Logistic Regression across uncalibrated, train 5-fold OOF Platt/isotonic, and validation 5-fold CV Platt/isotonic) by validation Brier score against a single-feature slack-days logistic baseline.",
            "Offline service operates on compact aggregated (date, route, scope, 1,000-bin probability) counts and sums — zero raw records, IDs, or network calls per request.",
        ],
        "controls": [
            {
                "key": "start_date",
                "label": "Handoff Start Date",
                "type": "date",
                "min": dates[0],
                "max": dates[-1],
                "default": dates[0],
            },
            {
                "key": "end_date",
                "label": "Handoff End Date",
                "type": "date",
                "min": dates[0],
                "max": dates[-1],
                "default": dates[-1],
            },
            {
                "key": "route",
                "label": "Corridor (Seller → Customer Region)",
                "type": "select",
                "options": [{"value": r, "label": _format_route_label(r)} for r in routes],
                "default": "ALL",
            },
            {
                "key": "shipping_scope",
                "label": "Shipping Scope",
                "type": "select",
                "options": list(SCOPE_OPTIONS),
                "default": "all",
            },
            {
                "key": "review_capacity",
                "label": "Review Capacity",
                "type": "range",
                "min": 5,
                "max": 50,
                "step": 5,
                "default": DEFAULT_REVIEW_CAPACITY_PCT,
                "unit": "%",
            },
        ],
    }


def analyze(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate delivery risk, baseline comparison, daily trend, route breakdown, and review budget."""
    store = _load_store()
    norm = _normalize_params(params, store)
    bins_data = store["bins"]
    num_bins = int(bins_data["num_prob_bins"])
    dates = bins_data["dates"]
    routes = bins_data["routes"]
    eval_data = store["evaluation"]
    manifest = store["manifest"]

    start_s = norm["start_date"]
    end_s = norm["end_date"]
    route_filter = norm["route"]
    scope_filter = norm["shipping_scope"]
    cap_pct = float(norm["review_capacity"])
    r_target = None if route_filter == "ALL" else routes.index(route_filter)

    # Accumulators for model bins
    m_bin_n = [0] * num_bins
    m_bin_late = [0] * num_bins
    m_bin_sum_p = [0.0] * num_bins
    sum_brier_m = 0.0
    sum_slack = 0.0
    sum_transit = 0.0
    sum_delay_late = 0.0

    daily_acc: dict[str, list[float]] = {}
    route_m_n: dict[int, list[int]] = {}
    route_m_late: dict[int, list[int]] = {}
    route_m_sum_p: dict[int, float] = {}
    route_m_sum_brier: dict[int, float] = {}
    route_m_slack: dict[int, float] = {}
    route_m_transit: dict[int, float] = {}

    for row in bins_data["model_rows"]:
        d_s = dates[row[0]]
        if d_s < start_s or d_s > end_s:
            continue
        r_idx = row[1]
        if r_target is not None and r_idx != r_target:
            continue
        if not _scope_matches(row[2], scope_filter):
            continue
        b_idx, n_val, late_val = row[3], row[4], row[5]
        sp, sb, ss, st, sd = row[6], row[7], row[8], row[9], row[10]

        m_bin_n[b_idx] += n_val
        m_bin_late[b_idx] += late_val
        m_bin_sum_p[b_idx] += sp
        sum_brier_m += sb
        sum_slack += ss
        sum_transit += st
        sum_delay_late += sd

        d_acc = daily_acc.setdefault(d_s, [0.0, 0.0, 0.0])
        d_acc[0] += n_val
        d_acc[1] += late_val
        d_acc[2] += sp

        if r_idx not in route_m_n:
            route_m_n[r_idx] = [0] * num_bins
            route_m_late[r_idx] = [0] * num_bins
            route_m_sum_p[r_idx] = 0.0
            route_m_sum_brier[r_idx] = 0.0
            route_m_slack[r_idx] = 0.0
            route_m_transit[r_idx] = 0.0
        route_m_n[r_idx][b_idx] += n_val
        route_m_late[r_idx][b_idx] += late_val
        route_m_sum_p[r_idx] += sp
        route_m_sum_brier[r_idx] += sb
        route_m_slack[r_idx] += ss
        route_m_transit[r_idx] += st

    # Accumulators for slack baseline bins
    b_bin_n = [0] * num_bins
    b_bin_late = [0] * num_bins
    b_bin_sum_p = [0.0] * num_bins
    sum_brier_b = 0.0
    route_b_sum_brier: dict[int, float] = {}
    route_b_sum_p: dict[int, float] = {}

    for row in bins_data["baseline_rows"]:
        d_s = dates[row[0]]
        if d_s < start_s or d_s > end_s:
            continue
        r_idx = row[1]
        if r_target is not None and r_idx != r_target:
            continue
        if not _scope_matches(row[2], scope_filter):
            continue
        b_idx, n_val, late_val, sp, sb = row[3], row[4], row[5], row[6], row[7]
        b_bin_n[b_idx] += n_val
        b_bin_late[b_idx] += late_val
        b_bin_sum_p[b_idx] += sp
        sum_brier_b += sb
        route_b_sum_brier[r_idx] = route_b_sum_brier.get(r_idx, 0.0) + sb
        route_b_sum_p[r_idx] = route_b_sum_p.get(r_idx, 0.0) + sp

    cohorts, overdue_by_route = _aggregate_status_slice(
        store["status"], start_s, end_s, route_filter, scope_filter
    )
    timeline_payload = build_timeline_payload(norm)

    total_n = sum(m_bin_n)
    total_late = sum(m_bin_late)

    # Empty slice handling (valid filter combination with zero eligible orders)
    if total_n == 0:
        empty_note = (
            f"No eligible matured orders match {start_s} to {end_s}, route={route_filter}, "
            f"scope={scope_filter}. Excluded cohorts in this slice: "
            f"{cohorts['already_overdue_at_handoff']} already overdue, "
            f"{cohorts['unresolved_in_transit_or_canceled']} unresolved, "
            f"{cohorts['immature_right_censored']} immature."
        )
        return {
            "metrics": [
                {
                    "label": "Brier Score",
                    "value": None,
                    "unit": "",
                    "detail": "No eligible orders in slice",
                },
                {
                    "label": "Average Precision",
                    "value": None,
                    "unit": "",
                    "detail": "No eligible orders in slice",
                },
                {
                    "label": f"Late Recall @ {norm['review_capacity']}% Review",
                    "value": None,
                    "unit": "%",
                    "detail": "No eligible orders in slice",
                },
                {
                    "label": "Calibration Error (ECE)",
                    "value": None,
                    "unit": "%",
                    "detail": "No eligible orders in slice",
                },
            ],
            "chart": {
                "title": "Daily Measured vs Predicted Late Delivery Rate",
                "unit": "%",
                "a": "Measured",
                "b": "Predicted",
                "points": [],
            },
            "rows": [],
            "note": empty_note,
            "extra": {
                "filters": norm,
                "cohorts": cohorts,
                "budgeted_review": {"selected": None, "curve": []},
                "calibration": {
                    "method": eval_data["selected_calibration"],
                    "reliability_bins": [],
                },
                "baseline_comparison": None,
                "timeline": timeline_payload,
                "data_provenance": {
                    "source_name": SOURCE_NAME,
                    "source_url": SOURCE_URL,
                    "source_page_url": SOURCE_PAGE_URL,
                    "license": SOURCE_LICENSE,
                    "attribution": SOURCE_ATTRIBUTION,
                    "snapshot_date": manifest["snapshot_date"],
                    "maturity_cutoff_date": manifest["maturity_cutoff_date"],
                    "no_raw_records_shipped": True,
                },
            },
        }

    # Core filtered metrics
    measured_rate = total_late / total_n
    mean_pred_m = sum(m_bin_sum_p) / total_n
    mean_pred_b = sum(b_bin_sum_p) / total_n
    brier_m = sum_brier_m / total_n
    brier_b = sum_brier_b / total_n
    bss_vs_slack = (1.0 - brier_m / brier_b) if brier_b > 0 else None
    prevalence_brier = measured_rate * (1.0 - measured_rate)
    bss_vs_prev = (1.0 - brier_m / prevalence_brier) if prevalence_brier > 0 else None

    ap_m = _binned_average_precision(m_bin_n, m_bin_late, num_bins)
    ap_b = _binned_average_precision(b_bin_n, b_bin_late, num_bins)

    ece_m, rel_bins_m, decomp_m = _binned_ece_and_reliability(
        m_bin_n, m_bin_late, m_bin_sum_p, num_bins
    )
    ece_b, _, _ = _binned_ece_and_reliability(b_bin_n, b_bin_late, b_bin_sum_p, num_bins)

    rev_m = _binned_top_k_review(m_bin_n, m_bin_late, num_bins, cap_pct)
    rev_b = _binned_top_k_review(b_bin_n, b_bin_late, num_bins, cap_pct)
    incr_caught = round(rev_m["late_caught"] - rev_b["late_caught"], 1)
    recall_gain_pp = (
        round(rev_m["recall_pct"] - rev_b["recall_pct"], 2)
        if (rev_m["recall_pct"] is not None and rev_b["recall_pct"] is not None)
        else None
    )
    est_prevented = round(rev_m["late_caught"] * DEFAULT_CATCH_EFFECTIVENESS, 1)

    review_curve = []
    for cap in CURVE_CAPACITIES_PCT:
        rm = _binned_top_k_review(m_bin_n, m_bin_late, num_bins, float(cap))
        rb = _binned_top_k_review(b_bin_n, b_bin_late, num_bins, float(cap))
        review_curve.append(
            {
                "capacity_pct": cap,
                "reviewed_orders": rm["reviewed_orders"],
                "risk_threshold_pct": rm["risk_threshold_pct"],
                "model_late_caught": rm["late_caught"],
                "model_recall_pct": rm["recall_pct"],
                "model_precision_pct": rm["precision_pct"],
                "model_lift": rm["lift"],
                "baseline_late_caught": rb["late_caught"],
                "baseline_recall_pct": rb["recall_pct"],
                "incremental_late_caught": round(rm["late_caught"] - rb["late_caught"], 1),
                "estimated_prevented_late": round(
                    rm["late_caught"] * DEFAULT_CATCH_EFFECTIVENESS, 1
                ),
            }
        )

    # Daily measured vs predicted chart (no gap fabrication)
    chart_points = []
    for d_s in sorted(daily_acc):
        n_d, late_d, sp_d = daily_acc[d_s]
        n_i = int(round(n_d))
        late_i = int(round(late_d))
        if n_i <= 0:
            continue
        lo_ci, hi_ci = _wilson_ci_pct(late_i, n_i)
        chart_points.append(
            {
                "x": d_s,
                "a": round(late_i / n_i * 100.0, 2),
                "b": round(sp_d / n_i * 100.0, 2),
                "lo": lo_ci,
                "hi": hi_ci,
            }
        )

    # Route breakdown rows (flat dicts, consistent human-readable keys, primitives only)
    rows: list[dict[str, Any]] = []
    for r_idx, rn_bins in route_m_n.items():
        n_r = sum(rn_bins)
        if n_r <= 0:
            continue
        late_r = sum(route_m_late[r_idx])
        r_name = routes[r_idx]
        meas_r = late_r / n_r * 100.0
        pred_r = route_m_sum_p[r_idx] / n_r * 100.0
        brier_r = route_m_sum_brier[r_idx] / n_r
        brier_br = route_b_sum_brier.get(r_idx, 0.0) / n_r
        ap_r = _binned_average_precision(rn_bins, route_m_late[r_idx], num_bins)
        avg_slack_r = route_m_slack[r_idx] / n_r
        avg_transit_r = route_m_transit[r_idx] / n_r
        ov_r = overdue_by_route.get(r_name, 0)

        if n_r < 30:
            action = "Low sample"
        elif pred_r >= mean_pred_m * 100.0 * 1.25 or meas_r >= measured_rate * 100.0 * 1.25:
            action = "Prioritize review"
        elif pred_r >= mean_pred_m * 100.0 * 0.85:
            action = "Standard watch"
        else:
            action = "Baseline flow"

        rows.append(
            {
                "Route": r_name,
                "Orders": int(n_r),
                "Late Orders": int(late_r),
                "Measured Late %": round(meas_r, 2),
                "Predicted Risk %": round(pred_r, 2),
                "Brier Score": round(brier_r, 5),
                "Slack Brier": round(brier_br, 5),
                "AP": _finite_round(ap_r, 3),
                "Avg Slack (d)": round(avg_slack_r, 1),
                "Avg Transit (d)": round(avg_transit_r, 1),
                "Already Overdue": int(ov_r),
                "Review Priority": action,
            }
        )
    rows.sort(key=lambda r: r["Orders"], reverse=True)

    # Exactly 4 metrics
    brier_delta_pct = round((brier_m - brier_b) / brier_b * 100.0, 1) if brier_b > 0 else None
    ap_detail = (
        f"Slack baseline AP {ap_b:.3f} (delta {ap_m - ap_b:+.3f}) | base late rate {measured_rate * 100:.2f}%"
        if (ap_m is not None and ap_b is not None)
        else f"Undefined for single-class slice ({total_late} late / {total_n} orders)"
    )
    recall_detail = (
        f"{rev_m['late_caught']:.0f}/{total_late} late caught ({rev_m['reviewed_orders']} reviewed) "
        f"| {incr_caught:+.1f} vs slack baseline ({recall_gain_pp:+.1f} pp) | lift {rev_m['lift']:.2f}x"
        if rev_m["recall_pct"] is not None and rev_m["lift"] is not None
        else f"No late orders in slice ({rev_m['reviewed_orders']} orders reviewed)"
    )

    metrics = [
        {
            "label": "Brier Score",
            "value": round(brier_m, 5),
            "unit": "",
            "detail": (
                f"Slack baseline {brier_b:.5f} ({brier_delta_pct:+.1f}% vs baseline, "
                f"BSS {bss_vs_slack:+.3f}) | n={total_n:,}"
                if (brier_delta_pct is not None and bss_vs_slack is not None)
                else f"n={total_n:,} eligible matured orders"
            ),
        },
        {
            "label": "Average Precision",
            "value": _finite_round(ap_m, 4),
            "unit": "",
            "detail": ap_detail,
        },
        {
            "label": f"Late Recall @ {norm['review_capacity']}% Review",
            "value": rev_m["recall_pct"],
            "unit": "%",
            "detail": recall_detail,
        },
        {
            "label": "Calibration Error (ECE)",
            "value": round(ece_m * 100.0, 2) if ece_m is not None else None,
            "unit": "%",
            "detail": (
                f"Predicted {mean_pred_m * 100:.2f}% vs measured {measured_rate * 100:.2f}% "
                f"| slack baseline ECE {ece_b * 100:.2f}%"
                if ece_b is not None
                else f"Predicted {mean_pred_m * 100:.2f}% vs measured {measured_rate * 100:.2f}%"
            ),
        },
    ]

    note = (
        f"Units: delay rates, recall, and ECE in % (0-100); Brier and AP dimensionless [0,1]; "
        f"durations in calendar days. Slice covers {total_n:,} matured eligible orders "
        f"({total_late:,} late; on-time includes any time on promised calendar day) from "
        f"{start_s} to {end_s}. Excluded from scoring: "
        f"{cohorts['already_overdue_at_handoff']:,} already overdue at handoff, "
        f"{cohorts['unresolved_in_transit_or_canceled']:,} unresolved/in-transit/canceled, "
        f"{cohorts['immature_right_censored']:,} immature (promised after {manifest['maturity_cutoff_date']}), "
        f"{cohorts['excluded_timestamp_anomaly']:,} timestamp anomalies, and "
        f"{cohorts['global_unresolved_no_handoff']:,} global orders with no carrier handoff. "
        f"Simulated prevented late ({est_prevented:.1f}) assumes {int(DEFAULT_CATCH_EFFECTIVENESS * 100)}% "
        f"intervention effectiveness (illustrative). Aggregated derived evidence only — no raw records."
    )

    extra = {
        "filters": norm,
        "cohorts": cohorts,
        "budgeted_review": {
            "catch_effectiveness_assumption": DEFAULT_CATCH_EFFECTIVENESS,
            "selected": {
                **rev_m,
                "baseline_late_caught": rev_b["late_caught"],
                "baseline_recall_pct": rev_b["recall_pct"],
                "baseline_precision_pct": rev_b["precision_pct"],
                "incremental_late_caught": incr_caught,
                "recall_gain_pp": recall_gain_pp,
                "estimated_prevented_late": est_prevented,
            },
            "curve": review_curve,
        },
        "calibration": {
            "selected_model": eval_data.get("selected_model"),
            "method": eval_data.get("selected_calibration"),
            "ece_model_pct": round(ece_m * 100.0, 2) if ece_m is not None else None,
            "ece_baseline_pct": round(ece_b * 100.0, 2) if ece_b is not None else None,
            "mean_pred_pct": round(mean_pred_m * 100.0, 2),
            "measured_rate_pct": round(measured_rate * 100.0, 2),
            "brier_decomposition": decomp_m,
            "reliability_bins": rel_bins_m,
        },
        "baseline_comparison": {
            "slice_brier_model": round(brier_m, 6),
            "slice_brier_slack": round(brier_b, 6),
            "slice_bss_vs_slack": _finite_round(bss_vs_slack, 4),
            "slice_bss_vs_prevalence": _finite_round(bss_vs_prev, 4),
            "slice_ap_model": _finite_round(ap_m, 4),
            "slice_ap_slack": _finite_round(ap_b, 4),
            "slice_mean_pred_slack_pct": round(mean_pred_b * 100.0, 2),
            "full_test_reference": {
                "selected_model": eval_data["metrics"]["selected_model"]["test"],
                "slack_baseline": eval_data["metrics"]["slack_baseline"]["test"],
                "logistic_regression": eval_data["metrics"]["logistic_regression"]["test"],
                "hgbt_uncalibrated": eval_data["metrics"]["hgbt_uncalibrated"]["test"],
                "hgbt_calibrated": eval_data["metrics"]["hgbt_calibrated"]["test"],
                "bootstrap_95ci": eval_data["test_bootstrap_95ci"],
            },
        },
        "timeline": timeline_payload,
        "data_provenance": {
            "source_name": SOURCE_NAME,
            "source_url": SOURCE_URL,
            "source_page_url": SOURCE_PAGE_URL,
            "license": SOURCE_LICENSE,
            "attribution": SOURCE_ATTRIBUTION,
            "snapshot_date": manifest["snapshot_date"],
            "maturity_cutoff_date": manifest["maturity_cutoff_date"],
            "raw_zip_sha256": manifest["raw_archive"]["sha256"],
            "no_raw_records_shipped": True,
        },
    }

    return {
        "metrics": metrics,
        "chart": {
            "title": "Daily Measured vs Predicted Late Delivery Rate",
            "unit": "%",
            "a": "Measured",
            "b": "Predicted",
            "points": chart_points,
        },
        "rows": rows,
        "note": note,
        "extra": extra,
    }
