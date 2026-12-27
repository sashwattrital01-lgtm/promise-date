"""Tests for scoring metrics, Brier decomposition, budgeted review, and binned accuracy."""

from __future__ import annotations

import json

import numpy as np

from engine.constants import EVALUATION_PATH
from engine.modeling import compute_budgeted_review, compute_ece, compute_metrics
from engine.service_core import _wilson_ci_pct, analyze


def test_brier_decomposition_identity() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=2000)
    p = np.clip(0.15 + 0.55 * y + rng.normal(0, 0.2, size=2000), 0.01, 0.99)
    metrics = compute_metrics(y, p, ref_brier=float(np.mean((y.mean() - y) ** 2)))
    decomp = metrics["brier_decomposition"]
    reconstructed = decomp["reliability"] - decomp["resolution"] + decomp["uncertainty"]
    # Brier bin-mean identity holds up to small within-bin variance
    assert abs(metrics["brier"] - reconstructed) < 0.005
    assert 0.0 <= metrics["ece"] <= 1.0
    assert 0.0 <= metrics["average_precision"] <= 1.0


def test_budgeted_review_beats_random_on_informative_scores() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    p_good = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    p_bad = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45])
    rows = compute_budgeted_review(y, p_good, p_bad, capacities_pct=(20, 40))
    r20 = rows[0]
    assert r20["model_late_caught"] == 2
    assert r20["model_recall_pct"] == 50.0
    assert r20["baseline_late_caught"] == 0
    assert r20["incremental_late_caught"] == 2
    assert rows[1]["model_recall_pct"] == 100.0


def test_compute_ece_zero_for_perfect_calibration() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    ece, bins, _ = compute_ece(y, p)
    assert ece == 0.0
    assert sum(b["count"] for b in bins) == 8


def test_offline_binned_metrics_match_exact_order_level_test_metrics() -> None:
    ev = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    exact_m = ev["metrics"]["selected_model"]["test"]
    exact_b = ev["metrics"]["slack_baseline"]["test"]
    res = analyze({})

    brier_m_binned = res["extra"]["baseline_comparison"]["slice_brier_model"]
    brier_b_binned = res["extra"]["baseline_comparison"]["slice_brier_slack"]
    ap_m_binned = res["extra"]["baseline_comparison"]["slice_ap_model"]
    ap_b_binned = res["extra"]["baseline_comparison"]["slice_ap_slack"]

    assert abs(brier_m_binned - exact_m["brier"]) < 1e-5
    assert abs(brier_b_binned - exact_b["brier"]) < 1e-5
    assert abs(ap_m_binned - exact_m["average_precision"]) < 0.005
    assert abs(ap_b_binned - exact_b["average_precision"]) < 0.005
    assert (
        res["extra"]["cohorts"]["eligible_on_time"] + res["extra"]["cohorts"]["eligible_late"]
        == exact_m["orders"]
    )

    # Selected model must improve on slack baseline in Brier and AP on held-out test
    assert exact_m["brier"] < exact_b["brier"]
    assert exact_m["average_precision"] > exact_b["average_precision"]


def test_wilson_ci_bounds() -> None:
    assert _wilson_ci_pct(0, 0) == (None, None)
    lo, hi = _wilson_ci_pct(0, 50)
    assert lo == 0.0 and 0.0 < hi < 10.0
    lo2, hi2 = _wilson_ci_pct(50, 50)
    assert 90.0 < lo2 < 100.0 and hi2 == 100.0
