"""Tests for temporal splitting, maturity purge gaps, and causal feature safety."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from engine.constants import EVALUATION_PATH
from engine.features import (
    ALL_MODEL_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    _compute_trailing_volume,
    make_temporal_splits,
)


def test_model_features_exclude_all_forbidden_leakage_columns() -> None:
    overlap = set(ALL_MODEL_FEATURES) & FORBIDDEN_LEAKAGE_COLUMNS
    assert not overlap, f"Leakage columns present: {overlap}"
    # No post-handoff timing columns
    for col in ALL_MODEL_FEATURES:
        assert "delivered_customer" not in col
        assert "review" not in col
        assert "delay_days" not in col
        assert "transit_days" not in col


def test_trailing_volume_is_strictly_causal() -> None:
    days = pd.Series(
        pd.to_datetime(
            [
                "2018-01-01",
                "2018-01-01",
                "2018-01-02",
                "2018-01-03",
                "2018-01-20",  # outside 14d window of 2018-01-03
            ]
        )
    )
    vols = _compute_trailing_volume(days, window_days=14)
    # Day 1 sees 0 prior orders (never itself!)
    assert vols[0] == 0.0
    assert vols[1] == 0.0
    # Day 2 sees only day 1 (2 orders)
    assert vols[2] == 2.0
    # Day 3 sees day 1 + day 2 (3 orders)
    assert vols[3] == 3.0
    # Day 20 sees only orders in [Jan 6, Jan 19] = 0
    assert vols[4] == 0.0

    # Changing a future day cannot alter earlier rows
    days_future = pd.concat(
        [days, pd.Series(pd.to_datetime(["2018-01-20"] * 10))], ignore_index=True
    )
    vols_future = _compute_trailing_volume(days_future, window_days=14)
    np.testing.assert_array_equal(vols[:4], vols_future[:4])


def test_temporal_splits_have_strict_maturity_gaps_in_evaluation() -> None:
    ev = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    sm = ev["split_metadata"]
    buf = timedelta(days=sm["maturity_buffer_days"])

    train_end = date.fromisoformat(sm["train"]["handoff_end"])
    train_prom_end = date.fromisoformat(sm["train"]["promised_end"])
    val_start = date.fromisoformat(sm["val"]["handoff_start"])
    val_end = date.fromisoformat(sm["val"]["handoff_end"])
    val_prom_end = date.fromisoformat(sm["val"]["promised_end"])
    test_start = date.fromisoformat(sm["test"]["handoff_start"])
    test_prom_end = date.fromisoformat(sm["test"]["promised_end"])
    maturity_cutoff = date.fromisoformat(ev["maturity_cutoff_date"])

    assert train_end < val_start
    assert val_end < test_start
    assert train_prom_end + buf <= val_start
    assert val_prom_end + buf <= test_start
    assert test_prom_end <= maturity_cutoff
    assert sm["purged_for_maturity"]["total_purged"] > 0


def test_make_temporal_splits_enforces_purge_on_synthetic_data() -> None:
    rows = []
    # Train valid (handoff Jan 10, promised Jan 25 <= Feb 1)
    # Train purged (handoff Feb 20, promised Mar 15 > Mar 4)
    # Val valid (handoff Apr 5, promised Apr 20 <= May 4)
    # Val purged (handoff May 20, promised Jun 10 > May 4)
    # Test valid (handoff Jun 15, promised Jul 5)
    specs = [
        ("2018-01-10", "2018-01-25", 0),
        ("2018-02-20", "2018-03-15", 1),
        ("2018-04-05", "2018-04-20", 0),
        ("2018-05-20", "2018-06-10", 1),
        ("2018-06-15", "2018-07-05", 0),
    ]
    for i, (ho, pr, y) in enumerate(specs):
        rows.append(
            {
                "order_id": f"o{i}",
                "handoff_day": pd.Timestamp(ho),
                "promised_day": pd.Timestamp(pr),
                "y": y,
            }
        )
    df = pd.DataFrame(rows)
    splits = make_temporal_splits(df)
    assert len(splits.train) == 1
    assert len(splits.val) == 1
    assert len(splits.test) == 1
    assert splits.metadata["purged_for_maturity"]["train_tail_purged"] == 1
    assert splits.metadata["purged_for_maturity"]["val_tail_purged"] == 1
