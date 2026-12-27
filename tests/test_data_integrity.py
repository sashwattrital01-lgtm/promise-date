"""Tests for derived artifact integrity, no-raw-records compliance, and ingestion validation."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from engine.constants import (
    DAILY_ROUTE_BINS_PATH,
    DERIVED_DIR,
    EDA_SUMMARY_PATH,
    EVALUATION_PATH,
    MANIFEST_PATH,
    MODEL_ARTIFACT_PATH,
    MODEL_CARD_PATH,
    ROUTE_SUMMARY_PATH,
    SOURCE_URL,
    STATUS_DAILY_PATH,
    TIMELINE_SUMMARY_PATH,
)
from engine.ingest import ensure_raw_dataset, validate_olist_zip


def test_all_derived_artifacts_exist_and_are_compact() -> None:
    expected = [
        MANIFEST_PATH,
        EDA_SUMMARY_PATH,
        EVALUATION_PATH,
        ROUTE_SUMMARY_PATH,
        DAILY_ROUTE_BINS_PATH,
        STATUS_DAILY_PATH,
        TIMELINE_SUMMARY_PATH,
    ]
    total_bytes = 0
    for path in expected:
        assert path.exists(), f"Missing derived artifact: {path}"
        total_bytes += path.stat().st_size
    assert total_bytes < 2 * 1024 * 1024, f"Derived artifacts too large: {total_bytes} bytes"
    assert MODEL_ARTIFACT_PATH.exists()
    assert MODEL_ARTIFACT_PATH.stat().st_size < 5 * 1024 * 1024
    assert MODEL_CARD_PATH.exists()


def test_no_raw_records_or_pii_keys_shipped() -> None:
    forbidden_tokens = (
        "order_id",
        "customer_id",
        "customer_unique_id",
        "seller_id",
        "product_id",
        "customer_zip_code_prefix",
        "seller_zip_code_prefix",
        "review_comment_message",
        "review_comment_title",
        "X-Goog-Signature",
        "X-Goog-Credential",
    )
    for path in sorted(DERIVED_DIR.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        # Allow audit key name 'duplicate_order_ids' or doc prose referencing no raw IDs
        parsed = json.loads(text)
        assert isinstance(parsed, dict)
        for token in forbidden_tokens:
            if token == "order_id":
                assert f'"{token}"' not in text, f"Raw key {token!r} found in {path.name}"
            else:
                assert token not in text, f"Forbidden token {token!r} found in {path.name}"


def test_manifest_provenance_and_attribution() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["source_url"] == SOURCE_URL
    assert "CC BY-NC-SA 4.0" in manifest["license"]
    assert "Olist" in manifest["attribution"]
    assert manifest["no_raw_records_shipped"] is True
    assert len(manifest["raw_archive"]["sha256"]) == 64
    assert manifest["raw_archive"]["member_count"] >= 8
    assert manifest["snapshot_date"] < "2026-01-01"
    assert manifest["maturity_cutoff_date"] < manifest["snapshot_date"]


def test_etl_cohort_accounting_and_multiseller_aggregation() -> None:
    eda = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    audit = eda["audit"]
    assert audit["duplicate_order_ids"] == 0
    assert audit["orders_unique"] == audit["raw_table_rows"]["orders"]
    assert sum(audit["cohort_counts"].values()) == audit["orders_unique"]
    assert audit["multi_seller_orders"] > 1000
    assert audit["max_sellers_per_order"] >= 2
    assert audit["estimated_date_midnight_only"] is True
    assert audit["same_day_as_promised_eligible"] > 0
    assert audit["cohort_counts"]["already_overdue_at_handoff"] > 0
    assert audit["cohort_counts"]["immature_right_censored"] > 0
    assert audit["cohort_counts"]["unresolved_in_transit_or_canceled"] > 0

    target_chk = eda["target_definition_check"]
    assert target_chk["naive_timestamp_late_count"] > target_chk["calendar_day_late_count"]
    assert (
        target_chk["naive_timestamp_late_count"] - target_chk["calendar_day_late_count"]
        == target_chk["same_day_orders_correctly_on_time"]
    )


def test_validate_olist_zip_rejects_corrupt_or_incomplete_zip(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.zip"
    bad_file.write_bytes(b"not a zip" * 100)
    with pytest.raises(ValueError):
        validate_olist_zip(bad_file)

    missing_csv = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(missing_csv, "w") as zf:
        zf.writestr("olist_orders_dataset.csv", "a,b\n1,2\n")
    with pytest.raises(ValueError):
        validate_olist_zip(missing_csv)


def test_ensure_raw_dataset_offline_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ensure_raw_dataset(
            zip_path=tmp_path / "missing.zip",
            manifest_path=tmp_path / "manifest.json",
            offline=True,
        )
