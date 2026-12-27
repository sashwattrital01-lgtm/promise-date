"""CLI entrypoint: python -m engine.build."""

from __future__ import annotations

import argparse
import json
import sys

from engine.artifacts import write_all_artifacts
from engine.constants import RAW_MANIFEST_PATH, RAW_ZIP_PATH
from engine.eda import run_eda
from engine.etl import build_order_table
from engine.features import build_feature_table, make_temporal_splits
from engine.ingest import ensure_raw_dataset
from engine.modeling import train_and_evaluate


def run_build(
    *,
    force_download: bool = False,
    offline: bool = False,
) -> dict:
    """Execute end-to-end automated ingestion -> ETL -> EDA -> training -> derived artifacts."""
    raw_manifest = ensure_raw_dataset(
        zip_path=RAW_ZIP_PATH,
        manifest_path=RAW_MANIFEST_PATH,
        force_download=force_download,
        offline=offline,
    )
    etl = build_order_table(zip_path=RAW_ZIP_PATH)
    eda = run_eda(etl)
    elig_df = build_feature_table(etl.orders)
    splits = make_temporal_splits(elig_df)
    training = train_and_evaluate(splits)
    manifest = write_all_artifacts(
        raw_manifest=raw_manifest,
        etl=etl,
        eda=eda,
        training=training,
    )

    m_sel = training.evaluation["metrics"]["selected_model"]["test"]
    m_cal = training.evaluation["metrics"]["hgbt_calibrated"]["test"]
    m_raw = training.evaluation["metrics"]["hgbt_uncalibrated"]["test"]
    m_slk = training.evaluation["metrics"]["slack_baseline"]["test"]
    m_lr = training.evaluation["metrics"]["logistic_regression"]["test"]
    keys = ("brier", "average_precision", "roc_auc", "ece", "mean_pred_pct", "observed_rate_pct")
    return {
        "snapshot_date": manifest["snapshot_date"],
        "maturity_cutoff_date": manifest["maturity_cutoff_date"],
        "selected_model": training.evaluation["selected_model"],
        "selected_calibration": training.evaluation["selected_calibration"],
        "splits": training.evaluation["split_metadata"],
        "test_summary": {
            "slack_baseline": {k: m_slk[k] for k in keys},
            "logistic_regression": {k: m_lr[k] for k in keys},
            "hgbt_uncalibrated": {k: m_raw[k] for k in keys},
            "hgbt_calibrated": {k: m_cal[k] for k in keys},
            "selected_model": {k: m_sel[k] for k in keys},
        },
        "calibration_comparison": training.evaluation["calibration_comparison"],
        "derived_total_bytes": sum(f["size_bytes"] for f in manifest["derived_files"]),
        "model_total_bytes": sum(f["size_bytes"] for f in manifest["model_artifacts"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m engine.build",
        description="Build Olist v2 promise-date model and compact derived artifacts.",
    )
    parser.add_argument(
        "--force-download", action="store_true", help="Re-download raw ZIP even if cached."
    )
    parser.add_argument(
        "--offline", action="store_true", help="Require an existing valid cached ZIP."
    )
    args = parser.parse_args(argv)

    summary = run_build(force_download=args.force_download, offline=args.offline)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
