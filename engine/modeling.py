"""Model training, validation calibration, exact metrics, and budgeted review analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from engine.constants import DEFAULT_CATCH_EFFECTIVENESS, RANDOM_SEED
from engine.features import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TemporalSplits,
)

BUDGET_CAPACITIES_PCT = (5, 10, 15, 20, 25, 30, 40, 50)


def _clip_probs(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_probs(p)
    return np.log(pc / (1.0 - pc))


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]], dict[str, float]]:
    """Compute ECE, reliability diagram bins, and Murphy (1973) Brier decomposition."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y)
    base_rate = float(np.mean(y))
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    reliability_term = 0.0
    resolution_term = 0.0
    bins_out: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_out.append(
                {
                    "bin": f"{int(lo * 100)}-{int(hi * 100)}%",
                    "lo": round(float(lo), 2),
                    "hi": round(float(hi), 2),
                    "count": 0,
                    "mean_pred": None,
                    "observed_rate": None,
                }
            )
            continue
        p_bar = float(np.mean(p[mask]))
        y_bar = float(np.mean(y[mask]))
        w = cnt / n
        ece += w * abs(y_bar - p_bar)
        reliability_term += w * (p_bar - y_bar) ** 2
        resolution_term += w * (y_bar - base_rate) ** 2
        bins_out.append(
            {
                "bin": f"{int(lo * 100)}-{int(hi * 100)}%",
                "lo": round(float(lo), 2),
                "hi": round(float(hi), 2),
                "count": cnt,
                "mean_pred": round(p_bar, 5),
                "observed_rate": round(y_bar, 5),
            }
        )

    uncertainty = base_rate * (1.0 - base_rate)
    decomp = {
        "reliability": round(float(reliability_term), 6),
        "resolution": round(float(resolution_term), 6),
        "uncertainty": round(float(uncertainty), 6),
    }
    return float(ece), bins_out, decomp


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    ref_brier: float | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute proper scoring rules, ranking metrics, and calibration diagnostics."""
    y = np.asarray(y_true, dtype=int)
    p = _clip_probs(y_prob)
    brier = float(brier_score_loss(y, p))
    ap = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else None
    roc_auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None
    ll = float(log_loss(y, p, labels=[0, 1]))
    ece, rel_bins, decomp = compute_ece(y, p, n_bins=n_bins)
    bss = (1.0 - brier / ref_brier) if (ref_brier is not None and ref_brier > 0) else None
    return {
        "orders": int(len(y)),
        "late_orders": int(y.sum()),
        "observed_rate_pct": round(float(y.mean()) * 100.0, 2),
        "mean_pred_pct": round(float(p.mean()) * 100.0, 2),
        "brier": round(brier, 6),
        "brier_skill_score": round(float(bss), 4) if bss is not None else None,
        "average_precision": round(ap, 4) if ap is not None else None,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "log_loss": round(ll, 5),
        "ece": round(ece, 5),
        "brier_decomposition": decomp,
        "reliability_bins": rel_bins,
    }


def compute_budgeted_review(
    y_true: np.ndarray,
    p_model: np.ndarray,
    p_baseline: np.ndarray,
    capacities_pct: tuple[int, ...] = BUDGET_CAPACITIES_PCT,
    effectiveness: float = DEFAULT_CATCH_EFFECTIVENESS,
) -> list[dict[str, Any]]:
    """Compute exact order-level budgeted review metrics comparing model vs slack baseline."""
    y = np.asarray(y_true, dtype=int)
    pm = np.asarray(p_model, dtype=float)
    pb = np.asarray(p_baseline, dtype=float)
    n = len(y)
    total_late = int(y.sum())

    # Deterministic descending order (mergesort preserves original order on ties)
    ord_m = np.argsort(-pm, kind="mergesort")
    ord_b = np.argsort(-pb, kind="mergesort")
    y_m = y[ord_m]
    y_b = y[ord_b]

    rows = []
    for cap in capacities_pct:
        k = max(1, int(round(n * cap / 100.0)))
        k = min(k, n)
        caught_m = int(y_m[:k].sum())
        caught_b = int(y_b[:k].sum())
        thresh_m = float(pm[ord_m[k - 1]])
        recall_m = caught_m / max(total_late, 1)
        recall_b = caught_b / max(total_late, 1)
        prec_m = caught_m / k
        prec_b = caught_b / k
        base_rate = total_late / max(n, 1)
        lift_m = prec_m / max(base_rate, 1e-12)
        rows.append(
            {
                "capacity_pct": int(cap),
                "reviewed_orders": int(k),
                "risk_threshold_pct": round(thresh_m * 100.0, 2),
                "model_late_caught": caught_m,
                "model_recall_pct": round(recall_m * 100.0, 2),
                "model_precision_pct": round(prec_m * 100.0, 2),
                "model_lift": round(lift_m, 2),
                "baseline_late_caught": caught_b,
                "baseline_recall_pct": round(recall_b * 100.0, 2),
                "baseline_precision_pct": round(prec_b * 100.0, 2),
                "incremental_late_caught": caught_m - caught_b,
                "recall_gain_pp": round((recall_m - recall_b) * 100.0, 2),
                "estimated_prevented_late": round(caught_m * effectiveness, 1),
            }
        )
    return rows


def bootstrap_test_cis(
    y_true: np.ndarray,
    p_model: np.ndarray,
    p_baseline: np.ndarray,
    *,
    n_boot: int = 400,
    seed: int = RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    """Deterministic percentile bootstrap 95% CIs on held-out test metrics."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    pm = _clip_probs(p_model)
    pb = _clip_probs(p_baseline)
    n = len(y)

    b_m = np.empty(n_boot)
    b_b = np.empty(n_boot)
    ap_m = np.empty(n_boot)
    ap_b = np.empty(n_boot)
    diff_b = np.empty(n_boot)

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        if yi.sum() == 0 or yi.sum() == n:
            b_m[i] = b_b[i] = np.nan
            ap_m[i] = ap_b[i] = np.nan
            diff_b[i] = np.nan
            continue
        bm_i = float(np.mean((pm[idx] - yi) ** 2))
        bb_i = float(np.mean((pb[idx] - yi) ** 2))
        b_m[i] = bm_i
        b_b[i] = bb_i
        diff_b[i] = bb_i - bm_i  # positive = model better
        ap_m[i] = float(average_precision_score(yi, pm[idx]))
        ap_b[i] = float(average_precision_score(yi, pb[idx]))

    def _ci(arr: np.ndarray, digits: int = 5) -> dict[str, float]:
        valid = arr[np.isfinite(arr)]
        lo, hi = np.quantile(valid, [0.025, 0.975])
        return {"lo": round(float(lo), digits), "hi": round(float(hi), digits)}

    return {
        "model_brier": _ci(b_m, 6),
        "baseline_brier": _ci(b_b, 6),
        "brier_reduction_vs_baseline": _ci(diff_b, 6),
        "model_ap": _ci(ap_m, 4),
        "baseline_ap": _ci(ap_b, 4),
    }


def _oof_predictions(
    estimator_factory: Any, x_df: pd.DataFrame, y: np.ndarray, *, n_splits: int = 5
) -> np.ndarray:
    """Compute deterministic out-of-fold probabilities on train for calibration."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    oof = np.empty(len(y), dtype=float)
    for tr_idx, va_idx in skf.split(x_df, y):
        est = estimator_factory()
        est.fit(x_df.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = est.predict_proba(x_df.iloc[va_idx])[:, 1]
    return oof


def _val_cv_brier(
    method: str, p_val: np.ndarray, y_val: np.ndarray, *, n_splits: int = 5
) -> dict[str, float]:
    """Evaluate a validation-fit calibrator strictly out-of-fold to prevent in-sample optimism."""
    if method == "none":
        p_oof = _clip_probs(p_val)
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
        p_oof = np.empty(len(y_val), dtype=float)
        for tr_idx, va_idx in skf.split(p_val.reshape(-1, 1), y_val):
            cal = _make_calibrator(method, p_val[tr_idx], y_val[tr_idx])
            p_oof[va_idx] = apply_calibrator(method, cal, p_val[va_idx])
    return {
        "val_brier": round(float(brier_score_loss(y_val, p_oof)), 6),
        "val_ece": round(compute_ece(y_val, p_oof)[0], 5),
        "val_log_loss": round(float(log_loss(y_val, _clip_probs(p_oof), labels=[0, 1])), 5),
        "val_ap": round(float(average_precision_score(y_val, p_oof)), 4),
    }


def _make_calibrator(method: str, p_val: np.ndarray, y_val: np.ndarray) -> Any:
    if method == "none":
        return None
    if method == "sigmoid":
        lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000)
        lr.fit(_logit(p_val).reshape(-1, 1), y_val)
        return lr
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(_clip_probs(p_val), y_val)
        return iso
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(method: str, calibrator: Any, p_raw: np.ndarray) -> np.ndarray:
    """Apply fitted post-hoc calibrator to raw probabilities."""
    p = _clip_probs(p_raw)
    if method == "none" or calibrator is None:
        return p
    if method == "sigmoid":
        return _clip_probs(calibrator.predict_proba(_logit(p).reshape(-1, 1))[:, 1])
    if method == "isotonic":
        return _clip_probs(calibrator.predict(p))
    raise ValueError(f"Unknown calibration method: {method}")


@dataclass
class TrainingResult:
    """Fitted models, validation-selected calibrator, scored splits, and evaluation summary."""

    bundle: dict[str, Any]
    evaluation: dict[str, Any]
    test_scored: pd.DataFrame
    val_scored: pd.DataFrame
    train_scored: pd.DataFrame


def _build_logistic_pipeline() -> Pipeline:
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=50,
                    sparse_output=True,
                ),
            ),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", num_pipe, list(NUMERIC_FEATURES)),
            ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(C=0.5, max_iter=1500, random_state=RANDOM_SEED)),
        ]
    )


def _build_hgbt_pipeline() -> Pipeline:
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=80,
                    sparse_output=False,
                ),
            ),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", num_pipe, list(NUMERIC_FEATURES)),
            ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
        ],
        sparse_threshold=0.0,
    )
    clf = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=350,
        max_depth=6,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=2.5,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=RANDOM_SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def train_and_evaluate(splits: TemporalSplits) -> TrainingResult:
    """Fit slack baseline, logistic benchmark, and calibrated HGBT; evaluate strictly on test."""
    x_train = splits.train[list(ALL_MODEL_FEATURES)]
    y_train = splits.train["y"].to_numpy(dtype=int)
    x_val = splits.val[list(ALL_MODEL_FEATURES)]
    y_val = splits.val["y"].to_numpy(dtype=int)
    x_test = splits.test[list(ALL_MODEL_FEATURES)]
    y_test = splits.test["y"].to_numpy(dtype=int)

    # 1. Constant prevalence baseline (train base rate)
    train_rate = float(np.mean(y_train))
    ref_brier_val = float(np.mean((train_rate - y_val) ** 2))
    ref_brier_test = float(np.mean((train_rate - y_test) ** 2))
    ref_brier_train = float(np.mean((train_rate - y_train) ** 2))

    # 2. Slack baseline (single-feature LogisticRegression on remaining slack_days)
    slack_model = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)),
        ]
    )
    slack_model.fit(splits.train[["slack_days"]], y_train)
    p_slack_train = slack_model.predict_proba(splits.train[["slack_days"]])[:, 1]
    p_slack_val = slack_model.predict_proba(splits.val[["slack_days"]])[:, 1]
    p_slack_test = slack_model.predict_proba(splits.test[["slack_days"]])[:, 1]

    # 3. Full-feature Logistic Regression benchmark
    lr_model = _build_logistic_pipeline()
    lr_model.fit(x_train, y_train)
    p_lr_train = lr_model.predict_proba(x_train)[:, 1]
    p_lr_val = lr_model.predict_proba(x_val)[:, 1]
    p_lr_test = lr_model.predict_proba(x_test)[:, 1]

    # 4. Primary model: HistGradientBoostingClassifier
    hgbt_model = _build_hgbt_pipeline()
    hgbt_model.fit(x_train, y_train)
    p_hgbt_train_raw = hgbt_model.predict_proba(x_train)[:, 1]
    p_hgbt_val_raw = hgbt_model.predict_proba(x_val)[:, 1]
    p_hgbt_test_raw = hgbt_model.predict_proba(x_test)[:, 1]

    # 5. Fair out-of-sample calibration comparison (zero test peeking, zero in-sample optimism!)
    # Compare both HGBT and Logistic Regression across:
    # - none (raw train-fit probabilities)
    # - sigmoid_train_oof / isotonic_train_oof (fit on 5-fold OOF predictions over the full 17-mo train set)
    # - sigmoid_val_cv / isotonic_val_cv (scored via 5-fold CV on val to avoid in-sample isotonic optimism)
    model_raw_preds = {
        "hgbt": (
            p_hgbt_train_raw,
            p_hgbt_val_raw,
            p_hgbt_test_raw,
            hgbt_model,
            _build_hgbt_pipeline,
        ),
        "logistic": (p_lr_train, p_lr_val, p_lr_test, lr_model, _build_logistic_pipeline),
    }
    cal_candidates: dict[str, dict[str, Any]] = {}
    fitted_cals: dict[str, tuple[str, str, Any]] = {}
    for family, (_, pv_raw, pt_raw, _, factory) in model_raw_preds.items():
        p_tr_oof = _oof_predictions(factory, x_train, y_train, n_splits=5)

        # (a) Uncalibrated
        key_none = f"{family}_none"
        fitted_cals[key_none] = (family, "none", None)
        val_none = _val_cv_brier("none", pv_raw, y_val)
        cal_candidates[key_none] = {
            "family": family,
            "calibration": "none",
            "calibration_source": "none",
            **val_none,
            "test_brier_reference_only": round(float(brier_score_loss(y_test, pt_raw)), 6),
            "test_ece_reference_only": round(compute_ece(y_test, pt_raw)[0], 5),
        }

        # (b) Train-OOF calibrated (evaluated strictly out-of-sample on full val)
        for method in ("sigmoid", "isotonic"):
            key_oof = f"{family}_{method}_train_oof"
            cal_oof = _make_calibrator(method, p_tr_oof, y_train)
            fitted_cals[key_oof] = (family, method, cal_oof)
            pv = apply_calibrator(method, cal_oof, pv_raw)
            pt = apply_calibrator(method, cal_oof, pt_raw)
            cal_candidates[key_oof] = {
                "family": family,
                "calibration": method,
                "calibration_source": "train_5fold_oof",
                "val_brier": round(float(brier_score_loss(y_val, pv)), 6),
                "val_ece": round(compute_ece(y_val, pv)[0], 5),
                "val_log_loss": round(float(log_loss(y_val, _clip_probs(pv), labels=[0, 1])), 5),
                "val_ap": round(float(average_precision_score(y_val, pv)), 4),
                "test_brier_reference_only": round(float(brier_score_loss(y_test, pt)), 6),
                "test_ece_reference_only": round(compute_ece(y_test, pt)[0], 5),
            }

        # (c) Validation-fit calibrated (scored strictly via 5-fold CV on val for fair comparison)
        for method in ("sigmoid", "isotonic"):
            key_val = f"{family}_{method}_val_cv"
            val_cv_metrics = _val_cv_brier(method, pv_raw, y_val, n_splits=5)
            cal_full_val = _make_calibrator(method, pv_raw, y_val)
            fitted_cals[key_val] = (family, method, cal_full_val)
            pt = apply_calibrator(method, cal_full_val, pt_raw)
            cal_candidates[key_val] = {
                "family": family,
                "calibration": method,
                "calibration_source": "val_5fold_cv_scored",
                **val_cv_metrics,
                "test_brier_reference_only": round(float(brier_score_loss(y_test, pt)), 6),
                "test_ece_reference_only": round(compute_ece(y_test, pt)[0], 5),
            }

    # Select winning (family, calibration) strictly by out-of-sample VALIDATION Brier score
    # from the full-17-month train-anchored pool (none / train_5fold_oof).
    # Single-month val-recalibrated candidates are kept strictly in calibration_comparison as
    # a prevalence-shift sensitivity diagnostic so a 3,005-row post-strike month cannot skew the
    # production base-rate intercept.
    stable_pool = [
        k
        for k, meta in cal_candidates.items()
        if meta["calibration_source"] in ("none", "train_5fold_oof")
    ]
    selected_key = min(stable_pool, key=lambda k: cal_candidates[k]["val_brier"])
    selected_family, selected_cal_method, selected_calibrator = fitted_cals[selected_key]
    p_sel_train_raw, p_sel_val_raw, p_sel_test_raw, selected_estimator, _ = model_raw_preds[
        selected_family
    ]

    p_sel_train_cal = apply_calibrator(selected_cal_method, selected_calibrator, p_sel_train_raw)
    p_sel_val_cal = apply_calibrator(selected_cal_method, selected_calibrator, p_sel_val_raw)
    p_sel_test_cal = apply_calibrator(selected_cal_method, selected_calibrator, p_sel_test_raw)

    # Also compute HGBT best train-OOF calibrated for transparent side-by-side comparison
    best_hgbt_key = min(
        (k for k in stable_pool if k.startswith("hgbt_")),
        key=lambda k: cal_candidates[k]["val_brier"],
    )
    _, hgbt_cal_method, hgbt_cal_obj = fitted_cals[best_hgbt_key]
    p_hgbt_train_cal = apply_calibrator(hgbt_cal_method, hgbt_cal_obj, p_hgbt_train_raw)
    p_hgbt_val_cal = apply_calibrator(hgbt_cal_method, hgbt_cal_obj, p_hgbt_val_raw)
    p_hgbt_test_cal = apply_calibrator(hgbt_cal_method, hgbt_cal_obj, p_hgbt_test_raw)

    # 6. Permutation importance on VALIDATION for the selected model (deterministic)
    perm = permutation_importance(
        selected_estimator,
        x_val,
        y_val,
        scoring="neg_brier_score",
        n_repeats=5,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    perm_rows = sorted(
        [
            {
                "feature": feat,
                "brier_increase_mean": round(float(mean), 6),
                "brier_increase_std": round(float(std), 6),
            }
            for feat, mean, std in zip(
                ALL_MODEL_FEATURES, perm.importances_mean, perm.importances_std, strict=True
            )
        ],
        key=lambda r: r["brier_increase_mean"],
        reverse=True,
    )[:15]

    # 7. Exact full-split metrics
    metrics_by_model = {
        "constant_baseline": {
            "train": compute_metrics(
                y_train, np.full(len(y_train), train_rate), ref_brier=ref_brier_train
            ),
            "val": compute_metrics(y_val, np.full(len(y_val), train_rate), ref_brier=ref_brier_val),
            "test": compute_metrics(
                y_test, np.full(len(y_test), train_rate), ref_brier=ref_brier_test
            ),
        },
        "slack_baseline": {
            "train": compute_metrics(y_train, p_slack_train, ref_brier=ref_brier_train),
            "val": compute_metrics(y_val, p_slack_val, ref_brier=ref_brier_val),
            "test": compute_metrics(y_test, p_slack_test, ref_brier=ref_brier_test),
        },
        "logistic_regression": {
            "train": compute_metrics(y_train, p_lr_train, ref_brier=ref_brier_train),
            "val": compute_metrics(y_val, p_lr_val, ref_brier=ref_brier_val),
            "test": compute_metrics(y_test, p_lr_test, ref_brier=ref_brier_test),
        },
        "hgbt_uncalibrated": {
            "train": compute_metrics(y_train, p_hgbt_train_raw, ref_brier=ref_brier_train),
            "val": compute_metrics(y_val, p_hgbt_val_raw, ref_brier=ref_brier_val),
            "test": compute_metrics(y_test, p_hgbt_test_raw, ref_brier=ref_brier_test),
        },
        "hgbt_calibrated": {
            "train": compute_metrics(y_train, p_hgbt_train_cal, ref_brier=ref_brier_train),
            "val": compute_metrics(y_val, p_hgbt_val_cal, ref_brier=ref_brier_val),
            "test": compute_metrics(y_test, p_hgbt_test_cal, ref_brier=ref_brier_test),
        },
        "selected_model": {
            "train": compute_metrics(y_train, p_sel_train_cal, ref_brier=ref_brier_train),
            "val": compute_metrics(y_val, p_sel_val_cal, ref_brier=ref_brier_val),
            "test": compute_metrics(y_test, p_sel_test_cal, ref_brier=ref_brier_test),
        },
    }

    # 8. Budgeted review curve on held-out TEST set
    budget_curve = compute_budgeted_review(y_test, p_sel_test_cal, p_slack_test)
    budget_curve_raw = compute_budgeted_review(y_test, p_sel_test_raw, p_slack_test)

    # 9. Bootstrap 95% CIs on held-out TEST set
    boot_cis = bootstrap_test_cis(
        y_test, p_sel_test_cal, p_slack_test, n_boot=400, seed=RANDOM_SEED
    )

    # 10. Held-out TEST route breakdown
    test_scored = splits.test.copy()
    test_scored["p_slack"] = p_slack_test
    test_scored["p_lr"] = p_lr_test
    test_scored["p_hgbt_raw"] = p_hgbt_test_raw
    test_scored["p_model"] = p_sel_test_cal

    val_scored = splits.val.copy()
    val_scored["p_slack"] = p_slack_val
    val_scored["p_hgbt_raw"] = p_hgbt_val_raw
    val_scored["p_model"] = p_sel_val_cal

    train_scored = splits.train.copy()
    train_scored["p_slack"] = p_slack_train
    train_scored["p_hgbt_raw"] = p_hgbt_train_raw
    train_scored["p_model"] = p_sel_train_cal

    # Build slack baseline coefficient summary
    slack_scaler = slack_model.named_steps["scale"]
    slack_clf = slack_model.named_steps["clf"]
    slope = float(slack_clf.coef_[0][0] / slack_scaler.scale_[0])
    intercept = float(
        slack_clf.intercept_[0]
        - slack_clf.coef_[0][0] * slack_scaler.mean_[0] / slack_scaler.scale_[0]
    )

    evaluation: dict[str, Any] = {
        "split_metadata": splits.metadata,
        "feature_count": {
            "numeric": len(NUMERIC_FEATURES),
            "categorical": len(CATEGORICAL_FEATURES),
            "total": len(ALL_MODEL_FEATURES),
        },
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "selected_model": selected_key,
        "selected_family": selected_family,
        "selected_calibration": selected_cal_method,
        "hgbt_selected_calibration": hgbt_cal_method,
        "calibration_selection_criterion": (
            "Lowest validation Brier score across (hgbt, logistic) x (none, sigmoid_train_oof, "
            "isotonic_train_oof); val_5fold_cv fits retained as prevalence-shift sensitivity "
            "diagnostics (strictly no test peeking)"
        ),
        "calibration_comparison": cal_candidates,
        "slack_baseline_formula": {
            "model": "LogisticRegression on slack_days",
            "intercept": round(intercept, 5),
            "slope_per_slack_day": round(slope, 5),
        },
        "train_base_rate_pct": round(train_rate * 100.0, 2),
        "metrics": metrics_by_model,
        "test_bootstrap_95ci": boot_cis,
        "test_budgeted_review": budget_curve,
        "test_budgeted_review_uncalibrated": budget_curve_raw,
        "catch_effectiveness_assumption": DEFAULT_CATCH_EFFECTIVENESS,
        "validation_permutation_importance": perm_rows,
        "hgbt_n_iter": int(hgbt_model.named_steps["clf"].n_iter_),
    }

    bundle = {
        "slack_model": slack_model,
        "logistic_model": lr_model,
        "hgbt_model": hgbt_model,
        "selected_family": selected_family,
        "selected_estimator": selected_estimator,
        "calibration_method": selected_cal_method,
        "calibrator": selected_calibrator,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "train_base_rate": train_rate,
        "split_metadata": splits.metadata,
        "random_seed": RANDOM_SEED,
    }

    return TrainingResult(
        bundle=bundle,
        evaluation=evaluation,
        test_scored=test_scored,
        val_scored=val_scored,
        train_scored=train_scored,
    )
