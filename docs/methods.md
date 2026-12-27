# Promise Date — Methods, Provenance, and Limitations

## 1. Decision & Target Formulation

At carrier handoff (`order_delivered_carrier_date`), estimate the probability that customer delivery occurs strictly **after** the promised calendar day (`order_estimated_delivery_date`):

$$
y_i = \mathbb{1}\!\left[\operatorname{date}\!\left(t^{\text{delivered}}_i\right) > \operatorname{date}\!\left(t^{\text{promised}}_i\right)\right]
$$

All timestamps in Olist are naive local Brazil timestamps. Inspection of all 99,441 orders confirms `order_estimated_delivery_date` is always `00:00:00`. Any delivery arriving on the promised calendar day (even after midnight) is **on-time** ($y_i = 0$). Treating exact timestamps naively (`delivered_ts > estimated_ts`) falsely flags **1,291** eligible on-time same-day orders as late (**+20.81%** overcount relative to the 6,203 true late orders in the eligible cohort).

## 2. Data Source, Licensing, and Privacy

- **Dataset:** Olist Brazilian E-Commerce Public Dataset (v2)
- **Public ZIP URL:** `https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce`
- **Dataset Page:** `https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce`
- **Verified Archive SHA-256:** `967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784` (44,717,580 bytes, 9 CSV files)
- **License:** **CC BY-NC-SA 4.0** (Non-Commercial, Attribution, ShareAlike)
- **Attribution:** Olist & André Sionek (2018), *Brazilian E-Commerce Public Dataset by Olist (v2)*, Kaggle.
- **No Raw Records Distributed:** Raw CSVs/ZIP live only in gitignored `data/raw/`. Committed `data/derived/*.json` files (~685 KB total) contain strictly aggregated counts, sums, quantiles, and metrics — zero `order_id`, `customer_id`, `seller_id`, `product_id`, zip codes, review text, or raw timestamps.

Note: Kaggle's download API returns `404` on `HEAD` requests but responds `302` → ZIP on `GET`; `engine/ingest.py` uses streaming `GET` with explicit connect/read timeouts, exponential-backoff retries on transient statuses, `.part` atomic rename, ZIP CRC validation, and corrupt-cache recovery. Expiring signed GCS redirect URLs are never saved to manifests.

## 3. One-Row-per-Order ETL & Cohort Separation

`engine/etl.py` validates unique `order_id` (99,441 unique orders, 0 duplicates) and aggregates multi-row tables before left-joining onto the order spine:

- **Order items (112,650 rows → 98,666 orders):** item count, distinct products/sellers/seller states/categories, total price & freight, total/max weight, total volume, max dimension, missing product metadata fraction, min/max `shipping_limit_date`, mean/max/min seller-to-customer haversine km, and cross-state item indicator. Multi-item orders: **9,803**; multi-seller orders: **1,278** (up to 5 sellers); multi-seller-state orders: **510**.
- **Deterministic primary seller:** highest summed item value (`price + freight_value`) per `(order_id, seller_id)`, tie-broken by lexicographical `seller_id`.
- **Payments:** summed `payment_value`, payment row count, max installments, and highest-value primary payment type.
- **Geolocation:** median lat/lng per zip-code prefix inside Brazil's bounding box (`lat ∈ [-34.5, 5.5]`, `lng ∈ [-74.5, -32.0]`), with state-median fallback when a zip prefix is missing (279 customer / 220 seller orders).
- **Reviews (`olist_order_reviews_dataset.csv`):** counted for audit transparency only and **never joined** into features (post-delivery leakage).

### Complete Cohort Accounting (99,441 orders)

| Cohort | Orders | Share | Treatment |
|---|---:|---:|---|
| `eligible_on_time` | 89,552 | 90.06% | Modeling & evaluation |
| `eligible_late` | 6,203 | 6.24% | Modeling & evaluation (6.48% rate) |
| `unresolved_no_handoff` | 1,783 | 1.79% | Reported separately (excluded) |
| `unresolved_in_transit_or_canceled` | 1,183 | 1.19% | Reported separately (excluded) |
| `already_overdue_at_handoff` | 329 | 0.33% | Separated (`handoff_day > promised_day`) |
| `immature_right_censored` | 203 | 0.20% | Excluded (`promised_day > 2018-09-19`) |
| `excluded_timestamp_anomaly` | 188 | 0.19% | Excluded (`delivered < carrier`: 23; `carrier < purchase`: 166) |

`approval_after_handoff` (1,359 orders) and `missing_approval` (160 orders) are flagged and retained with approval/handling lags clipped at `0`.

### Right-Censoring & Maturity Rule

Snapshot date $S = \text{2018-10-17}$ (latest observed timestamp). Among late eligible orders, **94.05%** arrive within 28 calendar days past the promised date (median delay 7.0d, p90 22.0d, p95 31.0d). Using maturity buffer $B = 28$ days yields cutoff `2018-09-19`; the 203 orders promised after `2018-09-19` have 0 observed late deliveries (0.00% — textbook right-censoring) and are excluded.

## 4. Features & Leakage Prevention

53 handoff-time-safe features (**46 numeric + 7 categorical**):
- **Slack & timing:** `slack_days = (promised_day - handoff_day)`, `promised_total_days`, `slack_ratio`, clipped `approval_lag_hours`, `handling_lag_hours`, `purchase_to_handoff_days`, `shipping_limit_slack_hours`, `past_shipping_limit`, anomaly flags, handoff day-of-week/hour/weekend/day-of-month.
- **Order & multi-seller aggregates:** item/product/seller/state/category counts, `is_multi_seller`, `is_multi_seller_state`, total price/freight, ratios, weight/volume/dimensions, payment aggregates.
- **Geography & route:** IBGE macro-regions (`N`, `NE`, `CW`, `SE`, `S`), `route_pair`, seller/customer states, `is_same_state`, `is_same_region`, `any_cross_state_item`, primary/mean/max haversine km, `required_km_per_day = primary_haversine_km / max(slack_days, 0.5)`.
- **Stationary label-free congestion ratios:** computed strictly over calendar days $[d - W, d - 1]$ (never same day or future, never labels). Raw marketplace volume grew ~10× from 2017 to 2018, causing tree models to extrapolate holiday spikes onto normal 2018 volume. Replacing raw counts with `trailing_route_share_14d`, `trailing_volume_surge_14d_vs_60d`, and `trailing_dest_surge_14d_vs_60d` eliminates secular-trend extrapolation.

Strictly forbidden columns (`order_id`, `customer_id`, `seller_id`, `product_id`, zip prefixes, `order_status`, `order_delivered_customer_date`, `delivered_day`, `transit_days`, `delay_days`, `is_late`, `cohort`, all review columns) are asserted absent by tests.

## 5. Purged Chronological Split

Every split boundary enforces a 28-day promised-date maturity buffer ($p^{\text{promised}}_i + 28\text{d} \le T_{\text{next}}$), eliminating both leakage and right-censoring bias at split tails:

| Split | Handoff Window | Maturity Cap | Orders | Late | Late Rate | Purged Tail |
|---|---|---|---:|---:|---:|---:|
| Train | `2016-10-08` to `2018-02-23` | `promised <= 2018-03-04` | 51,197 | 2,721 | 5.31% | 12,198 |
| Validation | `2018-04-02` to `2018-05-03` | `promised <= 2018-05-04` | 3,005 | 242 | 8.05% | 10,750 |
| Test (held-out) | `2018-06-01` to `2018-08-29` | `promised <= 2018-09-19` | 18,605 | 567 | 3.05% | — |

Total purged for maturity gaps: **22,948 orders**. Validation (`8.05%` late) captures the post-Correios recovery period and start of the May 2018 truckers' strike; held-out test (`3.05%` late across 77 active handoff days) spans June (`1.32%`), July (`2.18%`), and August (`5.20%`) 2018.

## 6. Modeling, Calibration, and Evaluation Math

- **Brier Score:** $\text{BS} = \frac{1}{n}\sum_{i=1}^n (p_i - y_i)^2$ (lower is better).
- **Brier Skill Score:** $\text{BSS} = 1 - \text{BS}_{\text{model}} / \text{BS}_{\text{ref}}$.
- **Murphy (1973) Decomposition:** $\text{BS} = \text{REL} - \text{RES} + \text{UNC}$ over 10 equal-width probability bins.
- **Expected Calibration Error:** $\text{ECE} = \sum_{b=1}^{10} \frac{n_b}{n} |\bar{y}_b - \bar{p}_b|$.
- **Average Precision (AP):** step-wise area under the precision–recall curve.
- **Slack Baseline:** single-feature L2 logistic regression on `slack_days` ($\text{logit}\,p = -1.77313 - 0.05326 \times \text{slack\_days}$).
- **Wilson 95% CI:** exact score interval for daily measured delay rates on the trend chart.
- **Budgeted Review:** rank orders descending by predicted risk; at capacity $c\%$, review $k = \text{round}(n \cdot c / 100)$ orders and measure late orders caught, recall, precision, lift vs random, and incremental caught vs slack baseline. Simulated `estimated_prevented_late = late_caught × 0.35` uses an illustrative 35% intervention effectiveness assumption.

### Held-Out Test Results (`2018-06-01` to `2018-08-29`, $n = 18,605$, 567 late)

| Model | Brier | AP | ROC-AUC | ECE | Mean Pred | Observed |
|---|---:|---:|---:|---:|---:|---:|
| Slack baseline | 0.029383 | 0.3062 | 0.7917 | 0.03911 | 6.53% | 3.05% |
| Logistic regression (uncalibrated) | 0.026008 | 0.3988 | 0.8417 | 0.03794 | 6.75% | 3.05% |
| HGBT (uncalibrated) | 0.027481 | 0.3574 | 0.8358 | 0.04168 | 7.20% | 3.05% |
| HGBT (train-OOF isotonic) | 0.027803 | 0.3396 | 0.8353 | 0.04302 | 7.35% | 3.05% |
| **Selected: Logistic + train-OOF isotonic** | **0.025825** | **0.3806** | **0.8418** | **0.03748** | **6.76%** | **3.05%** |

Bootstrap 95% confidence intervals (400 resamples):
- Model Brier: `[0.024221, 0.027398]` vs Slack baseline `[0.027500, 0.031397]`
- **Brier reduction vs slack baseline:** `[+0.002418, +0.004840]` (strictly positive; **−12.1%** relative Brier, BSS **+0.121**)
- Model AP: `[0.3382, 0.4236]` vs Slack baseline `[0.2720, 0.3438]`

### Offline 1,000-Bin Aggregation Accuracy

`daily_route_bins.json` aggregates held-out test predictions into 1,000 equal-width probability bins (`0.001` width) by `(handoff_date, route_group, same_state, bin)`. This matches exact order-level metrics to `< 0.00001` in Brier (`0.02582` vs `0.025825`) and `< 0.001` in AP (model `0.3797` vs `0.3806`; slack baseline `0.3062` vs `0.3062`) with zero raw records.

## 7. Calibration & Prevalence-Shift Finding

Fitting Platt or isotonic calibration directly on the 3,005-row Apr–May 2018 validation set (`8.05%` late) lowered validation Brier (`0.059414` / `0.060220` under 5-fold val CV) by shifting the global intercept upward — which severely degraded held-out test Brier (`0.033804` / `0.034028`, worse than the slack baseline) when June–August 2018 normalized to `3.05%` late. Therefore, production selection chooses `(family, calibrator)` strictly by validation Brier over the full-17-month train-anchored pool (`none` and `train_5fold_oof` Platt/isotonic, 51,197 orders), retaining `val_5fold_cv` results transparently inside `data/derived/evaluation.json` as prevalence-shift sensitivity diagnostics.

## 8. Rebuild Instructions

```powershell
# Install locked Python 3.11 environment
uv sync --python 3.11

# Full automated download (validates & caches ZIP in gitignored data/raw/) + ETL + EDA + model + artifacts
uv run --locked python -m engine.build

# Offline rebuild using cached data/raw/olist_brazilian_ecommerce.zip
uv run --locked python -m engine.build --offline

# Verification suite
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

## 9. Limitations

1. **Temporal prevalence shift (2018 Brazil strikes):** Olist spans a period with major one-off disruptions (Nov–Dec 2017 peak, Mar 2018 Correios spike at 20.17% late, May 2018 truckers' strike at 6.57% late, Jun–Jul 2018 post-strike slack buffer at 1.32%–2.18% late). Because the model is anchored on the 5.31% training prevalence, mean predicted risk on Jun–Aug 2018 is `6.76%` vs `3.05%` observed (ECE `3.75%`). Rolling base-rate recalibration using recently matured orders would be needed in live operations.
2. **Unobserved carrier & hub state:** Olist lacks carrier identity, service tier, intermediate hub scans, weather, and strike alerts.
3. **Simulated intervention impact:** `estimated_prevented_late` uses an illustrative 35% effectiveness parameter and does not represent a causal randomized experiment.
4. **Historical snapshot & non-commercial license:** Data ends in 2018 (`CC BY-NC-SA 4.0`). Findings do not reflect current Brazilian carrier SLAs and may not be used commercially without separate licensing.
5. **Unresolved orders excluded from training/scoring:** 1,183 handed-off orders lack a customer delivery timestamp (1,107 `shipped`, 69 `canceled`, 7 `delivered`), which may slightly under-represent lost-in-transit failures; these counts are reported explicitly per slice.
6. **Binned approximation for dynamic AP:** Fine 1,000-bin aggregation matches full-test AP within `0.001`; very small filtered slices with sparse positives have wide sampling uncertainty.
