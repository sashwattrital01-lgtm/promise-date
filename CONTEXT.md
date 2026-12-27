# Promise Date

## Decision and scope

Delivery risk in Brazil. Olist v2 actual ZIP via https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce (verified). At carrier handoff estimate probability of customer delivery after promised calendar day, on-time includes any time same date. One row per order using item aggregates. Separate already overdue and unresolved. Temporal train/validation/test, matured labels only, calibration and slack baseline, Brier, AP, route breakdown, budgeted review. Controls date window, route/region, review capacity. Serve an order timeline and daily measured vs predicted delay trend. Respect non-commercial terms, ship small permitted derived evidence and attribution, never raw records. See #4.

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.

## Module log

The design is approved. The analytical branch owns the next entry.

### Backend implementation handoff (`feat/analytics`, 2026-12-27)

- **Package modules (`engine/`):**
  - `engine/__init__.py` — exports `catalog`, `analyze`, `custom_routes`.
  - `engine/constants.py` — public URL, `CC BY-NC-SA 4.0` attribution, IBGE 5-macro-region UF map, paths, `NUM_PROB_BINS=1000`, `MATURITY_BUFFER_DAYS=28`.
  - `engine/ingest.py` — resilient streaming `GET` downloader for `https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce` (timeouts, retries with backoff, `.part` atomic rename, ZIP CRC + required CSV validation, corrupt-cache recovery, credential-free manifest). Note: Kaggle API returns `404` on `HEAD` and `302` → ZIP on `GET`.
  - `engine/etl.py` — validates 99,441 unique `order_id`s, aggregates multi-item (9,803) / multi-seller (1,278; max 5 sellers; 510 multi-state) / payments / zip-prefix median haversine distance to 1 row/order, excludes reviews, enforces calendar-day target (correcting 1,291 midnight same-day orders), separates already overdue (329), unresolved no handoff (1,783), unresolved in-transit/canceled (1,183), immature right-censored (203), and timestamp anomalies (188).
  - `engine/eda.py` — reproducible scripted EDA (`data/derived/eda_summary.json`).
  - `engine/features.py` — 53 handoff-time-safe features (46 numeric, 7 categorical) including stationary label-free 14d/60d surge and route-share ratios; strict leakage assertions; calendar-month purged split (`MATURITY_BUFFER_DAYS=28`).
  - `engine/modeling.py` — slack baseline (`LogisticRegression` on `slack_days`), L2 logistic regression, `HistGradientBoostingClassifier`, 5-fold train-OOF and 5-fold val-CV calibration comparison, validation-Brier selection over the stable train-anchored pool, Murphy Brier decomposition, ECE, budgeted review curve, 400-resample bootstrap 95% CIs, validation permutation importance.
  - `engine/artifacts.py` — writes compact aggregate-only `data/derived/*.json` (684,840 bytes total; zero raw records/IDs/zip prefixes) and `artifacts/model.joblib` + `model_card.json` (369,001 bytes total).
  - `engine/build.py` — CLI `python -m engine.build` (`--offline`, `--force-download`).
  - `engine/service_core.py` — offline LRU-cached `catalog()` and `analyze(params)` with strict validation, Wilson 95% CI trend bands, route breakdown rows, 1,000-bin PR-AUC/ECE/budgeted review, timeline payload, and supported empty-slice handling.
  - `engine/routes.py` — `custom_routes(app)` attaching `GET /api/v1/timeline`, `/api/v1/evaluation`, `/api/v1/eda`, `/api/v1/manifest`.
- **Derived artifact schemas (`data/derived/`):**
  - `manifest.json` (source/license/SHA-256/snapshot/artifact sizes, `no_raw_records_shipped: true`)
  - `eda_summary.json` (audit, target definition check, monthly/slack/distance/multi-seller/scope/dow/state profiles, feature quantiles)
  - `evaluation.json` (split metadata, feature lists, `calibration_comparison`, full metrics across train/val/test, `test_bootstrap_95ci`, `test_budgeted_review`, `validation_permutation_importance`, `test_route_breakdown`)
  - `route_summary.json` (held-out route-level model vs slack baseline metrics + overdue counts)
  - `daily_route_bins.json` (524 KB columnar arrays: `model_rows` & `baseline_rows` keyed by `[d_idx, r_idx, same_state, bin]` with `num_prob_bins=1000`)
  - `status_daily.json` (19 KB daily cohort counts from test start + `global_unresolved_no_handoff`)
  - `timeline_summary.json` (50 KB stage definitions, `(route, outcome)` stage quantiles, risk-tier median timelines, daily stage sums)
- **Public API contract:**
  - `catalog()` controls (5): `start_date` (date, `2018-06-01`..`2018-08-29`), `end_date` (date), `route` (select: `ALL`, `SE->SE`, `SE->S`, `S->SE`, `SE->NE`, `SE->CW`, `S->S`, `SE->N`, `NE->SE`, `Other`), `shipping_scope` (select: `all`, `intra_state`, `inter_state`), `review_capacity` (range: `5`..`50`, step `5`, default `15`, unit `%`).
  - `analyze(params)` returns `{metrics[4], chart{title,unit,a,b,points(77 daily)}, rows(9 routes, 12 flat keys), note, extra{filters,cohorts,budgeted_review,calibration,baseline_comparison,timeline,data_provenance}}`.
  - Extra FastAPI routes via `custom_routes(app)`: `GET /api/v1/timeline` (query: `start_date`, `end_date`, `route`, `shipping_scope`; returns 400 on invalid inputs), `GET /api/v1/evaluation`, `GET /api/v1/eda`, `GET /api/v1/manifest`.
- **Data dates & verified archive:**
  - Raw ZIP SHA-256: `967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784` (44,717,580 bytes, `CC BY-NC-SA 4.0`).
  - Snapshot: `2018-10-17` | Maturity cutoff: `2018-09-19` (28-day buffer).
  - Train: `2016-10-08`..`2018-02-23` (`n=51,197`, `5.31%` late; 12,198 tail purged).
  - Val: `2018-04-02`..`2018-05-03` (`n=3,005`, `8.05%` late; 10,750 tail purged).
  - Held-out Test: `2018-06-01`..`2018-08-29` (`n=18,605`, `567` late, `3.05%` late, 77 active days).
- **Actual held-out test metrics:**
  - Selected model: `logistic_isotonic_train_oof` (chosen by val Brier `0.060659` from train-anchored pool; no test peeking).
  - Exact test: Brier `0.025825` vs slack baseline `0.029383` (`-12.1%`, BSS `+0.121`, bootstrap 95% CI reduction `[+0.002418, +0.004840]`), AP `0.3806` vs `0.3062` (`+0.0744`), ROC-AUC `0.8418` vs `0.7917`, ECE `0.03748` (`3.75%`) vs `0.03911` (`3.91%`).
  - Offline 1,000-bin default `analyze({})`: Brier `0.02582`, AP `0.3797` (slack AP `0.3062`), Recall @ 15% review `62.94%` (`356.9/567` late caught, `+19.1` / `+3.37 pp` vs slack baseline, lift `4.20x`), ECE `3.75%` (predicted `6.76%` vs measured `3.05%`).
  - Side-by-side: uncalibrated logistic Brier `0.026008` / AP `0.3988`; uncalibrated HGBT Brier `0.027481` / AP `0.3574`; train-OOF isotonic HGBT Brier `0.027803` / AP `0.3396`.
- **Refresh & verification commands:**
  - `uv sync --python 3.11`
  - `uv run --locked python -m engine.build` (or `--offline`)
  - `uv run --locked pytest -q` → **32 passed** (exit 0; 1 benign `StarletteDeprecationWarning` on `httpx`/`TestClient`).
  - `uv run --locked ruff check .` → **All checks passed!** (exit 0).
  - `uv run --locked ruff format --check .` → **18 files already formatted** (exit 0).
- **Limitations:** 2018 Brazil strike prevalence shifts (`val` `8.05%` vs `test` `3.05%`; predicted mean `6.76%` vs `3.05%` observed — live deployment needs rolling base-rate recalibration), val-fit calibrators overshot test (`0.0338`–`0.0354` Brier), no carrier/weather/hub scan features, illustrative `35%` intervention effectiveness assumption, 1,183 unresolved handed-off orders excluded and reported separately, non-commercial `CC BY-NC-SA 4.0` historical snapshot. See [docs/methods.md](docs/methods.md).

## Service integration

Verified f71f4ce with the FastAPI service on 27 December 2026. The 45 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. `Experience.tsx` implements the on-time delivery view. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 45 Python tests and 4 browser tests, including all 5 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
