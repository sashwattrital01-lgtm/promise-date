# Promise Date

Delivery late-risk prediction and budgeted review analytics for Brazilian e-commerce using the **Olist v2** public dataset (`CC BY-NC-SA 4.0`).

At carrier handoff (`order_delivered_carrier_date`), the engine estimates the probability that customer delivery arrives strictly after the promised calendar day (on-time includes any time on the promised date). Multi-seller orders are aggregated to strictly one row per order; already-overdue, unresolved, immature right-censored, and timestamp-anomaly cohorts are separated explicitly.

## Quickstart (Offline Ready)

The repository ships compact, aggregate-only derived artifacts (`data/derived/*.json`, ~685 KB) and a trained model card/bundle (`artifacts/`, ~369 KB) with **no raw records, IDs, or PII**.

```powershell
uv sync --python 3.11
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

## Public Engine Interface

```python
from engine import catalog, analyze, custom_routes

meta = catalog()          # title, description, source, source_url, snapshot, methods, controls (5)
result = analyze({})      # metrics (4), chart (daily measured vs predicted %), rows, note, extra
```

Attach optional read-only FastAPI endpoints with `custom_routes(app)`:
- `GET /api/v1/timeline` — filtered order lifecycle timeline, stage quantiles, risk-tier profiles, daily stage means
- `GET /api/v1/evaluation` — full train/val/test metrics, calibration comparison, bootstrap 95% CIs, permutation importance
- `GET /api/v1/eda` — scripted EDA summaries and cohort accounting
- `GET /api/v1/manifest` — source URL, archive SHA-256, license attribution, artifact sizes

## Rebuilding from Source

```powershell
# Automated resilient download (gitignored data/raw/) + ETL + EDA + training + derived artifacts
uv run --locked python -m engine.build

# Rebuild offline using cached ZIP
uv run --locked python -m engine.build --offline
```

See [docs/methods.md](docs/methods.md) for exact math, data provenance, calibration findings, and limitations.

## Attribution & License

Data: Olist & André Sionek (2018), *Brazilian E-Commerce Public Dataset by Olist (v2)*, Kaggle (`https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce`), licensed under **CC BY-NC-SA 4.0** (Non-Commercial, Attribution, ShareAlike). Only compact aggregated derived evidence is distributed in this repository.
