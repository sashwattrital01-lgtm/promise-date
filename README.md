# Promise Date

**Late delivery risk at carrier handoff**

Decide which Brazilian shipping lanes deserve a closer look when the carrier takes custody. Change the review share, dates and route, then compare the predicted late rate with observed late orders.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md) · [Engine guide](docs/engine.md)

![Promise Date dashboard showing on-time delivery for the default scenario](docs/desktop.png)

## What the default run shows

In the default historical window, prioritizing 15% of orders covers about 63% of late deliveries. Measured lateness is lower than average predicted risk. Treat the calibration gap as a reason to validate before intervening.

| Measure | Result |
| --- | ---: |
| Brier Score | 0.0258 |
| Average Precision | 0.3797 |
| Late Recall @ 15% Review | 62.94% |
| Calibration Error (ECE) | 3.75% |

`start_date=2018-06-01` · `end_date=2018-08-29` · `route=ALL` · `shipping_scope=all` · `review_capacity=15`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/promise-date.git
cd promise-date
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t promise-date .
docker run --rm -p 127.0.0.1:8000:8000 promise-date
```

## Method and scope

The outcome is 1 when delivery occurs after the promised local calendar day. A logistic score is calibrated with out-of-fold isotonic regression from the training period. The Brier score is the average of (probability − outcome)². A slack-only model supplies the benchmark. Lane summaries preserve aggregate counts and avoid disclosing customer addresses.

**Data** · [Olist Brazilian E-Commerce Public Dataset, v2, CC BY-NC-SA 4.0](https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

## How the pieces connect

```mermaid
flowchart LR
    A["Olist · Brazil"] --> B["Validate and prepare"]
    B --> C["On-time delivery"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **45 Python tests** and **4 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
