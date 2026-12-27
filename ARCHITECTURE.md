# Promise Date architecture

## Decision

Delivery risk in Brazil. Olist v2 actual ZIP via https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce (verified). At carrier handoff estimate probability of customer delivery after promised calendar day, on-time includes any time same date. One row per order using item aggregates. Separate already overdue and unresolved. Temporal train/validation/test, matured labels only, calibration and slack baseline, Brier, AP, route breakdown, budgeted review. Controls date window, route/region, review capacity. Serve an order timeline and daily measured vs predicted delay trend. Respect non-commercial terms, ship small permitted derived evidence and attribution, never raw records. See #4.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
