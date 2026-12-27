"""Tests for FastAPI custom_routes(app) endpoints."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from engine import custom_routes


def _make_client() -> TestClient:
    app = FastAPI()
    custom_routes(app)
    return TestClient(app)


def test_timeline_route_default_and_filtered() -> None:
    client = _make_client()
    r = client.get("/api/v1/timeline")
    assert r.status_code == 200
    body = r.json()
    assert len(body["stage_definitions"]) == 5
    assert body["filtered_stage_means"]["orders"] > 0
    assert len(body["daily_stage_trend"]) >= 12
    assert len(body["risk_tier_timelines"]) >= 3
    assert len(body["outcome_profiles"]) >= 2

    r2 = client.get(
        "/api/v1/timeline",
        params={"start_date": "2018-07-01", "end_date": "2018-07-31", "route": "SE->SE"},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["filters"]["route"] == "SE->SE"
    assert b2["filtered_stage_means"]["orders"] < body["filtered_stage_means"]["orders"]

    r_bad = client.get(
        "/api/v1/timeline", params={"start_date": "2018-08-10", "end_date": "2018-08-01"}
    )
    assert r_bad.status_code == 400


def test_evaluation_eda_and_manifest_routes() -> None:
    client = _make_client()
    for path, required_key in [
        ("/api/v1/evaluation", "metrics"),
        ("/api/v1/eda", "monthly_trend"),
        ("/api/v1/manifest", "raw_archive"),
    ]:
        r = client.get(path)
        assert r.status_code == 200
        data = r.json()
        assert required_key in data
