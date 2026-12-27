"""Tests for the common engine catalog() and analyze(params) interface contract."""

from __future__ import annotations

import json
import math

import pytest

from engine import analyze, catalog


def _assert_finite_json_safe(obj: object) -> None:
    encoded = json.dumps(obj, allow_nan=False)
    assert isinstance(encoded, str)


def test_catalog_contract() -> None:
    cat = catalog()
    _assert_finite_json_safe(cat)
    required = {"title", "description", "source", "source_url", "snapshot", "methods", "controls"}
    assert required.issubset(cat.keys())
    for str_key in ("title", "description", "source", "source_url", "snapshot"):
        assert isinstance(cat[str_key], str) and cat[str_key].strip()
    assert cat["source_url"].startswith("https://")
    assert isinstance(cat["methods"], list) and len(cat["methods"]) >= 3
    assert all(isinstance(m, str) for m in cat["methods"])

    controls = cat["controls"]
    assert 3 <= len(controls) <= 6
    keys = set()
    for ctrl in controls:
        assert {"key", "label", "type", "default"}.issubset(ctrl.keys())
        keys.add(ctrl["key"])
        ctype = ctrl["type"]
        if ctype == "select":
            vals = [opt["value"] for opt in ctrl["options"]]
            assert ctrl["default"] in vals
            assert all(
                isinstance(opt["value"], str) and isinstance(opt["label"], str)
                for opt in ctrl["options"]
            )
        elif ctype == "range":
            assert isinstance(ctrl["min"], (int, float))
            assert isinstance(ctrl["max"], (int, float))
            assert isinstance(ctrl["step"], (int, float))
            assert ctrl["min"] <= ctrl["default"] <= ctrl["max"]
        elif ctype == "date":
            assert ctrl["min"] <= ctrl["default"] <= ctrl["max"]
        else:
            pytest.fail(f"Unsupported control type: {ctype}")
    assert keys == {"start_date", "end_date", "route", "shipping_scope", "review_capacity"}


def test_analyze_default_contract_and_determinism() -> None:
    res1 = analyze({})
    res2 = analyze(None)
    _assert_finite_json_safe(res1)
    assert res1 == res2

    assert set(res1.keys()) == {"metrics", "chart", "rows", "note", "extra"}
    assert isinstance(res1["metrics"], list) and len(res1["metrics"]) == 4
    for m in res1["metrics"]:
        assert set(m.keys()) == {"label", "value", "unit", "detail"}
        assert isinstance(m["label"], str) and m["label"]
        assert isinstance(m["unit"], str)
        assert isinstance(m["detail"], str) and m["detail"]
        if m["value"] is not None:
            assert isinstance(m["value"], (int, float)) and math.isfinite(m["value"])
        if m["unit"] == "%":
            assert 0.0 <= m["value"] <= 100.0

    chart = res1["chart"]
    assert set(chart.keys()) == {"title", "unit", "a", "b", "points"}
    assert chart["unit"] == "%"
    assert 12 <= len(chart["points"]) <= 500
    for pt in chart["points"]:
        assert {"x", "a", "b"}.issubset(pt.keys())
        assert isinstance(pt["x"], str)
        assert 0.0 <= pt["a"] <= 100.0
        assert 0.0 <= pt["b"] <= 100.0
        assert 0.0 <= pt["lo"] <= pt["hi"] <= 100.0

    rows = res1["rows"]
    assert len(rows) >= 3
    first_keys = set(rows[0].keys())
    for row in rows:
        assert set(row.keys()) == first_keys
        for v in row.values():
            assert v is None or isinstance(v, (str, int, float, bool))

    assert isinstance(res1["note"], str) and len(res1["note"]) > 20
    assert "<" not in res1["note"] and ">" not in res1["note"]
    assert "timeline" in res1["extra"]
    assert "budgeted_review" in res1["extra"]
    assert "cohorts" in res1["extra"]


def test_controls_materially_change_outputs() -> None:
    cat = catalog()
    base = analyze({})

    # Changing review_capacity changes recall and reviewed order counts
    cap_high = analyze({"review_capacity": 40})
    assert cap_high["metrics"][2]["label"] != base["metrics"][2]["label"]
    assert cap_high["metrics"][2]["value"] > base["metrics"][2]["value"]
    assert (
        cap_high["extra"]["budgeted_review"]["selected"]["reviewed_orders"]
        > base["extra"]["budgeted_review"]["selected"]["reviewed_orders"]
    )

    # Filtering by route changes orders and rows
    route_ctrl = next(c for c in cat["controls"] if c["key"] == "route")
    non_all = next(o["value"] for o in route_ctrl["options"] if o["value"] != "ALL")
    by_route = analyze({"route": non_all})
    assert len(by_route["rows"]) == 1
    assert by_route["rows"][0]["Route"] == non_all
    assert by_route["rows"][0]["Orders"] < sum(r["Orders"] for r in base["rows"])

    # Filtering by shipping_scope changes counts
    intra = analyze({"shipping_scope": "intra_state"})
    inter = analyze({"shipping_scope": "inter_state"})
    n_intra = sum(r["Orders"] for r in intra["rows"])
    n_inter = sum(r["Orders"] for r in inter["rows"])
    n_all = sum(r["Orders"] for r in base["rows"])
    assert n_intra > 0 and n_inter > 0
    assert n_intra + n_inter == n_all

    # Filtering date window trims chart points
    start_ctrl = next(c for c in cat["controls"] if c["key"] == "start_date")
    narrow = analyze({"start_date": "2018-07-01", "end_date": "2018-07-31"})
    assert len(narrow["chart"]["points"]) < len(base["chart"]["points"])
    assert all(p["x"] >= "2018-07-01" and p["x"] <= "2018-07-31" for p in narrow["chart"]["points"])
    assert start_ctrl["min"] <= "2018-07-01" <= start_ctrl["max"]


def test_supported_empty_slice_returns_clean_payload() -> None:
    # Single Saturday/Sunday or low-volume route + intra_state often has 0 orders
    # Use a route between two different macro-regions with intra_state (guaranteed 0!)
    res = analyze({"route": "SE->NE", "shipping_scope": "intra_state"})
    _assert_finite_json_safe(res)
    assert res["rows"] == []
    assert res["chart"]["points"] == []
    assert all(m["value"] is None for m in res["metrics"])
    assert "No eligible matured orders" in res["note"]


@pytest.mark.parametrize(
    "bad_params",
    [
        {"start_date": "2018-08-10", "end_date": "2018-08-01"},
        {"start_date": "2010-01-01"},
        {"end_date": "2025-01-01"},
        {"start_date": "not-a-date"},
        {"route": "INVALID->ZZ"},
        {"shipping_scope": "teleport"},
        {"review_capacity": 0},
        {"review_capacity": 100},
        {"review_capacity": True},
        {"review_capacity": float("nan")},
        {"review_capacity": "15"},
    ],
)
def test_invalid_params_raise_value_error(bad_params: dict) -> None:
    with pytest.raises(ValueError):
        analyze(bad_params)
