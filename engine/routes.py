"""Optional FastAPI custom routes attached via engine.custom_routes(app)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query

from engine.service_core import _load_store, build_timeline_payload


def custom_routes(app: FastAPI) -> None:
    """Attach promise-date-specific read-only evidence routes to the common FastAPI app."""

    @app.get("/api/v1/timeline")
    def get_timeline(
        start_date: str | None = Query(default=None),
        end_date: str | None = Query(default=None),
        route: str | None = Query(default=None),
        shipping_scope: str | None = Query(default=None),
    ) -> dict[str, Any]:
        params = {
            k: v
            for k, v in {
                "start_date": start_date,
                "end_date": end_date,
                "route": route,
                "shipping_scope": shipping_scope,
            }.items()
            if v is not None
        }
        try:
            return build_timeline_payload(params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/evaluation")
    def get_evaluation() -> dict[str, Any]:
        return _load_store()["evaluation"]

    @app.get("/api/v1/eda")
    def get_eda() -> dict[str, Any]:
        return _load_store()["eda"]

    @app.get("/api/v1/manifest")
    def get_manifest() -> dict[str, Any]:
        return _load_store()["manifest"]
