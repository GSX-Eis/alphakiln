"""Read-only FastAPI application and offline SPA host for the AlphaKiln dashboard."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
import pandas as pd

from utils.bar_evaluation.schema import BarEvaluationPreconditionError

from . import data_adapter as adapter

DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"
_FORBIDDEN_FALLBACK_ROOTS = frozenset({
    "bin", "boot", "dev", "etc", "home", "lib", "private", "proc",
    "root", "sbin", "sys", "tmp", "users", "usr", "var", "volumes", "windows",
})


def _parse_id_list(raw_ids: Sequence[str] | None) -> list[str] | None:
    if raw_ids is None:
        return None
    parsed = [part.strip() for chunk in raw_ids for part in chunk.split(",") if part.strip()]
    if not parsed:
        raise ValueError("ids parameter must contain at least one non-empty identifier")
    return parsed


def _validate_brush_timestamp(raw: str | None, field_name: str) -> str | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or pd.isna(pd.Timestamp(text)):
        raise ValueError(f"{field_name} must be a valid timestamp, got {raw!r}")
    return text


def _build_filters(
    *,
    slot_id: str | None = None,
    frequency: str | None = None,
    analysis_mode: str | None = None,
    split: str | None = None,
    calibration_status: str | None = None,
    calendar_id: str | None = None,
    search: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    return {
        "slot_id": slot_id,
        "frequency": frequency,
        "analysis_mode": analysis_mode,
        "split": split,
        "calibration_status": calibration_status,
        "calendar_id": calendar_id,
        "search": search,
        "limit": limit,
        "offset": offset,
    }


def _has_traversal(request: Request, rel_path: str) -> bool:
    raw_bytes = request.scope.get("raw_path") or b""
    raw_decoded = unquote(raw_bytes.decode("latin-1"))
    for candidate in (raw_decoded, request.url.path, rel_path):
        if "\\" in candidate or ".." in candidate.split("/"):
            return True
    return False


def _resolve_safe_file(static_root: Path, candidate: Path) -> Path | None:
    if not (candidate.exists() or candidate.is_symlink()):
        return None
    resolved = candidate.resolve()
    if not resolved.is_relative_to(static_root):
        raise PermissionError("Path escapes static directory")
    return resolved if resolved.is_file() else None


def _serve_static(static_root: Path, request: Request, rel_path: str) -> Response:
    if _has_traversal(request, rel_path):
        return JSONResponse(status_code=403, content={"detail": "Forbidden path"})
    index_file = static_root / "index.html"
    if not index_file.is_file():
        return JSONResponse(
            status_code=503,
            content={"detail": "Dashboard static assets are not built; build tools/dashboard/frontend first."},
        )
    clean_rel = rel_path.lstrip("/")
    if clean_rel == "assets" or clean_rel.startswith("assets/"):
        assets_root = (static_root / "assets").resolve()
        if not assets_root.is_relative_to(static_root):
            return JSONResponse(status_code=403, content={"detail": "Forbidden path"})
        target = _resolve_safe_file(static_root, static_root / clean_rel)
        if target is None or not target.is_relative_to(assets_root):
            return JSONResponse(status_code=404, content={"detail": "Static asset not found"})
        return FileResponse(target)
    if clean_rel == "":
        target = _resolve_safe_file(static_root, index_file)
        if target is None:
            return JSONResponse(status_code=404, content={"detail": "index.html not found"})
        return FileResponse(target)
    candidate = static_root / clean_rel
    if candidate.exists() or candidate.is_symlink():
        target = _resolve_safe_file(static_root, candidate)
        if target is None:
            return JSONResponse(status_code=404, content={"detail": "Static resource not found"})
        return FileResponse(target)
    first_segment = clean_rel.split("/", 1)[0].lower()
    if Path(clean_rel).suffix or first_segment in _FORBIDDEN_FALLBACK_ROOTS:
        return JSONResponse(status_code=404, content={"detail": "Static resource not found"})
    target = _resolve_safe_file(static_root, index_file)
    if target is None:
        return JSONResponse(status_code=404, content={"detail": "index.html not found"})
    return FileResponse(target)


def create_app(
    db_path: Path | str,
    *,
    static_dir: Path | None = None,
    synthesis_dir: Path | str | None = None,
    backtest_dir: Path | str | None = None,
    harness_root: Path | str | None = None,
) -> FastAPI:
    """Create the strictly read-only AlphaKiln FastAPI application."""
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    resolved_db = Path(db_path).expanduser().resolve()
    static_root = (Path(static_dir) if static_dir is not None else DEFAULT_STATIC_DIR).expanduser().resolve()
    synthesis_root = Path(synthesis_dir).expanduser().resolve() if synthesis_dir is not None and str(synthesis_dir).strip() else None
    backtest_root = Path(backtest_dir).expanduser().resolve() if backtest_dir is not None and str(backtest_dir).strip() else None
    harness_dir: Path | str | None = harness_root if harness_root is not None and str(harness_root).strip() else None

    app = FastAPI(title="AlphaKiln Dashboard", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def _security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(BarEvaluationPreconditionError)
    async def _handle_precondition(_request: Request, exc: BarEvaluationPreconditionError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def _handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(LookupError)
    async def _handle_lookup_error(_request: Request, exc: LookupError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(PermissionError)
    async def _handle_permission_error(_request: Request, exc: PermissionError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, _exc: Exception) -> JSONResponse:
        headers = {"X-Content-Type-Options": "nosniff"}
        if request.url.path.startswith("/api/"):
            headers["Cache-Control"] = "no-store"
        return JSONResponse(status_code=500, content={"detail": "Internal server error"}, headers=headers)

    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        caps = adapter.inspect_database_capabilities(resolved_db)
        if synthesis_root is not None or backtest_root is not None:
            from . import portfolio_adapter

            mounts = portfolio_adapter.inspect_portfolio_mounts(
                synthesis_dir=synthesis_root,
                backtest_dir=backtest_root,
            )
        else:
            mounts = {
                "synthesis_mounted": False,
                "synthesis_run_count": 0,
                "backtest_mounted": False,
                "backtest_run_count": 0,
            }
        if harness_dir is not None:
            from . import harness_plugin

            harness = harness_plugin.inspect_harness_root(harness_dir)
        else:
            harness = {
                "harness_attached": False,
                "harness_db_found": False,
                "harness_db_kind": None,
                "harness_degraded": False,
                "harness_contract_mode": "unavailable",
                "harness_contract_version": None,
                "harness_warnings": [],
            }
        return {
            **caps,
            "status": "ok" if caps["db_exists"] else "missing_db",
            "db_path": str(resolved_db),
            "synthesis_mounted": mounts["synthesis_mounted"],
            "synthesis_run_count": mounts["synthesis_run_count"],
            "backtest_mounted": mounts["backtest_mounted"],
            "backtest_run_count": mounts["backtest_run_count"],
            "harness_attached": harness["harness_attached"],
            "harness_db_found": harness["harness_db_found"],
            "harness_db_kind": harness["harness_db_kind"],
            "harness_degraded": harness["harness_degraded"],
            "harness_contract_mode": harness["harness_contract_mode"],
            "harness_contract_version": harness["harness_contract_version"],
            "harness_warnings": harness["harness_warnings"],
            "mounts": {
                "synthesis_mounted": mounts["synthesis_mounted"],
                "synthesis_run_count": mounts["synthesis_run_count"],
                "backtest_mounted": mounts["backtest_mounted"],
                "backtest_run_count": mounts["backtest_run_count"],
            },
        }

    @app.get("/api/factor-space")
    def get_factor_space(
        slot_id: str | None = None,
        frequency: str | None = None,
        analysis_mode: str | None = None,
        split: str | None = None,
        calibration_status: str | None = None,
        calendar_id: str | None = None,
        search: str | None = None,
        limit: int | None = Query(default=None, ge=1),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        payload = adapter.build_factor_space_payload(
            resolved_db,
            _build_filters(
                slot_id=slot_id, frequency=frequency, analysis_mode=analysis_mode,
                split=split, calibration_status=calibration_status, calendar_id=calendar_id,
                search=search, limit=limit, offset=offset,
            ),
        )
        return {**payload, "total_count": payload["funnel"]["total"]}

    @app.get("/api/factors/correlation")
    def get_factors_correlation(
        slot_id: str | None = None,
        frequency: str | None = None,
        analysis_mode: str | None = None,
        split: str | None = None,
        calibration_status: str | None = None,
        calendar_id: str | None = None,
        search: str | None = None,
        ids: list[str] | None = Query(default=None),
        max_factors: int = Query(default=20, ge=1, le=50),
    ) -> dict[str, Any]:
        return adapter.build_correlation_payload(
            resolved_db,
            _build_filters(
                slot_id=slot_id, frequency=frequency, analysis_mode=analysis_mode,
                split=split, calibration_status=calibration_status, calendar_id=calendar_id,
                search=search,
            ),
            ids=_parse_id_list(ids),
            max_factors=max_factors,
        )

    @app.get("/api/factors/compare")
    def get_factors_compare(
        ids: list[str] = Query(...),
        split: str | None = None,
        frequency: str | None = None,
    ) -> dict[str, Any]:
        parsed = _parse_id_list(ids)
        assert parsed is not None
        return adapter.build_compare_payload(resolved_db, parsed, split=split, frequency=frequency)

    @app.get("/api/factors/{factor_ref}/tearsheet")
    def get_factor_tearsheet(
        factor_ref: str,
        split: str | None = None,
        horizon_bars: int | None = Query(default=None, ge=1),
        frequency: str | None = None,
        instrument_id: str | None = None,
        brush_start: str | None = None,
        brush_end: str | None = None,
        rolling_window: int = Query(default=20, ge=2, le=252),
    ) -> dict[str, Any]:
        return adapter.build_tearsheet_payload(
            resolved_db,
            factor_ref,
            split=split,
            horizon_bars=horizon_bars,
            frequency=frequency,
            instrument_id=instrument_id,
            brush_start=_validate_brush_timestamp(brush_start, "brush_start"),
            brush_end=_validate_brush_timestamp(brush_end, "brush_end"),
            rolling_window=rolling_window,
        )

    @app.get("/api/runs/{identity_hash}/provenance")
    def get_run_provenance(identity_hash: str) -> dict[str, Any]:
        return adapter.build_provenance_payload(resolved_db, identity_hash)

    @app.get("/api/synthesis/runs")
    def get_synthesis_runs(method: str | None = None, search: str | None = None) -> dict[str, Any]:
        if synthesis_root is None:
            return {"mounted": False, "runs": [], "total_count": 0, "methods": [], "method_comparisons": []}
        from . import portfolio_adapter

        return portfolio_adapter.build_synthesis_runs_payload(synthesis_root, method=method, search=search)

    @app.get("/api/synthesis/{run_id}")
    def get_synthesis_run(request: Request, run_id: str) -> dict[str, Any]:
        if _has_traversal(request, run_id):
            raise PermissionError("Path traversal forbidden")
        if synthesis_root is None:
            raise LookupError("Synthesis directory is not mounted")
        from . import portfolio_adapter

        return portfolio_adapter.build_synthesis_detail_payload(synthesis_root, run_id)

    @app.get("/api/backtest/runs")
    def get_backtest_runs(search: str | None = None) -> dict[str, Any]:
        if backtest_root is None:
            return {"mounted": False, "runs": [], "total_count": 0}
        from . import portfolio_adapter

        return portfolio_adapter.build_backtest_runs_payload(backtest_root, search=search)

    @app.get("/api/backtest/{run_id}")
    def get_backtest_run(
        request: Request,
        run_id: str,
        brush_start: str | None = None,
        brush_end: str | None = None,
    ) -> dict[str, Any]:
        if _has_traversal(request, run_id):
            raise PermissionError("Path traversal forbidden")
        if backtest_root is None:
            raise LookupError("Backtest directory is not mounted")
        from . import portfolio_adapter

        return portfolio_adapter.build_backtest_detail_payload(
            backtest_root,
            run_id,
            brush_start=_validate_brush_timestamp(brush_start, "brush_start"),
            brush_end=_validate_brush_timestamp(brush_end, "brush_end"),
        )

    def _unmounted_harness(extra: dict[str, Any]) -> dict[str, Any]:
        return {
            "harness_attached": False,
            "degraded": True,
            "warnings": ["harness_root is not mounted"],
            "contract_mode": "unavailable",
            "contract_version": None,
            **extra,
        }

    @app.get("/api/harness/overview")
    def get_harness_overview(
        pool_id: str | None = None,
        eval_limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        if harness_dir is None:
            return _unmounted_harness({
                "db_found": False, "db_kind": None, "total_factors": 0,
                "lifecycle_funnel": {"implemented": 0, "aligned": 0, "evaluated": 0, "promoted": 0, "archived": 0},
                "pools": [], "pool_qualifications": {}, "pool_qualifications_by_pool": {}, "status_summary": None,
                "review_queue": [], "admission_evidence": [], "rejected_factors": [], "recent_evaluations": [],
                "availability": {"lineage": False, "pool_qualifications": False, "evaluation_history": False},
            })
        from . import harness_plugin

        return harness_plugin.build_harness_overview_payload(harness_dir, pool_id=pool_id, eval_limit=eval_limit)

    @app.get("/api/harness/lineage")
    def get_harness_lineage(
        pool_id: str | None = None,
        taxonomy_l1: str | None = None,
        status: str | None = None,
        search: str | None = None,
        qualification_status: str | None = None,
        sort_by: str | None = None,
        sort_dir: str | None = None,
    ) -> dict[str, Any]:
        if harness_dir is None:
            return _unmounted_harness({
                "factors": [], "total_count": 0, "pools": [], "taxonomy_l1_values": [], "statuses": [],
                "review_queue": [], "lineage_tree": [], "lineage_edges": [], "family_available": False,
                "family_unavailable_reason": "Factor families require the Harness dashboard_v1_factor_lineage view contract.",
                "availability": {"lineage": False, "pool_qualifications": False},
            })
        from . import harness_plugin

        return harness_plugin.build_harness_lineage_payload(
            harness_dir, pool_id=pool_id, taxonomy_l1=taxonomy_l1, status=status, search=search,
            qualification_status=qualification_status, sort_by=sort_by, sort_dir=sort_dir,
        )

    @app.get("/api/harness/coverage")
    def get_harness_coverage(pool_id: str | None = None) -> dict[str, Any]:
        if harness_dir is None:
            return _unmounted_harness({
                "score_tiers": ["elite", "strong", "moderate", "weak", "marginal", "unscored"],
                "qualification_statuses": ["synthesis_eligible", "watch", "pending", "redundant", "rejected", "evidence_blocked", "unqualified"],
                "taxonomy_l1_values": [], "matrix": [], "cells": [], "qualification_cells": [],
                "family_available": False,
                "family_unavailable_reason": "Factor families require the Harness dashboard_v1_factor_lineage view contract.",
                "family_summary": [],
                "availability": {"lineage": False, "pool_qualifications": False},
            })
        from . import harness_plugin

        return harness_plugin.build_harness_coverage_payload(harness_dir, pool_id=pool_id)

    @app.get("/api/harness/algorithms")
    def get_harness_algorithms(pool_id: str | None = None, default_pool_id: str | None = None) -> dict[str, Any]:
        if harness_dir is None:
            return _unmounted_harness({
                "pools": [], "mainline_anchors": [], "exploration_coverage": {}, "recent_runs": [],
                "qualified_factor_evidence": {
                    "version": None, "status": None, "updated_at": None, "eligible_factor_count": 0,
                    "stock_pool_suffix": None, "factor_evidence_protocol": None, "factors": [],
                },
                "availability": {"qualified_factor_evidence": False, "algorithm_memory": False},
            })
        from . import harness_plugin

        return harness_plugin.build_harness_algorithms_payload(
            harness_dir, pool_id=pool_id, default_pool_id=default_pool_id,
        )

    @app.get("/api/{api_path:path}")
    def api_not_found(request: Request, api_path: str) -> JSONResponse:
        if _has_traversal(request, api_path):
            return JSONResponse(status_code=403, content={"detail": "Forbidden path"})
        return JSONResponse(status_code=404, content={"detail": f"Unknown API endpoint: /api/{api_path}"})

    @app.get("/{full_path:path}")
    def serve_spa(request: Request, full_path: str = "") -> Response:
        return _serve_static(static_root, request, full_path)

    return app
