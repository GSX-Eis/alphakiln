"""Read-only FastAPI application and offline SPA host for the AlphaKiln dashboard."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
import pandas as pd
from starlette.exceptions import HTTPException as StarletteHTTPException

from backtest_and_analysis.bar_evaluation.schema import BarEvaluationPreconditionError

from . import analytics as da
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
    pool: str | None = None,
    slot_id: str | None = None,
    frequency: str | None = None,
    analysis_mode: str | None = None,
    split: str | None = None,
    calibration_status: str | None = None,
    calendar_id: str | None = None,
    search: str | None = None,
    holm_only: bool = False,
    rank_ic_min: float | None = None,
    rank_ic_max: float | None = None,
    anomaly_only: bool = False,
    sort_by: str = "rank_ic",
    sort_dir: str = "desc",
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    return {
        "pool": pool,
        "slot_id": slot_id,
        "frequency": frequency,
        "analysis_mode": analysis_mode,
        "split": split,
        "calibration_status": calibration_status,
        "calendar_id": calendar_id,
        "search": search,
        "holm_only": bool(holm_only),
        "rank_ic_min": rank_ic_min,
        "rank_ic_max": rank_ic_max,
        "anomaly_only": bool(anomaly_only),
        "sort_by": sort_by,
        "sort_dir": sort_dir,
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
            content={
                "detail": (
                    "Dashboard static assets are missing from the configured static directory. "
                    "The dashboard ships as an external pre-built read-only bundle under tools/dashboard/static "
                    "(or pass --static-dir pointing to a pre-built bundle)."
                ),
            },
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
    if clean_rel != "correlation" and clean_rel.rstrip("/") == "correlation":
        # index.html loads ./assets/..., which a trailing slash would resolve under /correlation/. One fixed target, not a general slash trim.
        query = request.url.query
        return RedirectResponse("/correlation" + (f"?{query}" if query else ""), status_code=308)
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
) -> FastAPI:
    """Create the strictly read-only AlphaKiln FastAPI application."""
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise BarEvaluationPreconditionError("results_db path must be a nonempty path")
    resolved_db = Path(db_path).expanduser().resolve()
    static_root = (Path(static_dir) if static_dir is not None else DEFAULT_STATIC_DIR).expanduser().resolve()
    synthesis_root = Path(synthesis_dir).expanduser().resolve() if synthesis_dir is not None and str(synthesis_dir).strip() else None
    backtest_root = Path(backtest_dir).expanduser().resolve() if backtest_dir is not None and str(backtest_dir).strip() else None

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

    def _err(status_code: int, detail: Any, error_code: str, headers: dict[str, str] | None = None) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": da.json_safe(detail), "error_code": error_code}, headers=headers)

    @app.exception_handler(BarEvaluationPreconditionError)
    async def _handle_precondition(_request: Request, exc: BarEvaluationPreconditionError) -> JSONResponse:
        return _err(400, str(exc), "precondition_failed")

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return _err(422, [{"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": str(e.get("type", ""))} for e in exc.errors()], "validation_error")

    @app.exception_handler(ValueError)
    async def _handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        status_code = int(getattr(exc, "status_code", 422))
        return _err(status_code, str(exc), getattr(exc, "error_code", "validation_error"))

    @app.exception_handler(LookupError)
    async def _handle_lookup_error(_request: Request, exc: LookupError) -> JSONResponse:
        return _err(404, str(exc), getattr(exc, "error_code", "not_found"))

    @app.exception_handler(PermissionError)
    async def _handle_permission_error(_request: Request, exc: PermissionError) -> JSONResponse:
        return _err(403, str(exc), "forbidden")

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exc(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _err(exc.status_code, str(exc.detail), f"http_{exc.status_code}")

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, _exc: Exception) -> JSONResponse:
        headers = {"X-Content-Type-Options": "nosniff"}
        if request.url.path.startswith("/api/"):
            headers["Cache-Control"] = "no-store"
        return _err(500, "Internal server error", "internal_error", headers=headers)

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
        return {
            **caps,
            "status": "ok" if caps["db_exists"] else "missing_db",
            "db_path": str(resolved_db),
            "synthesis_mounted": mounts["synthesis_mounted"],
            "synthesis_run_count": mounts["synthesis_run_count"],
            "backtest_mounted": mounts["backtest_mounted"],
            "backtest_run_count": mounts["backtest_run_count"],
            "mounts": {
                "synthesis_mounted": mounts["synthesis_mounted"],
                "synthesis_run_count": mounts["synthesis_run_count"],
                "backtest_mounted": mounts["backtest_mounted"],
                "backtest_run_count": mounts["backtest_run_count"],
            },
        }

    @app.get("/api/pools")
    def get_pools() -> dict[str, Any]:
        return adapter.build_pools_payload(resolved_db)

    @app.get("/api/factor-space")
    def get_factor_space(
        pool: str | None = None,
        slot_id: str | None = None,
        frequency: str | None = None,
        analysis_mode: str | None = None,
        split: str | None = None,
        calibration_status: str | None = None,
        calendar_id: str | None = None,
        search: str | None = None,
        holm_only: bool = False,
        rank_ic_min: float | None = None,
        rank_ic_max: float | None = None,
        anomaly_only: bool = False,
        sort_by: str = Query(default="rank_ic"),
        sort_dir: str = Query(default="desc"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        return adapter.build_factor_space_payload(
            resolved_db,
            _build_filters(
                pool=pool, slot_id=slot_id, frequency=frequency, analysis_mode=analysis_mode,
                split=split, calibration_status=calibration_status, calendar_id=calendar_id,
                search=search, holm_only=holm_only, rank_ic_min=rank_ic_min, rank_ic_max=rank_ic_max,
                anomaly_only=anomaly_only, sort_by=sort_by, sort_dir=sort_dir, limit=limit, offset=offset,
            ),
        )

    @app.get("/api/factors/correlation")
    def get_factors_correlation(
        pool: str | None = None,
        slot_id: str | None = None,
        frequency: str | None = None,
        analysis_mode: str | None = None,
        split: str | None = None,
        calibration_status: str | None = None,
        calendar_id: str | None = None,
        search: str | None = None,
        holm_only: bool = False,
        rank_ic_min: float | None = None,
        rank_ic_max: float | None = None,
        anomaly_only: bool = False,
        ids: list[str] | None = Query(default=None),
        max_factors: int = Query(default=20, ge=1, le=50),
    ) -> dict[str, Any]:
        return adapter.build_correlation_payload(
            resolved_db,
            _build_filters(
                pool=pool, slot_id=slot_id, frequency=frequency, analysis_mode=analysis_mode,
                split=split, calibration_status=calibration_status, calendar_id=calendar_id,
                search=search, holm_only=holm_only, rank_ic_min=rank_ic_min, rank_ic_max=rank_ic_max,
                anomaly_only=anomaly_only,
            ),
            ids=_parse_id_list(ids),
            max_factors=max_factors,
        )

    @app.get("/api/factors/compare")
    def get_factors_compare(
        ids: list[str] = Query(...),
        split: str | None = None,
        frequency: str | None = None,
        pool: str | None = None,
    ) -> dict[str, Any]:
        parsed = _parse_id_list(ids)
        assert parsed is not None
        return adapter.build_compare_payload(resolved_db, parsed, split=split, frequency=frequency, pool=pool)

    @app.get("/api/factors/{factor_ref}/tearsheet")
    def get_factor_tearsheet(
        factor_ref: str,
        split: str | None = None,
        horizon_bars: int | None = Query(default=None, ge=1),
        frequency: str | None = None,
        instrument_id: str | None = None,
        brush_start: str | None = None,
        brush_end: str | None = None,
        rolling_window: int = Query(default=20, ge=2, le=365),
        pool: str | None = None,
        neutralization: str | None = None,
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
            pool=pool,
            neutralization=neutralization,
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

    @app.get("/api/{api_path:path}")
    def api_not_found(request: Request, api_path: str) -> JSONResponse:
        if _has_traversal(request, api_path):
            return JSONResponse(status_code=403, content={"detail": "Forbidden path", "error_code": "forbidden"})
        return JSONResponse(status_code=404, content={"detail": f"Unknown API endpoint: /api/{api_path}", "error_code": "not_found"})

    @app.get("/{full_path:path}")
    def serve_spa(request: Request, full_path: str = "") -> Response:
        return _serve_static(static_root, request, full_path)

    return app
