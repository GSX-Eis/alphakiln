"""Zero-recompute 4-mode neutralization backfill from Scheme B factor values."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from backtest_and_analysis.analysis_runner.daily_evaluation import _required_future_sessions
from factor_synthesis.core.single_factor_neutralization import (
    build_neutralization_metadata,
    generate_neutralized_variants,
    validate_neutralization_modes,
)
from backtest_and_analysis.bar_evaluation import BarEvaluationPreconditionError
from backtest_and_analysis.bar_evaluation.validation import _validate_db_target_path
from utils.batch_shared_data import BatchSharedDataContext
from utils.data_revision import frame_digest
from utils.duckdb_results_writer import connect_read_only_with_retry
from utils.market_db.guards import require_single_market_db
from utils.market_db.identity import market_db_identity
from utils.market_db.profile import MarketDbProfileError
from utils.market_db.storage import read_market_db_profile
from utils.market_factor import MarketFactorValueStore
from utils.protected_paths import (
    capture_mount_root,
    collect_protected_readonly_paths,
    ensure_anchored_dir,
    expand_db_sidecar_paths,
    paths_overlap,
    validate_output_path,
    verify_mount_root,
)

_FULL_UNIVERSE_POOLS = frozenset({"", "static", "all", "full"})
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _LoadedFactorTarget:
    factor_id: str
    factor_identity_hash: str
    frequency: str
    slot_id: str | None
    factor_df: pd.DataFrame
    row_count: int
    start_date: str
    end_date: str
    market_databases: Any


def resolve_factor_store(results_db: str | Path, factor_store_root: str | Path | None = None) -> MarketFactorValueStore:
    """Resolve explicit Scheme B store root or derive beside_results_database."""
    if factor_store_root is not None and str(factor_store_root).strip():
        return MarketFactorValueStore(factor_store_root)
    return MarketFactorValueStore.beside_results_database(results_db)


def _same_file_or_path(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError:
        return False


def _validate_write_boundaries(
    results_db: Path, *, market_db: Path, store_root: Path, pub_root: Path | None = None,
    mount_root: str | Path | None = None,
) -> Path:
    raw_results = Path(results_db).expanduser()
    resolved = _validate_db_target_path(raw_results)
    market_protected, store_resolved = expand_db_sidecar_paths(market_db), store_root.resolve()
    if any(paths_overlap(resolved, item) for item in market_protected):
        raise BarEvaluationPreconditionError(f"results_db must differ from read-only market_db: {resolved}")
    if paths_overlap(resolved, store_resolved):
        raise BarEvaluationPreconditionError(f"results_db must not reside inside Scheme B store: {resolved}")
    try:
        protected = collect_protected_readonly_paths(
            repo_root=_REPO_ROOT, extra_readonly=(*market_protected, store_resolved), include_env=True, include_env_bindings=True,
        )
    except ValueError as exc:
        raise BarEvaluationPreconditionError(f"results_db target is in a protected location: {exc}") from exc

    def _assert_unprotected(raw_p: Path, res_p: Path, label: str, *, expect_dir: bool) -> None:
        try:
            validate_output_path(
                raw_p, label=label, protected=protected, expect_dir=expect_dir, mount_root=mount_root,
            )
        except ValueError as exc:
            raise BarEvaluationPreconditionError(f"{label} target is in a protected location: {exc}") from exc
        if any("state" in c.parts for c in (raw_p, res_p)):
            raise BarEvaluationPreconditionError(f"{label} target is in a protected location: {res_p}")

    _assert_unprotected(raw_results, resolved, "results_db", expect_dir=False)
    if pub_root is not None:
        raw_pub = Path(pub_root).expanduser()
        pub_resolved = raw_pub.resolve()
        if any(paths_overlap(pub_resolved, item) for item in market_protected) or paths_overlap(pub_resolved, store_resolved):
            raise BarEvaluationPreconditionError(f"publication_dir conflicts with read-only input: {pub_resolved}")
        _assert_unprotected(raw_pub, pub_resolved, "publication_dir", expect_dir=True)
        if paths_overlap(resolved, pub_resolved):
            raise BarEvaluationPreconditionError(f"results_db conflicts with publication_dir: {resolved} / {pub_resolved}")
    return resolved


def _read_market_identity(conn: duckdb.DuckDBPyConnection) -> dict[str, str]:
    try:
        profile, _ = read_market_db_profile(conn, write=False)
        return market_db_identity(profile)
    except MarketDbProfileError:
        return {}


def _validate_exposure_schema(
    conn: duckdb.DuckDBPyConnection,
    *,
    modes: Sequence[str],
    fundamental_table: str,
    industry_table: str,
) -> None:
    """Fail fast when non-raw backfill modes lack required exposure tables or columns."""
    from utils.data_revision import _resolve_table_identity, _table_exists_fq
    from utils.data_store import quote

    requirements: list[tuple[str, str]] = []
    if any(m in ("industry", "both") for m in modes):
        requirements.append((industry_table, "sw_l1_code"))
    if any(m in ("market_cap", "both") for m in modes):
        requirements.append((fundamental_table, "natural_log_of_market_cap"))
    if not requirements:
        return
    cur_db, cur_schema = (str(x) for x in conn.execute("SELECT current_database(), current_schema()").fetchone())
    for raw_table, required_col in requirements:
        cat, sch, tbl = _resolve_table_identity(raw_table, cur_db, cur_schema)
        if not _table_exists_fq(conn, cat, sch, tbl):
            raise ValueError(
                f"Missing required exposure table {raw_table!r} for neutralization modes {list(modes)}"
            )
        fq_name = f"{quote(cat)}.{quote(sch)}.{quote(tbl)}"
        cols = {str(row[0]).lower() for row in conn.execute(f"DESCRIBE {fq_name}").fetchall()}
        if required_col.lower() not in cols:
            raise ValueError(
                f"Exposure table {raw_table!r} is missing required column {required_col!r} "
                f"for neutralization modes {list(modes)}"
            )


def _load_named_pool_mask(
    conn: duckdb.DuckDBPyConnection,
    *,
    pool_name: str,
    pool_config_path: str | Path,
    dates: pd.DatetimeIndex,
    stocks: Sequence[str],
    fundamental_table: str,
    price_table: str,
    data_config_path: str | None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Resolve a named PIT pool from YAML/JSON config into a daily boolean membership mask."""
    import yaml

    from backtest_and_analysis.analysis_runner.batch_workers import parse_dynamic_pool_config
    from backtest_and_analysis.analysis_runner.factor_execution import _extract_pool_stock_filters
    from utils.dynamic_stock_pool import DynamicStockPoolManager, apply_date_level_pool_filter_to_wide_df

    cfg_path = Path(pool_config_path).expanduser().resolve()
    if not cfg_path.is_file():
        raise ValueError(f"pool_config_path does not exist: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    raw_cfg = json.loads(text) if cfg_path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"pool config must be a mapping with dynamic_pools: {cfg_path}")
    matched = [pc for pc in parse_dynamic_pool_config(dict(raw_cfg)) if pc["name"] == pool_name]
    if not matched:
        raise ValueError(f"Pool {pool_name!r} not found or not enabled in pool config {cfg_path}")
    pool_cfg = matched[0]
    filters = _extract_pool_stock_filters(pool_cfg)
    start_s = start_date.strip() if isinstance(start_date, str) and start_date.strip() else dates.min().strftime("%Y-%m-%d")
    end_s = end_date.strip() if isinstance(end_date, str) and end_date.strip() else dates.max().strftime("%Y-%m-%d")
    monthly_pools = DynamicStockPoolManager(
        db_connection=conn,
        fundamental_table=fundamental_table,
        price_table=price_table,
        data_config_path=data_config_path,
    ).get_stock_pools_for_period(
        start_s,
        end_s,
        filters,
        pool_cfg.get("max_stocks"),
        pool_cfg.get("sort_by"),
        pool_cfg.get("ascending", False),
        rebalance_period_months=pool_cfg.get("rebalance_period_months", 1),
        rebalance_schedule=pool_cfg.get("rebalance_schedule", "quarterly"),
    )
    if not monthly_pools:
        return pd.DataFrame(False, index=dates, columns=list(stocks), dtype=bool)
    template = pd.DataFrame(1.0, index=dates, columns=list(stocks), dtype=float)
    return apply_date_level_pool_filter_to_wide_df(template, monthly_pools).notna().reindex(columns=list(stocks), fill_value=False)


def _normalize_filter_list(values: Sequence[str] | str | None, name: str) -> list[str] | None:
    if values is None:
        return None
    cleaned = [str(v).strip() for v in ([values] if isinstance(values, str) else values) if str(v).strip()]
    if not cleaned:
        raise ValueError(f"{name} filter must not be empty when provided")
    return list(dict.fromkeys(cleaned))


def _select_identities(
    store: MarketFactorValueStore, *, factor_ids: Sequence[str] | str | None,
    factor_identity_hashes: Sequence[str] | str | None, frequency: str, slot_id: str | None,
) -> pd.DataFrame:
    if not store.root.exists() or not store.identities_path.is_file():
        raise ValueError(f"MarketFactorValueStore missing or uninitialized: {store.root}")
    identities = store.list_identities(frequency=frequency, slot_id=slot_id)
    if identities.empty:
        raise ValueError(f"No factor identities found in {store.root} (frequency={frequency!r}, slot_id={slot_id!r})")
    for col, raw, label in (
        ("factor_id", factor_ids, "factor_id"),
        ("factor_identity_hash", factor_identity_hashes, "factor_identity_hash"),
    ):
        req = _normalize_filter_list(raw, label)
        if req is None:
            continue
        present = set(identities[col].astype(str))
        if missing := [item for item in req if item not in present]:
            raise ValueError(f"Requested {label}(s) not found in Scheme B store: {missing}")
        identities = identities[identities[col].astype(str).isin(req)]
    if identities.empty:
        raise ValueError("No matching factor identities after applying factor_id/hash filters")
    return identities.reset_index(drop=True)


def _read_factor_wide(
    store: MarketFactorValueStore, *, factor_id: str, factor_identity_hash: str,
    frequency: str, slot_id: str | None, start_date: str | None, end_date: str | None,
) -> tuple[pd.DataFrame, int, Any]:
    long_df = store.read_factor_values(
        factor_id=factor_id, factor_identity_hash=factor_identity_hash,
        frequency=frequency, slot_id=slot_id, session_start=start_date, session_end=end_date,
    )
    if long_df.empty:
        raise ValueError(
            f"No committed factor values in Scheme B store for factor_id={factor_id!r} "
            f"identity={factor_identity_hash[:12]} (start={start_date!r}, end={end_date!r})"
        )
    if long_df.duplicated(subset=["session_id", "instrument_id"]).any():
        raise ValueError(
            f"Duplicate (session_id, instrument_id) rows for factor_id={factor_id!r} "
            f"identity={factor_identity_hash[:12]}; daily backfill expects unique daily keys"
        )
    src_market_dbs = long_df.attrs.get("market_databases")
    wide = long_df.pivot(index="session_id", columns="instrument_id", values="factor_value")
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index)).tz_localize(None).normalize()
    wide.index.name = "date"
    return wide.sort_index().sort_index(axis=1).astype(float), int(len(long_df)), src_market_dbs


def _load_existing_run_rows(results_db: Path) -> list[dict[str, Any]]:
    if not results_db.is_file():
        return []
    conn = connect_read_only_with_retry(str(results_db), allow_labels=True)
    try:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        if "bar_evaluation_runs" not in tables:
            return []
        cols = {row[0] for row in conn.execute("DESCRIBE bar_evaluation_runs").fetchall()}
        sel = [
            "COALESCE(neutralization_mode, 'raw')" if "neutralization_mode" in cols else "'raw'",
            "factor_id" if "factor_id" in cols else "NULL",
            "identity_hash" if "identity_hash" in cols else "NULL",
            "config_hash" if "config_hash" in cols else "NULL",
            "calendar_hash" if "calendar_hash" in cols else "NULL",
            "code_version" if "code_version" in cols else "NULL",
            "result_schema_version" if "result_schema_version" in cols else "NULL",
            "input_file_hashes" if "input_file_hashes" in cols else "NULL",
            "data_identity" if "data_identity" in cols else "NULL",
        ]
        raw_rows = conn.execute(f"SELECT {', '.join(sel)} FROM bar_evaluation_runs").fetchall()
    finally:
        conn.close()
    parsed: list[dict[str, Any]] = []
    for mode_raw, fid, ih, cfg_h, cal_h, code_v, schema_v, inh_raw, di_raw in raw_rows:
        try:
            inh = json.loads(inh_raw) if isinstance(inh_raw, str) else (inh_raw if isinstance(inh_raw, dict) else {})
        except (TypeError, ValueError):
            inh = {}
        try:
            di = json.loads(di_raw) if isinstance(di_raw, str) else (di_raw if isinstance(di_raw, dict) else {})
        except (TypeError, ValueError):
            di = {}
        raw_sha_inh, raw_sha_di = inh.get("raw_factor_values_sha256"), di.get("raw_factor_values_sha256")
        grp_inh, grp_di = inh.get("attribution_group_hash"), di.get("attribution_group_hash")
        parsed.append({
            "mode": str(mode_raw or "raw"), "factor_id": fid, "identity_hash": ih,
            "config_hash": cfg_h, "calendar_hash": cal_h,
            "code_version": code_v, "result_schema_version": schema_v,
            "execution_bars_sha256": inh.get("execution_bars_sha256"),
            "factor_values_sha256": inh.get("factor_values_sha256"),
            "raw_factor_values_sha256": raw_sha_inh if raw_sha_inh is not None and raw_sha_inh == raw_sha_di else None,
            "attribution_group_hash": grp_inh if grp_inh is not None and grp_inh == grp_di else None,
            "neutralization": di.get("neutralization"),
        })
    return parsed


def _compute_expected_contracts(
    *, target: _LoadedFactorTarget, variants: Mapping[str, pd.DataFrame],
    raw_factor_df: pd.DataFrame, neu_meta: Mapping[str, Mapping[str, Any]],
    attribution_neutralization_meta: Mapping[str, Any], pricing: pd.Series, fetcher: Any,
    market_ident: dict[str, str], pool_name: str, horizons: tuple[int, ...],
    entry_offset_bars: int, n_quantiles: int, min_cross_section_size: int,
    raw_inference: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    from dataclasses import replace

    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler, freeze_slot_execution_bars
    from backtest_and_analysis.time_series import RESULT_SCHEMA_VERSION, ResultIdentity
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from slots.jq_ashare_local.feed import AShareBarFeed, AShareDailyEvaluationFeed
    from tools.agent_harness.time_series_analysis import (
        _build_legacy_daily_pub_config, _prepare_legacy_daily_context, _union_factor_grid,
        build_legacy_daily_identity_inputs,
    )
    from utils.code_version import resolve_code_version
    from utils.time_axis import Frequency

    union_factors = _union_factor_grid(variants)
    min_cs, inf_opts, _, on_grid, dates, start, signal_end, config, slot, keys = _prepare_legacy_daily_context(
        pricing=pricing, factors=union_factors, price_fetcher=fetcher,
        min_cross_section_size=min_cross_section_size,
        calibration_scenario=raw_inference.get("calibration_scenario"), raw_inference=raw_inference,
    )
    if isinstance(slot.bar_feed, AShareBarFeed) and not isinstance(slot.bar_feed, AShareDailyEvaluationFeed):
        slot = replace(slot, bar_feed=AShareDailyEvaluationFeed(slot.bar_feed))
    mapped_ts = pd.DatetimeIndex(dates.map(keys))
    raw_source = variants["raw"] if "raw" in variants else raw_factor_df
    raw_factor_sha = frame_digest(
        bar_factor_frame(
            raw_source.reindex(index=union_factors.index, columns=union_factors.columns)
            .loc[on_grid].set_axis(mapped_ts)
        )
    )
    union_signals = union_factors.loc[on_grid].set_axis(mapped_ts)
    instruments = sorted(union_signals.columns.tolist())
    parsed_freq = Frequency.parse("1d")
    start_s, end_s = config.calendar.options["start"], config.calendar.options["end"]
    strategy = UnifiedReturnLabeler.from_slot(slot).resolve_bucket_strategy(parsed_freq, instruments, None)
    slot = freeze_slot_execution_bars(
        slot, instruments=instruments, frequency=parsed_freq,
        start_date=start_s, end_date=end_s, bucket_strategy=strategy,
    )
    exec_bars_sha = slot.bar_feed.execution_bars_sha256
    code_version, _ = resolve_code_version(Path(__file__).resolve().parents[2])
    slot_nq, cal_hash = max(2, int(n_quantiles)), slot.calendar.calendar_hash
    contracts: dict[str, dict[str, Any]] = {}
    for mode, variant_df in variants.items():
        aligned = variant_df.reindex(index=union_factors.index, columns=union_factors.columns)
        sig_frame = bar_factor_frame(aligned.loc[on_grid].set_axis(mapped_ts))
        pub_cfg = _build_legacy_daily_pub_config(
            config=config, factor_id=target.factor_id, pool_name=pool_name, price_fetcher=fetcher,
            entry_offset_bars=entry_offset_bars, horizons=horizons, n_quantiles=slot_nq,
            min_cross_section_size=min_cs, start=start, signal_end=signal_end,
            inference_options=inf_opts, neutralization_meta=dict(neu_meta[mode]),
        )
        if market_ident:
            pub_cfg = {**pub_cfg, "market_db_identity": market_ident}
        cfg_hash = hashlib.sha256(
            json.dumps(pub_cfg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        factor_sha = frame_digest(sig_frame)
        group_hash, input_hashes = build_legacy_daily_identity_inputs(
            raw_factor_values_sha256=raw_factor_sha,
            execution_bars_sha256=exec_bars_sha,
            factor_values_sha256=factor_sha,
            slot_config_hash=slot.slot_config_hash,
            calendar_hash=cal_hash,
            pool_name=pool_name,
            factor_id=target.factor_id,
            pub_config=pub_cfg,
            neutralization_meta=attribution_neutralization_meta,
        )
        rid = ResultIdentity(
            config_hash=cfg_hash,
            input_file_hashes=input_hashes,
            calendar_hash=cal_hash, code_version=code_version, result_schema_version=RESULT_SCHEMA_VERSION,
        )
        contracts[mode] = {
            "identity_hash": rid.identity_hash(), "config_hash": cfg_hash, "calendar_hash": cal_hash,
            "code_version": code_version, "result_schema_version": RESULT_SCHEMA_VERSION,
            "execution_bars_sha256": exec_bars_sha, "factor_values_sha256": factor_sha,
            "raw_factor_values_sha256": raw_factor_sha, "attribution_group_hash": group_hash,
            "neutralization": dict(neu_meta[mode]),
        }
    return contracts


def _classify_mode_hints(
    target_factor_id: str, expected: Mapping[str, dict[str, Any]], rows: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str], list[str]]:
    key_fields = (
        "identity_hash", "config_hash", "calendar_hash", "code_version",
        "result_schema_version", "execution_bars_sha256", "factor_values_sha256",
        "raw_factor_values_sha256", "attribution_group_hash", "neutralization",
    )
    existing, unknown = set(), set()
    for mode, exp in expected.items():
        for row in rows:
            if row["mode"] != mode:
                continue
            if row["factor_id"] is None:
                unknown.add(mode)
                continue
            if row["factor_id"] != target_factor_id:
                continue
            if any(row[k] is None for k in key_fields):
                unknown.add(mode)
                continue
            if all(row[k] == exp[k] for k in key_fields):
                existing.add(mode)
    existing_list = sorted(existing)
    unknown_list = sorted(unknown - existing)
    pending_list = [m for m in expected if m not in existing]
    return existing_list, unknown_list, pending_list


def _map_publication_modes(directory: Path) -> dict[str, str]:
    mode_by_hash: dict[str, str] = {}
    for child in sorted(directory.iterdir()):
        summary_path = child / "summary.json"
        if not summary_path.is_file():
            continue
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        ih = payload.get("identity_hash") or (payload.get("result_identity") or {}).get("identity_hash")
        neu = ((payload.get("data_identity") or {}).get("neutralization") or {}).get("mode")
        if isinstance(ih, str) and ih:
            mode_by_hash[ih] = str(neu or "raw")
    return mode_by_hash


def backfill_bar_neutralizations(
    *, market_db: str | Path, results_db: str | Path, factor_store_root: str | Path | None = None,
    publication_dir: str | Path | None = None,
    factor_ids: Sequence[str] | str | None = None, factor_identity_hashes: Sequence[str] | str | None = None,
    pool_name: str = "static", pool_mask: pd.DataFrame | pd.MultiIndex | None = None,
    pool_config_path: str | Path | None = None,
    frequency: str = "1d", slot_id: str | None = None, start_date: str | None = None, end_date: str | None = None,
    neutralization_modes: Sequence[str] | None = None, horizons: Sequence[int] = (1, 5, 10),
    entry_offset_bars: int = 1, n_quantiles: int = 5, min_cross_section_size: int = 3, max_loss: float = 0.35,
    winsorize_method: str = "quantile", winsorize_percentile: float = 0.025, mad_n: float = 3.0,
    min_group: int | None = 5, industry_missing: str = "unknown", min_stocks: int = 100,
    price_table: str = "price_data_daily", fundamental_table: str = "factor_data",
    industry_table: str = "industry_membership", data_config_path: str | None = None,
    run_id: str | None = None, dry_run: bool = False, batch_context: BatchSharedDataContext | None = None,
    split: Any = None, bootstrap: Any = None, hac_lag: Any = None, direction: Any = None,
    standardization: Any = None, calibration_scenario: Any = None, trial_selection: Any = None,
    mount_root: str | Path | None = None,
) -> dict[str, Any]:
    """Backfill 4-mode bar_evaluation_* runs directly from Scheme B raw factor values."""
    from backtest_and_analysis.price_fetcher import PriceFetcher
    from tools.agent_harness.time_series_analysis import (
        build_attribution_neutralization_meta, ingest_legacy_daily_evaluations,
        publish_legacy_daily_evaluation_variants,
    )

    modes = validate_neutralization_modes(neutralization_modes)
    if pool_mask is not None and pool_config_path is not None:
        raise ValueError("Pass either pool_mask or pool_config_path, not both")
    if pool_mask is None and pool_config_path is None and str(pool_name or "").strip().lower() not in _FULL_UNIVERSE_POOLS:
        raise ValueError(f"Named pool {pool_name!r} requires explicit pool_mask membership or --pool-config")
    market_db_path = Path(market_db).expanduser().resolve()
    if not market_db_path.is_file():
        raise ValueError(f"market_db does not exist: {market_db_path}")
    store = resolve_factor_store(results_db, factor_store_root)
    effective_run_id = run_id or f"neu_backfill_{uuid.uuid4().hex[:12]}"
    horizon_tuple = tuple(int(h) for h in horizons)
    raw_results_db = Path(results_db)
    raw_pub_root = (
        Path(publication_dir)
        if publication_dir is not None and str(publication_dir).strip()
        else raw_results_db.with_name(f"{raw_results_db.name}.bar-evaluations") / effective_run_id
    )
    results_db_path = _validate_write_boundaries(
        raw_results_db, market_db=market_db_path, store_root=store.root,
        pub_root=None if dry_run else raw_pub_root, mount_root=mount_root,
    )
    pub_root = raw_pub_root.expanduser().resolve()
    results_mount = capture_mount_root(results_db_path, mount_root=mount_root, label="results_db")
    pub_mount = None if dry_run else capture_mount_root(pub_root, mount_root=mount_root, label="publication_dir")
    write_protected = collect_protected_readonly_paths(
        repo_root=_REPO_ROOT, extra_readonly=(*expand_db_sidecar_paths(market_db_path), store.root.resolve()),
        include_env=True, include_env_bindings=True,
    )
    identities = _select_identities(
        store, factor_ids=factor_ids, factor_identity_hashes=factor_identity_hashes,
        frequency=frequency, slot_id=slot_id,
    )

    targets: list[_LoadedFactorTarget] = []
    for row in identities.itertuples(index=False):
        fid, fhash = str(row.factor_id), str(row.factor_identity_hash)
        row_slot = None if pd.isna(getattr(row, "slot_id", None)) else str(row.slot_id)
        wide, row_count, src_mdbs = _read_factor_wide(
            store, factor_id=fid, factor_identity_hash=fhash, frequency=frequency,
            slot_id=row_slot, start_date=start_date, end_date=end_date,
        )
        targets.append(_LoadedFactorTarget(
            factor_id=fid, factor_identity_hash=fhash, frequency=frequency, slot_id=row_slot,
            factor_df=wide, row_count=row_count,
            start_date=wide.index.min().strftime("%Y-%m-%d"), end_date=wide.index.max().strftime("%Y-%m-%d"),
            market_databases=src_mdbs,
        ))

    batch_start, batch_end = min(t.start_date for t in targets), max(t.end_date for t in targets)
    batch_stocks = sorted({col for t in targets for col in t.factor_df.columns})
    owns_ctx = batch_context is None
    ctx = batch_context if batch_context is not None else BatchSharedDataContext(preload_common_daily=False)
    future_sessions = _required_future_sessions(horizon_tuple, entry_offset_bars)
    raw_inference = {
        "split": split, "bootstrap": bootstrap, "hac_lag": hac_lag, "direction": direction,
        "standardization": standardization, "calibration_scenario": calibration_scenario,
        "trial_selection": trial_selection,
    }
    attempt_root = pub_root / uuid.uuid4().hex
    factor_reports, all_artifacts, plan = [], [], []
    inserted_total = noop_total = 0
    fetcher: PriceFetcher | None = None
    try:
        conn = connect_read_only_with_retry(str(market_db_path), allow_labels=True)
        try:
            market_ident = _read_market_identity(conn)
            for t in targets:
                if t.market_databases is not None:
                    require_single_market_db({"market_db_identity": market_ident}, {"market_databases": t.market_databases})
            _validate_exposure_schema(
                conn, modes=modes, fundamental_table=fundamental_table, industry_table=industry_table,
            )
            effective_pool_mask = pool_mask
            if pool_config_path is not None:
                batch_dates = pd.DatetimeIndex(sorted({d for t in targets for d in t.factor_df.index}))
                effective_pool_mask = _load_named_pool_mask(
                    conn, pool_name=pool_name, pool_config_path=pool_config_path,
                    dates=batch_dates, stocks=batch_stocks,
                    fundamental_table=fundamental_table, price_table=price_table,
                    data_config_path=data_config_path,
                    start_date=start_date, end_date=end_date,
                )
            existing_rows = _load_existing_run_rows(results_db_path) if dry_run else []
            if dry_run and not existing_rows:
                return {
                    "dry_run": True, "store_root": str(store.root), "results_db": str(results_db_path),
                    "market_db": str(market_db_path), "neutralization_modes": list(modes),
                    "plan": [{
                        "factor_id": t.factor_id, "factor_identity_hash": t.factor_identity_hash,
                        "row_count": t.row_count, "start_date": t.start_date, "end_date": t.end_date,
                        "target_modes": list(modes), "existing_modes_hint": [], "unknown_modes_hint": [],
                        "pending_modes_hint": list(modes),
                    } for t in targets],
                    "factors": [], "artifacts": [], "inserted_count": 0, "noop_count": 0,
                }
            exp = ctx.get_or_load_neutralization_exposures(
                conn, start_date=batch_start, end_date=batch_end, stocks=batch_stocks,
                db_path=market_db_path, fundamental_table=fundamental_table,
                price_table=price_table, industry_table=industry_table, data_config_path=data_config_path,
            )
        finally:
            conn.close()

        gen_modes = tuple(dict.fromkeys(("raw", *modes)))
        attribution_neu_meta = build_attribution_neutralization_meta(
            winsorize_method=winsorize_method, winsorize_percentile=winsorize_percentile,
            mad_n=mad_n, min_group=min_group, industry_missing=industry_missing,
            min_stocks=min_stocks, exposure_revision=exp.exposure_revision,
        )
        fetcher = PriceFetcher(market_db_path, price_table, data_config_path=data_config_path)
        for target in targets:
            all_variants = generate_neutralized_variants(
                target.factor_df, modes=gen_modes, pool_mask=effective_pool_mask, tradable_rows=exp.tradable_rows,
                market_cap_wide=exp.market_cap_wide, industry_wide=exp.industry_wide,
                winsorize_method=winsorize_method, winsorize_percentile=winsorize_percentile,
                mad_n=mad_n, min_group=min_group, industry_missing=industry_missing, min_stocks=min_stocks,
            )
            raw_factor_df = all_variants["raw"]
            variants = {m: all_variants[m] for m in modes}
            neu_meta: Mapping[str, Mapping[str, Any]] = {
                m: build_neutralization_metadata(
                    m, winsorize_method=winsorize_method, winsorize_percentile=winsorize_percentile,
                    mad_n=mad_n, min_group=min_group, industry_missing=industry_missing,
                    min_stocks=min_stocks, exposure_revision=exp.exposure_revision,
                ) for m in modes
            }
            pricing = fetcher.fetch(list(target.factor_df.columns), target.start_date, target.end_date, future_periods=future_sessions)
            if dry_run:
                expected = _compute_expected_contracts(
                    target=target, variants=variants, raw_factor_df=raw_factor_df,
                    neu_meta=neu_meta, attribution_neutralization_meta=attribution_neu_meta,
                    pricing=pricing, fetcher=fetcher,
                    market_ident=market_ident, pool_name=pool_name, horizons=horizon_tuple,
                    entry_offset_bars=entry_offset_bars, n_quantiles=n_quantiles,
                    min_cross_section_size=min_cross_section_size, raw_inference=raw_inference,
                )
                existing, unknown, pending = _classify_mode_hints(target.factor_id, expected, existing_rows)
                plan.append({
                    "factor_id": target.factor_id, "factor_identity_hash": target.factor_identity_hash,
                    "row_count": target.row_count, "start_date": target.start_date, "end_date": target.end_date,
                    "target_modes": list(modes), "existing_modes_hint": existing,
                    "unknown_modes_hint": unknown, "pending_modes_hint": pending,
                })
                continue
            pub_dir = attempt_root / f"{target.factor_id}_{target.factor_identity_hash[:12]}"
            pub_m_root, pub_m_id = pub_mount if pub_mount is not None else (None, None)
            ensure_anchored_dir(
                pub_dir, protected=write_protected, label="publication_dir",
                mount_root=pub_m_root, expected_mount_id=pub_m_id,
            )
            if pub_m_root is not None:
                verify_mount_root(pub_m_root, expected_id=pub_m_id, label="publication_dir")
            publish_legacy_daily_evaluation_variants(
                pub_dir, pricing=pricing, variants=variants, neutralization_meta=neu_meta,
                raw_factor_df=raw_factor_df, attribution_neutralization_meta=attribution_neu_meta,
                price_fetcher=fetcher, factor_id=target.factor_id, pool_name=pool_name,
                horizons=horizon_tuple, entry_offset_bars=entry_offset_bars, n_quantiles=n_quantiles,
                min_cross_section_size=min_cross_section_size, max_loss=max_loss, split=split,
                bootstrap=bootstrap, hac_lag=hac_lag, direction=direction, standardization=standardization,
                calibration_scenario=calibration_scenario, trial_selection=trial_selection,
                return_legacy_results=False,
            )
            mode_by_hash = _map_publication_modes(pub_dir)
            res_m_root, res_m_id = results_mount if results_mount is not None else (None, None)
            if res_m_root is not None:
                ensure_anchored_dir(
                    results_db_path.parent, protected=write_protected, label="results_db_parent",
                    mount_root=res_m_root, expected_mount_id=res_m_id, for_parent=True,
                )
                verify_mount_root(res_m_root, expected_id=res_m_id, label="results_db")
            receipt = ingest_legacy_daily_evaluations(
                pub_dir, results_db_path, expected_count=len(modes), run_id=effective_run_id,
            )
            all_artifacts.extend(receipt.get("artifacts", []))
            runs = []
            for item in receipt["results_db"]["runs"]:
                ih, status = item["identity_hash"], item["status"]
                inserted_total += int(status == "inserted")
                noop_total += int(status == "noop")
                runs.append({"neutralization_mode": mode_by_hash.get(ih, "raw"), "identity_hash": ih, "status": status})
            factor_reports.append({
                "factor_id": target.factor_id, "factor_identity_hash": target.factor_identity_hash,
                "row_count": target.row_count, "start_date": target.start_date,
                "end_date": target.end_date, "publication_dir": str(pub_dir), "runs": runs,
            })
    finally:
        if fetcher is not None:
            fetcher.close()
        if owns_ctx:
            ctx.close()

    if dry_run:
        return {
            "dry_run": True, "store_root": str(store.root), "results_db": str(results_db_path),
            "market_db": str(market_db_path), "neutralization_modes": list(modes), "plan": plan,
            "factors": [], "artifacts": [], "inserted_count": 0, "noop_count": 0,
        }
    return {
        "dry_run": False, "run_id": effective_run_id, "store_root": str(store.root),
        "results_db": str(results_db_path), "market_db": str(market_db_path),
        "publication_dir": str(attempt_root), "exposure_revision": exp.exposure_revision,
        "neutralization_modes": list(modes), "factors": factor_reports, "artifacts": all_artifacts,
        "inserted_count": inserted_total, "noop_count": noop_total,
    }
