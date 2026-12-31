"""CSV and MarketSlot evaluation worker; the CLI owns execution and completion markers."""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4


if TYPE_CHECKING:
    import pandas as pd

    from backtest_and_analysis.price_fetcher import PriceFetcher
    from backtest_and_analysis.time_series import EvaluationResult


_INFERENCE_OPTIONS = ('split', 'bootstrap', 'hac_lag', 'direction', 'standardization',
                      'calibration_scenario', 'trial_selection')


class AnalysisPreconditionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def revoke_evaluation_completion(destinations: Iterable[Path]) -> dict[str, str]:
    errors = []
    for destination in destinations:
        try:
            (destination / "summary.json").unlink(missing_ok=True)
        except OSError as exc:
            errors.append(str(exc))
    return {"completion_cleanup_error": "; ".join(errors)} if errors else {}


class BarEvaluationStoreFailure(Exception):
    """Classify a failed Harness write and revoke its completion markers."""

    def __init__(self, cause: Exception, destinations: Iterable[Path]) -> None:
        from tools.agent_harness.runner import EXIT_EXECUTION, EXIT_PRECONDITION, EXIT_QUALITY_GATE
        from backtest_and_analysis.bar_evaluation import (
            BarEvaluationConflictError, BarEvaluationIntegrityError, BarEvaluationPreconditionError,
        )

        super().__init__(str(cause))
        if isinstance(cause, BarEvaluationConflictError):
            self.code, self.exit_code = "bar_evaluation_store_conflict", EXIT_QUALITY_GATE
        elif isinstance(cause, (BarEvaluationPreconditionError, BarEvaluationIntegrityError, ValueError, FileNotFoundError)):
            self.code, self.exit_code = "bar_evaluation_store_precondition_failed", EXIT_PRECONDITION
        else:
            self.code, self.exit_code = "bar_evaluation_store_write_failed", EXIT_EXECUTION
        self.details = {"exception_type": type(cause).__name__, "error": str(cause)}
        self.cleanup = revoke_evaluation_completion(destinations)


def _flatten_ts_config_payload(payload: Any) -> dict[str, Any]:
    """Flatten optional time_series_analysis overrides while enforcing calendar precedence."""
    from utils.causal_gate_window import validate_window_before_override

    if not isinstance(payload, dict):
        raise ValueError('Bar analysis config must be a mapping object')
    out = dict(payload)
    block = out.pop('time_series_analysis', {})
    if not isinstance(block, dict):
        raise ValueError('time_series_analysis must be a mapping object')
    if block:
        validate_window_before_override(out)
    if 'calendar' in block:
        out.pop('calendar_by_instrument', None)
    if 'calendar_by_instrument' in block:
        out.pop('calendar', None)
    return {**out, **block}


def load_config(path: Path) -> dict[str, Any]:
    if path.suffix.lower() in {'.yaml', '.yml'}:
        from utils.config import resolve_yaml_dict

        resolved = path.resolve()
        repo_cfg = (Path(__file__).resolve().parents[2] / 'config').resolve()
        cfg_root = repo_cfg if resolved.is_relative_to(repo_cfg) else resolved.parent
        payload = resolve_yaml_dict(resolved, config_root=cfg_root)
    else:
        payload = json.loads(path.read_text(encoding='utf-8'))
    return _flatten_ts_config_payload(payload)


def resolve_slot_request(config: dict[str, Any]):
    from slots.research import resolve_research_slot

    conflicts = ('bars_csv', 'factors_csv', 'continuous_futures', 'calendar', 'calendar_by_instrument')
    if any(config.get(name) is not None for name in conflicts):
        raise ValueError('Slot analysis supplies execution bars, factors and calendar through the Slot and store')
    if config.get('slot') is not None and config.get('slot_config') is not None:
        raise ValueError('Supply either slot or slot_config')
    return resolve_research_slot(
        config.get('slot_config', config.get('slot')), config.get('slot_id'),
        Path(config.get('slot_base_dir', '.')).expanduser().resolve(),
    )


def _default_slot_instruments(slot) -> list[str]:
    static = getattr(slot.universe, 'static', None)
    if isinstance(static, dict) and static:
        first_pool = next(iter(static.values()))
        if first_pool:
            return list(first_pool)
    # Check bar_feed.root before universe.specs: futures slots populate specs with concrete contracts.
    root = getattr(slot.bar_feed, 'root', None)
    if isinstance(root, str) and root:
        return [root]
    specs = getattr(slot.universe, 'specs', None)
    if isinstance(specs, dict) and specs:
        return sorted(specs.keys())
    raise ValueError('instruments must be provided when the Slot has no static instruments')


def _resolve_slot_factor_id(config: Mapping[str, Any], factor_cls: type[Any]) -> str:
    """Resolve explicit or class-derived factor_id for Slot factor_file evaluation."""
    if 'factor_id' not in config or config['factor_id'] is None:
        return factor_cls.__name__
    raw = config['factor_id']
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('factor_id must be a nonempty string when provided')
    return raw


def _canonicalize_config_order(value: Any) -> Any:
    """Recursively sort mapping keys so summary.json matches sorted config_hash order."""
    if isinstance(value, Mapping):
        return {key: _canonicalize_config_order(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonicalize_config_order(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_canonicalize_config_order(item) for item in value)
    return value


def _materialize_remote_slot_snapshot(config: dict[str, Any], frozen: Any, base_dir: Path, stack: Any) -> tuple[dict[str, Any], Any, Path]:
    from tempfile import TemporaryDirectory
    import os
    from tools.remote.manifest import read_snapshot_manifest
    from utils.data_store import _open_duckdb, _resolve_snapshot_root, authorize_remote_input_file, binding_contract, quote
    from utils.market_db.profile import MarketDbProfile
    from utils.market_db.storage import _create_profile_table
    from utils.market_factor.store import MarketFactorValueStore
    from utils.session_calendar import SessionCalendar
    from utils.slots.schema import ProviderConfig

    contract = binding_contract(include_market_dbs=True)
    if contract.get("input_backend") != "parquet_snapshot":
        return config, frozen, base_dir
    snap_root = _resolve_snapshot_root(contract)
    manifest = read_snapshot_manifest(snap_root / "manifest.json", verify_hash=True, root_dir=snap_root)
    meta = json.loads(authorize_remote_input_file(meta_ref, label="remote_slot_meta").read_text(encoding="utf-8")) if (meta_ref := config.get("_remote_slot_meta")) else {}
    tmp_dir = Path(stack.enter_context(TemporaryDirectory(prefix="snap-slot-")))
    snap_db, cfg_out = tmp_dir / "market_snapshot.duckdb", {k: v for k, v in config.items() if k != "_remote_slot_meta"}
    with _open_duckdb(str(snap_db), read_only=False) as conn:
        if isinstance(prof_d := meta.get("profile"), dict):
            _create_profile_table(conn, MarketDbProfile(**prof_d))
        for entry in manifest.files:
            if entry.table and entry.table != "market_factor_values":
                pq_path = authorize_remote_input_file(snap_root / entry.relpath, label=f"snapshot.{entry.table}")
                conn.execute(f"CREATE TABLE IF NOT EXISTS {quote(entry.table)} AS SELECT * FROM read_parquet(?)", [str(pq_path)])
    for comp in ("bar_feed", "universe", "aux_features", "microstructure"):
        if (c := getattr(frozen, comp)).provider == "duckdb_table" and (cfg_out.get("market_db") is None or "path" in c.options):
            opts = {**c.options, "path": str(snap_db), **({"table": "bars"} if "bars" in manifest.tables and c.options.get("table") not in manifest.tables else {})}
            frozen = replace(frozen, **{comp: ProviderConfig("duckdb_table", opts)})
    if cfg_out.get("slot_db") is not None or cfg_out.get("duckdb_path") is not None:
        cfg_out["slot_db"] = str(snap_db)
        cfg_out.pop("duckdb_path", None)
    if db_id := cfg_out.get("market_db"):
        prev, os.environ["QUANT_DATA_BINDINGS"] = os.environ.get("QUANT_DATA_BINDINGS"), json.dumps({**contract, "market_dbs": {**contract.get("market_dbs", {}), db_id: str(snap_db)}}, sort_keys=True)
        stack.callback(lambda: os.environ.__setitem__("QUANT_DATA_BINDINGS", prev) if prev is not None else os.environ.pop("QUANT_DATA_BINDINGS", None))
    id_recs = meta.get("factor_identities") or ([meta["factor_identity"]] if isinstance(meta.get("factor_identity"), dict) else [])
    if "market_factor_values" in manifest.tables and id_recs:
        import pandas as pd
        fv_df = pd.read_parquet(authorize_remote_input_file(snap_root / manifest.tables["market_factor_values"]["relpath"], label="snapshot.market_factor_values"))
        fv_store, cal_id = MarketFactorValueStore(store_dir := tmp_dir / "factors"), meta.get("calendar_id") or manifest.pit_metadata.get("calendar_id")
        cal = SessionCalendar(cal_id, meta.get("calendar_start") or manifest.date_window["start"], meta.get("calendar_end") or manifest.date_window["label_end"]) if cal_id else None
        for rec in id_recs:
            sub = fv_df[fv_df["factor_identity_hash"] == rec["factor_identity_hash"]] if ("factor_identity_hash" in fv_df.columns and rec.get("factor_identity_hash")) else fv_df[fv_df["factor_id"] == rec.get("factor_id")]
            if not sub.empty:
                fv_store.append_factor_values(sub, identity_record=rec, calendar=cal)
        if "factor_values_store" in config or meta.get("is_synthesis"):
            cfg_out["factor_values_store"] = str(store_dir)
        if "factor_store_root" in config or not meta.get("is_synthesis"):
            cfg_out["factor_store_root"] = str(store_dir)
    return cfg_out, frozen, base_dir


def _evaluate_slot(config: dict[str, Any], options: dict[str, Any], *, destination: Path | None = Path(".")):
    import pandas as pd

    from backtest_and_analysis.factor_loader import FactorLoader
    from backtest_and_analysis.time_series.evaluator import evaluate_slot
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame, read_slot_factor_values
    from slots import build_slot_from_config
    from backtest_and_analysis.evaluation.causal_gate import (
        CausalFastPathGateError, causal_gate_semantic_summary, verify_factor_causality,
    )
    from utils.data_revision import frame_digest
    from utils.duckdb_results_writer import connect_read_only_with_retry
    from utils.factor_core.bar_bridge import _session_rollup
    from utils.market_db.identity import slot_market_db_identity
    from slots.research import open_research_slot
    from utils.time_axis import Frequency

    frozen, base_dir = resolve_slot_request(config)
    factor_file = config.get('factor_file')

    required_fields = ('start_date', 'end_date') if factor_file else ('start_date', 'end_date', 'factor_store_root', 'factor_id')
    for name in required_fields:
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError(f'{name} must be a nonempty string for Slot evaluation')
    frequency = Frequency.parse(config.get('frequency', '1d'))
    if not frequency.is_valid:
        raise ValueError('Slot evaluation requires a valid frequency')
    instruments = config.get('instruments')
    if instruments is not None and (not isinstance(instruments, list) or not instruments or
            any(not isinstance(item, str) or not item.strip() for item in instruments) or
            len(set(instruments)) != len(instruments)):
        raise ValueError('instruments must contain distinct nonempty instrument IDs')

    slot_options = dict(options)
    causal_gate_policy: str | None = None
    causal_gate_report: dict[str, Any] | None = None
    with ExitStack() as stack:
        from utils.data_store import _is_remote_strict

        if _is_remote_strict() and config.get('_remote_slot_meta'):
            config, frozen, base_dir = _materialize_remote_slot_snapshot(config, frozen, base_dir, stack)
        connection = None
        database = config.get('slot_db', config.get('duckdb_path'))
        if config.get('market_db') is not None:
            slot, _ = stack.enter_context(open_research_slot(
                config['market_db'], frozen, base_dir, declared_db=database,
            ))
        else:
            from slots import is_native_slot_provider

            if is_native_slot_provider(frozen.bar_feed.provider):
                if not isinstance(database, str) or not database.strip():
                    raise ValueError('Native Slot analysis requires a read-only slot_db path')
                connection = connect_read_only_with_retry(Path(database).expanduser().resolve())
                stack.callback(connection.close)
                connection.execute('BEGIN TRANSACTION')
            slot = build_slot_from_config(frozen, connection=connection, base_dir=base_dir)
        selected_db = slot_market_db_identity(slot)
        if "market_db_identity" in config and config["market_db_identity"] != selected_db:
            raise ValueError("Market database identity changed since preflight")
        if config.get('view', getattr(slot.bar_feed, 'view', 'ETH')) != getattr(slot.bar_feed, 'view', 'ETH'):
            raise ValueError('view disagrees with the Slot')
        profile = slot.microstructure.execution_profile
        overrides = config.get('execution_profile', {})
        if not isinstance(overrides, dict):
            raise ValueError('execution_profile overrides must be an object')
        if 'boundary_policy' in config:
            if 'boundary_policy' in overrides and overrides['boundary_policy'] != config['boundary_policy']:
                raise ValueError('Conflicting boundary_policy overrides')
            overrides = {**overrides, 'boundary_policy': config['boundary_policy']}
        profile = replace(profile, **overrides)
        if destination is None:
            from backtest_and_analysis.time_series.evaluator import (
                _prepare_bar_evaluation, _prepare_slot_evaluation,
            )

            if factor_file:
                factor_path = Path(factor_file).expanduser().resolve()
                classes = FactorLoader.load_factor_class_from_file(str(factor_path), config.get("factor_class"))
                if len(classes) != 1:
                    raise ValueError(f"Expected one factor class in {factor_path}; pass factor_class to disambiguate")
                slot_options["factor_id"] = _resolve_slot_factor_id(config, classes[0])
                dry_instruments = instruments or _default_slot_instruments(slot)
            else:
                try:
                    dry_instruments = instruments or _default_slot_instruments(slot)
                except ValueError:
                    dry_instruments = None
            _, _, _, _, _, _, _, horizons, _, view, grid = _prepare_slot_evaluation(
                slot,
                frequency=frequency.canonical,
                instruments=dry_instruments,
                horizons=config.get("horizons", [1, 5, 15, 60]),
                entry_offset_bars=config.get("entry_offset_bars"),
                bucket_strategy=config.get("bucket_strategy"),
                profile=profile,
                apply_tradability_mask=config.get("apply_tradability_mask", False),
            )
            _prepare_bar_evaluation(grid, **slot_options)
            return {"analysis_mode": options["analysis_mode"], "slot_id": slot.slot_id,
                    "horizons": list(horizons), "view": view}, config, {}, None

        if factor_file:
            from utils.data_store import authorize_remote_input_file

            factor_path = authorize_remote_input_file(factor_file, label="factor_file")
            classes = FactorLoader.load_factor_class_from_file(str(factor_path), config.get('factor_class'))
            if len(classes) != 1:
                raise ValueError(f'Expected one factor class in {factor_path}; pass factor_class to disambiguate')
            factor_cls = classes[0]
            factor_instruments = instruments or _default_slot_instruments(slot)
            factor_id = _resolve_slot_factor_id(config, factor_cls)
            slot_options['factor_id'] = factor_id
            causal_gate_policy = config.get('causal_gate_policy', 'reject')
            factor = factor_cls(
                None,
                factor_id,
                config['start_date'],
                config['end_date'],
                stock_pool=factor_instruments,
                slot=slot,
                data_frequency=frequency.canonical,
                analysis_mode=options['analysis_mode'],
                session_view=getattr(slot.bar_feed, 'view', 'ETH'),
                slot_execution_mode=config.get('slot_execution_mode'),
            )
            factor._require_causal_verification = True
            gate_cache_dir = config.get('causal_gate_cache_dir', config.get('cache_dir'))
            gate = verify_factor_causality(
                factor,
                on_failure=causal_gate_policy,
                causal_gate_window_years=config.get("causal_gate_window_years"),
                apply_to_factor=True,
                **({'cache_dir': gate_cache_dir} if gate_cache_dir is not None else {}),
            )
            causal_gate_report = gate.to_dict()
            if not gate.ok:
                raise CausalFastPathGateError(
                    f'Causal fast-path gate rejected {gate.factor_name}: {gate.failure_reason}',
                    gate_result=causal_gate_report,
                )
            if factor._frequency_route.bar_grid and not _session_rollup(factor):
                values = bar_factor_frame(factor.get_bar_factor_frame())
            else:
                panel = factor.get_factor_values()
                if getattr(panel.index, 'tz', None) is None and not panel.empty:
                    grid = slot.calendar.bar_grid(
                        frequency, config['start_date'], config['end_date'], view=getattr(slot.bar_feed, 'view', 'ETH')
                    )
                    keys = grid.groupby(pd.to_datetime(grid.session_id))['timestamp_utc'].max()
                    mapped = pd.to_datetime(panel.index).map(keys)
                    if mapped.isna().any():
                        raise ValueError('Factor panel dates could not be mapped to Slot session timestamps')
                    panel = panel.set_axis(pd.DatetimeIndex(mapped))
                values = bar_factor_frame(panel)
            factor_identity_hash = hashlib.sha256(factor_path.read_bytes()).hexdigest()
            slot = replace(slot, slot_data_fingerprint={
                **selected_db,
                'factor_identity_hash': factor_identity_hash,
                'factor_values_sha256': frame_digest(values),
            })
            eval_instruments = instruments or sorted(values.instrument_id.unique())
        else:
            values, identity = read_slot_factor_values(
                config['factor_store_root'], slot, factor_id=config['factor_id'], frequency=frequency.canonical,
                start_date=config['start_date'], end_date=config['end_date'],
                factor_identity_hash=config.get('factor_identity_hash'), instruments=instruments,
            )
            factor_identity_hash = identity.factor_identity_hash
            slot = replace(slot, slot_data_fingerprint={
                **selected_db,
                'factor_identity_hash': factor_identity_hash,
                'factor_input': identity.slot_data_fingerprint,
                'factor_source_build_ids': sorted(values.source_build_id.dropna().unique().tolist()),
            })
            eval_instruments = instruments or sorted(values.instrument_id.unique())
        result = evaluate_slot(
            slot, values[['timestamp_utc', 'instrument_id', 'factor_value']], frequency=frequency.canonical,
            start_date=config['start_date'], end_date=config['end_date'],
            instruments=eval_instruments,
            horizons=config.get('horizons', [1, 5, 15, 60]), entry_offset_bars=config.get('entry_offset_bars'),
            bucket_strategy=config.get('bucket_strategy'), profile=profile,
            apply_tradability_mask=config.get('apply_tradability_mask', False), **slot_options,
        )
    resolved = {key: value for key, value in config.items() if key != 'slot'}
    resolved.update(slot_config=frozen.as_dict(), slot_id=slot.slot_id, frequency=frequency.canonical,
                    factor_identity_hash=factor_identity_hash, slot_base_dir=str(base_dir))
    if factor_file:
        resolved['factor_id'] = slot_options['factor_id']
    if causal_gate_report is not None:
        resolved['causal_gate_policy'] = causal_gate_policy
        # Keep runtime diagnostics (elapsed_sec, cutoffs, samples) out of config_hash / summary.json.
        resolved['causal_gate'] = causal_gate_semantic_summary(causal_gate_report)
    if overrides:
        resolved['execution_profile'] = overrides
    resolved = _canonicalize_config_order(resolved)
    fingerprints = result.data_identity['slot_data_fingerprint']
    hashes = {name: fingerprints[name] for name in ('execution_bars_sha256', 'factor_values_sha256')}
    return result, resolved, hashes, causal_gate_report


def evaluate(config: dict[str, Any], destination: Path | None) -> dict[str, Any]:
    from utils.causal_gate_window import parse_gate_window

    if "causal_gate_window_years" in config:
        config = {**config, "causal_gate_window_years": parse_gate_window(config["causal_gate_window_years"])}
    if 'evaluation_v2' in config:
        raise ValueError(
            'The Bar config key "evaluation_v2" has been removed. Remove it and set '
            '"trial_selection": {"method": "holm"} to request inference and the trial ledger.'
        )
    mode = config.get('analysis_mode')
    if mode is None:
        raise AnalysisPreconditionError('missing_analysis_mode', 'Explicit analysis_mode is required')
    if mode not in ('time_series', 'cross_sectional'):
        raise AnalysisPreconditionError('invalid_analysis_mode',
            'analysis_mode must be time_series or cross_sectional')
    diagnostics_requested = config.get('diagnostics_report', False)
    if not isinstance(diagnostics_requested, bool) or (diagnostics_requested and mode != 'time_series'):
        raise ValueError('diagnostics_report must be a boolean and requires time_series when enabled')
    options = dict(
        analysis_mode=mode, n_quantiles=config.get('n_quantiles', 5), min_ic_samples=config.get('min_ic_samples', 3),
        min_cross_section_size=config.get('min_cross_section_size', 3),
        factor_id=config.get('factor_id', 'factor_value'), diagnostics=diagnostics_requested,
        **{key: config[key] for key in _INFERENCE_OPTIONS if key in config},
    )
    causal_gate_report = None
    override_ref = config.get('_remote_identity_override')
    slot_eval = any(config.get(key) is not None for key in ('slot', 'slot_id', 'slot_config', 'factor_store_root', 'market_db'))
    if slot_eval:
        result, config, hashes, causal_gate_report = _evaluate_slot(config, options, destination=destination)
        if destination is None:
            return result
    else:
        result, hashes = _evaluate_csv(config, options, destination=destination)
        if destination is None:
            return result
    pub_config, pub_hashes = config, hashes
    if isinstance(override_ref, str) and override_ref.strip():
        from utils.data_store import _is_remote_strict, authorize_remote_input_file

        if _is_remote_strict():
            ov_path = authorize_remote_input_file(override_ref, label='remote_identity_override')
            override = json.loads(ov_path.read_text(encoding='utf-8'))
            if slot_eval:
                pub_config = {k: v for k, v in config.items() if k != '_remote_identity_override'}
                for rem_k in override.get('remove_keys', ()):
                    pub_config.pop(rem_k, None)
                pub_config.update(override.get('slot_overrides', {}))
                pub_config = _canonicalize_config_order(pub_config)
            else:
                pub_config = override.get('logical_config', pub_config)
                pub_hashes = override.get('input_file_hashes', pub_hashes)
    diagnostics_report = None
    if diagnostics_requested:
        from backtest_and_analysis.time_series.diagnostics_report import evaluate_diagnostics
        diagnostics_report = evaluate_diagnostics(result)
    published = publish_evaluation(result, pub_config, pub_hashes, destination, diagnostics_report=diagnostics_report)
    if causal_gate_report is not None:
        published['metrics']['causal_gate'] = causal_gate_report
    return published


def publish_evaluation(
    result: EvaluationResult, config: dict[str, Any], hashes: dict[str, str], destination: Path, *,
    diagnostics_report: dict[str, Any] | None = None,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
) -> dict[str, Any]:
    from backtest_and_analysis.time_series import (
        RESULT_SCHEMA_VERSION, ResultIdentity, sha256_file, write_evaluation_artifacts,
    )
    from utils.code_version import resolve_code_version
    from utils.market_db.identity import market_db_identity

    if identity := market_db_identity(result.data_identity):
        config = {**config, "market_db_identity": identity}
    code_version, code_version_source = resolve_code_version(Path(__file__).resolve().parents[2])
    identity = ResultIdentity(
        config_hash=hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
                                            allow_nan=False).encode()).hexdigest(),
        input_file_hashes=hashes, calendar_hash=result.calendar_identity['calendar_hash'],
        code_version=code_version, result_schema_version=RESULT_SCHEMA_VERSION)
    outputs = write_evaluation_artifacts(
        result, destination, result_identity=identity, config=config,
        code_version_source=code_version_source, diagnostics_report=diagnostics_report,
        mount_root=mount_root, expected_mount_id=expected_mount_id, protected=protected,
    )
    metrics = json.loads(outputs['summary'].read_text(encoding='utf-8'))
    metrics.pop('config')
    return dict(ok=True, exit_code=0, metrics=metrics,
        artifacts=[dict(artifact_type='evaluation_summary' if name == 'summary' else name,
                        path=str(path), sha256=sha256_file(path)) for name, path in outputs.items()])



_VALID_NEUTRALIZATION_MODES = frozenset(("raw", "industry", "market_cap", "both"))
_ATTRIBUTION_NEUTRALIZATION_KEYS = (
    "exposure_revision", "sample_scope", "winsorize_method",
    "winsorize_percentile", "mad_n", "min_group", "industry_missing", "min_stocks",
)


def _quote_table_ref(name: str) -> str:
    from utils.data_store import quote
    parts = str(name).split(".")
    return ".".join(quote(part) for part in parts)


def build_attribution_neutralization_meta(
    *,
    winsorize_method: str = "quantile",
    winsorize_percentile: float = 0.025,
    mad_n: float = 3.0,
    min_group: int | None = 5,
    industry_missing: str = "unknown",
    min_stocks: int = 100,
    sample_scope: str = "pool_intersect_tradable",
    exposure_revision: str | None = None,
) -> dict[str, Any]:
    """Normalize shared neutralization parameters for attribution_group_hash."""
    method = str(winsorize_method)
    return {
        "exposure_revision": exposure_revision,
        "sample_scope": sample_scope,
        "winsorize_method": method,
        "winsorize_percentile": float(winsorize_percentile) if method == "quantile" else None,
        "mad_n": float(mad_n) if method == "mad" else None,
        "min_group": min_group,
        "industry_missing": str(industry_missing),
        "min_stocks": int(min_stocks),
    }


def _compute_attribution_group_hash(
    *,
    raw_factor_values_sha256: str | None,
    execution_bars_sha256: str,
    slot_config_hash: str,
    calendar_hash: str,
    pool_name: str,
    factor_id: str,
    pub_config: Mapping[str, Any],
    neutralization_meta: Mapping[str, Any] | None,
) -> str:
    common_pub = {
        k: v for k, v in pub_config.items() if k not in ("neutralization", "market_db_identity")
    }
    common_neu = (
        {k: neutralization_meta.get(k) for k in _ATTRIBUTION_NEUTRALIZATION_KEYS}
        if neutralization_meta is not None
        else None
    )
    payload = {
        "raw_factor_values_sha256": raw_factor_values_sha256,
        "execution_bars_sha256": execution_bars_sha256,
        "slot_config_hash": slot_config_hash,
        "calendar_hash": calendar_hash,
        "pool_name": pool_name.strip() if isinstance(pool_name, str) else pool_name,
        "factor_id": factor_id,
        "pub_config": common_pub,
        "neutralization": common_neu,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def build_legacy_daily_identity_inputs(
    *,
    raw_factor_values_sha256: str | None,
    execution_bars_sha256: str,
    factor_values_sha256: str,
    slot_config_hash: str,
    calendar_hash: str,
    pool_name: str,
    factor_id: str,
    pub_config: Mapping[str, Any],
    neutralization_meta: Mapping[str, Any] | None,
) -> tuple[str, dict[str, str]]:
    """Compute attribution_group_hash and bind it into ResultIdentity input_file_hashes."""
    group_hash = _compute_attribution_group_hash(
        raw_factor_values_sha256=raw_factor_values_sha256,
        execution_bars_sha256=execution_bars_sha256,
        slot_config_hash=slot_config_hash,
        calendar_hash=calendar_hash,
        pool_name=pool_name,
        factor_id=factor_id,
        pub_config=pub_config,
        neutralization_meta=neutralization_meta,
    )
    hashes = {
        "execution_bars_sha256": execution_bars_sha256,
        "factor_values_sha256": factor_values_sha256,
        "attribution_group_hash": group_hash,
    }
    if raw_factor_values_sha256 is not None:
        hashes["raw_factor_values_sha256"] = raw_factor_values_sha256
    return group_hash, hashes


def _validate_legacy_daily_params(max_loss: Any, n_quantiles: Any) -> int:
    from numbers import Real
    import numpy as np

    if isinstance(max_loss, (bool, np.bool_)) or not isinstance(max_loss, Real) or not np.isfinite(max_loss) or not 0 <= max_loss <= 1:
        raise ValueError("max_loss must be a finite number in [0, 1]")
    if isinstance(n_quantiles, (bool, np.bool_)) or not isinstance(n_quantiles, (int, np.integer)) or n_quantiles <= 0:
        raise ValueError("n_quantiles must be a positive integer")
    return int(n_quantiles)


def _validate_neutralization_meta(meta: Any, *, expected_mode: str | None = None) -> None:
    if not isinstance(meta, Mapping):
        raise ValueError("neutralization_meta must be a mapping")
    mode = meta.get("mode")
    if not isinstance(mode, str) or mode not in _VALID_NEUTRALIZATION_MODES:
        raise ValueError(f"Invalid neutralization mode: {mode!r}")
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f"neutralization_meta[{expected_mode!r}]['mode'] must equal {expected_mode!r}")


def _legacy_results_from_bar_evaluation(
    result: EvaluationResult, *, keys: pd.Series, verified_calendar: Any,
    horizons: tuple[int, ...], n_quantiles: int = 5, min_cross_section_size: int = 3,
    pricing: pd.Series | None = None, factor_df: pd.DataFrame | None = None,
    input_count: int = 0, max_loss: float = 0.35,
) -> dict[str, pd.DataFrame]:
    """Derive legacy combined_results tables directly from a single bar_evaluation result."""
    from dataclasses import asdict
    import numpy as np
    import pandas as pd
    from backtest_and_analysis.alphalens_runner import InsufficientCrossSectionAssets, MaxLossExceededError
    from backtest_and_analysis.analysis_runner.daily_evaluation import (
        _align_daily_factor_and_pricing, _attach_trading_calendar_attr,
        _minimal_evaluation_results, _prepare_daily_clean_factor, _pricing_series_to_wide,
    )
    from backtest_and_analysis.evaluation import evaluate_interval_usability, kernels
    from backtest_and_analysis.evaluation.cross_section import (
        _daily_calendar_grid_arrays, _ic_summary, _resolved_usability_horizon, bartlett_hac,
    )

    unique_horizons = tuple(dict.fromkeys(int(p) for p in horizons))
    columns = [f"{p}D" for p in unique_horizons]

    def _check_loss(retained: int) -> None:
        if input_count > 0 and (loss := (input_count - retained) / input_count) > max_loss:
            raise MaxLossExceededError(f"max_loss exceeded: loss={loss:.6g}, max_loss={max_loss:.6g}, retained={retained}/{input_count}")

    def _minimal() -> dict[str, pd.DataFrame]:
        _check_loss(0)
        return _minimal_evaluation_results(unique_horizons, trading_calendar=verified_calendar)

    if factor_df is not None:
        if not factor_df.empty and len(factor_df.columns.unique()) < 2:
            raise InsufficientCrossSectionAssets()
        input_count = int(np.isfinite(factor_df.to_numpy(dtype=float, na_value=np.nan)).sum()) if not factor_df.empty else 0
        coverage = (factor_df.count().sum() / factor_df.size) if factor_df.size > 0 else 0.0
        if factor_df.empty or coverage < 0.05:
            return _minimal()
        aligned_pairs = None
        if pricing is not None:
            prices_df = _pricing_series_to_wide(pricing)
            if prices_df.empty:
                return _minimal()
            aligned_fixed, _ = _align_daily_factor_and_pricing(factor_df, prices_df)
            aligned_pairs = aligned_fixed.stack().dropna()
            aligned_pairs.index = pd.MultiIndex.from_arrays(
                [pd.DatetimeIndex(pd.to_datetime(aligned_pairs.index.get_level_values(0))).tz_localize(None).normalize(),
                 aligned_pairs.index.get_level_values(1)],
                names=["date", "asset"],
            )
            aligned_count = len(aligned_pairs)
        else:
            aligned_count = input_count
        if aligned_count < 50:
            return _minimal()
    else:
        aligned_pairs = None

    lbl, clean = result.per_bar_labels, None
    ts_to_date = pd.Series(
        pd.DatetimeIndex(pd.to_datetime(keys.index)).tz_localize(None).normalize(),
        index=pd.DatetimeIndex(keys.to_numpy()).tz_convert("UTC").as_unit("ns"),
    )
    if lbl is not None and not lbl.empty and "factor_value" in lbl.columns and "return_pct" in lbl.columns:
        lbl_work = lbl.assign(
            date=pd.DatetimeIndex(pd.DatetimeIndex(lbl["signal_timestamp"]).tz_convert("UTC").as_unit("ns").map(ts_to_date)).tz_localize(None).normalize(),
            period=lbl["horizon_bars"].astype(int).astype(str) + "D",
            ret=lbl["return_pct"].where(lbl["status"].eq("valid")),
        )
        wide_ret = lbl_work.pivot(index=["date", "instrument_id"], columns="period", values="ret")
        wide_ret.index.names = ["date", "asset"]
        fac_s = lbl_work.groupby(["date", "instrument_id"])["factor_value"].first().dropna()
        fac_s.index.names = ["date", "asset"]
        if aligned_pairs is not None:
            fac_s = fac_s.loc[fac_s.index.isin(aligned_pairs.index)]
        if (cols := [c for c in columns if c in wide_ret.columns]) and not fac_s.empty:
            clean = _prepare_daily_clean_factor(fac_s, wide_ret[cols], cols, int(n_quantiles))
    if clean is None or clean.empty:
        return _minimal()
    cols = [c for c in columns if c in clean.columns]
    retained = int((
        np.isfinite(clean["factor"].to_numpy(dtype=float, na_value=np.nan))
        & np.isfinite(clean["factor_quantile"].to_numpy(dtype=float, na_value=np.nan))
        & np.isfinite(clean[cols].to_numpy(dtype=float, na_value=np.nan)).any(axis=1)
    ).sum())
    _check_loss(retained)

    panel_dates = pd.DatetimeIndex(clean.index.get_level_values("date").unique(), name="date").sort_values()
    fac_wide = clean["factor"].unstack().reindex(index=panel_dates)
    f_mat = fac_wide.to_numpy(dtype=float, na_value=np.nan)
    ic_cols: dict[str, np.ndarray] = {}
    hac_inference: dict[str, Any] = {}
    for _, col in zip(unique_horizons, cols):
        r_mat = clean[col].unstack().reindex(index=panel_dates, columns=fac_wide.columns).to_numpy(dtype=float, na_value=np.nan)
        corr = kernels.spearman(f_mat, r_mat, min_samples=2, _legacy_covariance=True)
        ic_arr, cnt_arr = corr.values, corr.counts
        ic_cols[col] = ic_arr
        summary = _ic_summary(ic_arr[np.isfinite(ic_arr)])
        resolved_h = _resolved_usability_horizon(col, "daily")
        aligned = _daily_calendar_grid_arrays(panel_dates, ic_arr, cnt_arr, verified_calendar)
        if aligned is not None and resolved_h is not None and int(np.count_nonzero(np.isfinite(aligned[0]))) >= 3:
            hac, sizes = bartlett_hac(aligned[0], lag="auto", min_lag=resolved_h - 1, alpha=0.05), np.where(np.isfinite(aligned[0]), aligned[1], 0)
        else:
            hac, sizes = bartlett_hac(ic_arr, lag=0, min_lag=0, alpha=0.05), cnt_arr
        hac_inference[col] = asdict(evaluate_interval_usability(
            hac, point_estimate=summary.mean, point_reason=None if np.isfinite(summary.mean) else summary.reason,
            horizon=resolved_h, cross_section_sizes=sizes, ic_method="spearman",
        ))
    ic_data = pd.DataFrame(ic_cols, index=panel_dates)
    ic_data.attrs["hac_inference"] = hac_inference
    _attach_trading_calendar_attr(ic_data, verified_calendar)
    ir_df = pd.Series(
        {col: (v.mean() if len(v) == 1 else (v.mean() / v.std() if v.std() > 0 else np.nan)) for col, s in ic_data.items() for v in (s.dropna(),)},
        name="ir",
    ).rename_axis("period").to_frame()
    grp_keys = [clean["factor_quantile"], clean.index.get_level_values(0)]
    q_index = clean.groupby(grp_keys, sort=True).size().index
    q_index.names = ["factor_quantile", "date"]
    q_data, std_data = {}, {}
    for col in cols:
        ret = clean[col].astype(float)
        moments = (ret - ret.groupby(level=0).transform("mean")).groupby(grp_keys, sort=True).agg(["mean", "std", "count"])
        q_data[col] = moments["mean"].astype(float).reindex(q_index)
        std_data[col] = (moments["std"].astype(float) / np.sqrt(moments["count"])).reindex(q_index)
    return {"ic": ic_data, "ir": ir_df, "quantile_returns": pd.DataFrame(q_data, index=q_index), "std_err": pd.DataFrame(std_data, index=q_index)}


def _prepare_legacy_daily_context(
    *, pricing: pd.Series, factors: pd.DataFrame, price_fetcher: PriceFetcher,
    min_cross_section_size: int, calibration_scenario: Any, raw_inference: dict[str, Any],
):
    import pandas as pd

    from backtest_and_analysis.time_series.evaluator import _integer
    from slots.jq_ashare_local import daily_slot_config
    from utils.market_factor.bridge import factor_rows_on_grid

    min_cs = _integer(min_cross_section_size, 'min_cross_section_size')
    if calibration_scenario is not None and (not isinstance(calibration_scenario, str) or not calibration_scenario.strip()):
        raise ValueError('calibration_scenario must be a nonempty string')
    inference_options = {key: raw_inference[key] for key in _INFERENCE_OPTIONS if raw_inference[key] is not None}
    verified = pricing.attrs['trading_calendar']
    dates = pd.DatetimeIndex(factors.index).tz_localize(None).normalize()
    on_grid = factor_rows_on_grid(pd.Series(dates.isin(verified.sessions()), index=factors.index), factors.notna().any(axis=1))
    dates_on_grid = dates[on_grid.to_numpy()]
    if not on_grid.any():
        raise ValueError('No factor rows on the daily evaluation grid')
    start, signal_end = dates_on_grid.min(), dates_on_grid.max()
    end = max(signal_end, pricing.index.get_level_values('date').max())
    config = daily_slot_config(start=start.date().isoformat(), end=end.date().isoformat())
    slot = price_fetcher.daily_evaluation_slot(pricing, config)
    if not slot.calendar.sessions().equals(verified.sessions(start, end)):
        raise ValueError('Legacy trading dates disagree with the A-share Slot calendar')
    grid = slot.calendar.bar_grid('1d')
    keys = grid.set_index(pd.to_datetime(grid.session_id)).timestamp_utc
    return min_cs, inference_options, verified, on_grid, dates_on_grid, start, signal_end, config, slot, keys


def _build_legacy_daily_pub_config(
    *, config: Any, factor_id: str, pool_name: str, price_fetcher: PriceFetcher,
    entry_offset_bars: int, horizons: tuple[int, ...], n_quantiles: int,
    min_cross_section_size: int, start: Any, signal_end: Any,
    inference_options: dict[str, Any], neutralization_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    pub_config = dict(
        slot_config=config.as_dict(), analysis_mode='cross_sectional', frequency='1d', factor_id=factor_id,
        pool_name=pool_name, price_source=price_fetcher.price_table, entry_offset_bars=entry_offset_bars,
        horizons=list(horizons), n_quantiles=n_quantiles, min_cross_section_size=min_cross_section_size,
        signal_window={'start': start.date().isoformat(), 'end': signal_end.date().isoformat()},
    )
    if neutralization_meta is not None:
        pub_config['neutralization'] = dict(neutralization_meta)
    for key, value in inference_options.items():
        pub_config[key] = (
            {'train_end': value.train_end.isoformat() if hasattr(value.train_end, 'isoformat') else value.train_end,
             'oos_start': value.oos_start.isoformat() if hasattr(value.oos_start, 'isoformat') else value.oos_start}
            if key == 'split' and not isinstance(value, Mapping) else value
        )
    return pub_config


def _publish_one_legacy_variant(
    destination: Path, *, slot: Any, signal_frame: pd.DataFrame, instruments: list[str],
    config: Any, price_fetcher: PriceFetcher, factor_id: str, pool_name: str,
    horizons: tuple[int, ...], entry_offset_bars: int, n_quantiles: int, min_cs: int,
    start: Any, signal_end: Any, inference_options: dict[str, Any],
    precomputed_labels: pd.DataFrame | None = None,
    neutralization_meta: Mapping[str, Any] | None = None,
    attribution_neutralization_meta: Mapping[str, Any] | None = None,
    raw_factor_values_sha256: str | None = None,
    legacy_factor_df: pd.DataFrame | None = None,
    pricing: pd.Series | None = None,
    keys: pd.Series | None = None,
    verified_calendar: Any = None,
    max_loss: float = 0.35,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
):
    from backtest_and_analysis.time_series.artifacts import (
        LegacyEvaluationOutputError, validate_evaluation_output_dir,
    )
    from backtest_and_analysis.time_series.evaluator import evaluate_slot

    destination = Path(destination)
    completed = preserve_summary = False
    try:
        validate_evaluation_output_dir(destination)
        slot_n_quantiles = max(2, int(n_quantiles))
        result = evaluate_slot(
            slot, signal_frame, frequency='1d', start_date=config.calendar.options['start'],
            end_date=config.calendar.options['end'], instruments=instruments,
            analysis_mode='cross_sectional', horizons=horizons, entry_offset_bars=entry_offset_bars,
            n_quantiles=slot_n_quantiles, min_cross_section_size=min_cs, factor_id=factor_id,
            precomputed_labels=precomputed_labels, **inference_options,
        )
        legacy_out = None
        if legacy_factor_df is not None and keys is not None:
            legacy_out = _legacy_results_from_bar_evaluation(
                result, keys=keys, verified_calendar=verified_calendar, horizons=horizons,
                n_quantiles=n_quantiles, min_cross_section_size=min_cs,
                pricing=pricing, factor_df=legacy_factor_df, max_loss=max_loss,
            )
        if isinstance(pool_name, str) and (clean_pool := pool_name.strip()):
            result.data_identity['pool_name'] = clean_pool
        neu_copy = dict(neutralization_meta) if neutralization_meta is not None else None
        if neu_copy is not None:
            result.data_identity['neutralization'] = neu_copy
        fp = result.data_identity['slot_data_fingerprint']
        pub_config = _build_legacy_daily_pub_config(
            config=config, factor_id=factor_id, pool_name=pool_name, price_fetcher=price_fetcher,
            entry_offset_bars=entry_offset_bars, horizons=horizons, n_quantiles=slot_n_quantiles,
            min_cross_section_size=min_cs, start=start, signal_end=signal_end,
            inference_options=inference_options, neutralization_meta=neu_copy,
        )
        shared_neu = attribution_neutralization_meta if attribution_neutralization_meta is not None else neu_copy
        group_hash, hashes = build_legacy_daily_identity_inputs(
            raw_factor_values_sha256=raw_factor_values_sha256,
            execution_bars_sha256=fp['execution_bars_sha256'],
            factor_values_sha256=fp['factor_values_sha256'],
            slot_config_hash=result.data_identity['slot_config_hash'],
            calendar_hash=result.calendar_identity['calendar_hash'],
            pool_name=pool_name,
            factor_id=factor_id,
            pub_config=pub_config,
            neutralization_meta=shared_neu,
        )
        if raw_factor_values_sha256 is not None:
            result.data_identity['raw_factor_values_sha256'] = raw_factor_values_sha256
        result.data_identity['attribution_group_hash'] = group_hash
        if mount_root is not None:
            from utils.protected_paths import ensure_anchored_dir, verify_mount_root
            ensure_anchored_dir(destination, protected=protected, label='publication_dir', mount_root=mount_root, expected_mount_id=expected_mount_id)
            verify_mount_root(mount_root, expected_id=expected_mount_id, label='publication_dir')
        publish_evaluation(
            result, pub_config, hashes, destination,
            mount_root=mount_root, expected_mount_id=expected_mount_id, protected=protected,
        )
        completed = True
        return result, legacy_out
    except LegacyEvaluationOutputError:
        preserve_summary = True
        raise
    finally:
        if not completed and not preserve_summary and destination.is_dir():
            if mount_root is None or _mount_is_valid(mount_root, expected_mount_id):
                (destination / 'summary.json').unlink(missing_ok=True)


def _mount_is_valid(mount_root: str | Path, expected_mount_id: tuple[int, int] | None) -> bool:
    from utils.protected_paths import verify_mount_root
    try:
        verify_mount_root(mount_root, expected_id=expected_mount_id, label='publication_dir')
        return True
    except ValueError:
        return False


def _union_factor_grid(variants: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a uniform finite placeholder frame covering the union of valid keys across variants."""
    import numpy as np
    import pandas as pd

    frames = list(variants.values())
    ref = frames[0]
    if all(df.index.equals(ref.index) and df.columns.equals(ref.columns) for df in frames[1:]):
        union_index, union_cols = ref.index, ref.columns
    else:
        union_index, union_cols = ref.index, ref.columns
        for df in frames[1:]:
            union_index = union_index.union(df.index)
            union_cols = union_cols.union(df.columns)
        union_index = union_index.sort_values()
    any_finite = np.zeros((len(union_index), len(union_cols)), dtype=bool)
    for df in frames:
        aligned = df.reindex(index=union_index, columns=union_cols)
        any_finite |= np.isfinite(aligned.to_numpy(dtype=float, na_value=np.nan))
    return pd.DataFrame(
        np.where(any_finite, 1.0, np.nan), index=union_index, columns=union_cols, dtype=float,
    )


def publish_legacy_daily_evaluation_variants(
    base_directory: Path, *, pricing: pd.Series,
    variants: Mapping[str, pd.DataFrame],
    neutralization_meta: Mapping[str, Mapping[str, Any]],
    price_fetcher: PriceFetcher, factor_id: str, pool_name: str,
    horizons: tuple[int, ...], entry_offset_bars: int, n_quantiles: int,
    min_cross_section_size: int = 3, max_loss: float = 0.35,
    split: Any = None, bootstrap: Any = None,
    hac_lag: Any = None, direction: Any = None, standardization: Any = None,
    calibration_scenario: Any = None, trial_selection: Any = None,
    return_legacy_results: bool = True,
    raw_factor_values_sha256: str | None = None,
    raw_factor_df: pd.DataFrame | None = None,
    attribution_neutralization_meta: Mapping[str, Any] | None = None,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
) -> dict[str, pd.DataFrame] | None:
    """Evaluate 1..4 neutralization variants sharing a frozen Slot and union-key label pass."""
    import shutil
    import pandas as pd

    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler, freeze_slot_execution_bars
    from backtest_and_analysis.time_series.evaluator import rebind_labels_for_factor
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from backtest_and_analysis.time_series.labels import _normalize_bar_horizons
    from slots.jq_ashare_local.feed import AShareBarFeed, AShareDailyEvaluationFeed
    from utils.data_revision import frame_digest
    from utils.time_axis import Frequency

    n_quantiles = _validate_legacy_daily_params(max_loss, n_quantiles)
    if not variants:
        raise ValueError('variants must not be empty')
    if set(neutralization_meta.keys()) != set(variants.keys()):
        raise ValueError('neutralization_meta keys must match variants keys')
    for mode in variants:
        _validate_neutralization_meta(neutralization_meta[mode], expected_mode=mode)
    if 'raw' not in variants and raw_factor_values_sha256 is None and raw_factor_df is None:
        raise ValueError(
            "Non-raw neutralization publication requires raw_factor_values_sha256 or raw_factor_df"
        )
    shared_neu_meta = (
        dict(attribution_neutralization_meta)
        if attribution_neutralization_meta is not None
        else next(
            (neutralization_meta[m] for m in variants if m != 'raw'),
            neutralization_meta[next(iter(variants))],
        )
    )
    raw_inference = {
        'split': split, 'bootstrap': bootstrap, 'hac_lag': hac_lag, 'direction': direction,
        'standardization': standardization, 'calibration_scenario': calibration_scenario,
        'trial_selection': trial_selection,
    }
    union_factors = _union_factor_grid(variants)
    min_cs, inference_options, verified, on_grid, dates, start, signal_end, config, slot, keys = (
        _prepare_legacy_daily_context(
            pricing=pricing, factors=union_factors, price_fetcher=price_fetcher,
            min_cross_section_size=min_cross_section_size,
            calibration_scenario=calibration_scenario, raw_inference=raw_inference,
        )
    )
    mapped_ts = pd.DatetimeIndex(dates.map(keys))
    raw_source = variants['raw'] if 'raw' in variants else raw_factor_df
    shared_raw_sha = (
        raw_factor_values_sha256
        if raw_factor_values_sha256 is not None
        else (
            frame_digest(bar_factor_frame(
                raw_source.reindex(index=union_factors.index, columns=union_factors.columns)
                .loc[on_grid].set_axis(mapped_ts)
            ))
            if raw_source is not None
            else None
        )
    )
    if isinstance(slot.bar_feed, AShareBarFeed) and not isinstance(slot.bar_feed, AShareDailyEvaluationFeed):
        slot = replace(slot, bar_feed=AShareDailyEvaluationFeed(slot.bar_feed))
    union_signals = union_factors.loc[on_grid].set_axis(mapped_ts)
    union_frame = bar_factor_frame(union_signals)
    instruments = sorted(union_signals.columns.tolist())
    parsed_freq = Frequency.parse('1d')
    start_s, end_s = config.calendar.options['start'], config.calendar.options['end']
    strategy = UnifiedReturnLabeler.from_slot(slot).resolve_bucket_strategy(parsed_freq, instruments, None)
    slot = freeze_slot_execution_bars(
        slot, instruments=instruments, frequency=parsed_freq,
        start_date=start_s, end_date=end_s, bucket_strategy=strategy,
    )
    base_labels = UnifiedReturnLabeler.from_slot(slot).label(
        instruments, parsed_freq, start_date=start_s, end_date=end_s,
        horizons=_normalize_bar_horizons(horizons), entry_offset_bars=entry_offset_bars,
        factors=union_frame, bucket_strategy=strategy, capture_data_identity=True,
    )
    base_directory = Path(base_directory)
    staging = base_directory / f'.staging_{uuid4().hex}'
    if mount_root is not None:
        from utils.protected_paths import ensure_anchored_dir, verify_mount_root
        ensure_anchored_dir(base_directory, protected=protected, label='publication_dir', mount_root=mount_root, expected_mount_id=expected_mount_id)
        ensure_anchored_dir(staging, protected=protected, label='publication_staging_dir', must_be_under=base_directory, mount_root=mount_root, expected_mount_id=expected_mount_id)
    else:
        base_directory.mkdir(parents=True, exist_ok=True)
        staging.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    raw_legacy_results: dict[str, pd.DataFrame] | None = None
    try:
        for mode, variant_df in variants.items():
            aligned = variant_df.reindex(index=union_factors.index, columns=union_factors.columns)
            signal_frame = bar_factor_frame(aligned.loc[on_grid].set_axis(mapped_ts))
            variant_labels = rebind_labels_for_factor(base_labels, signal_frame)
            leaf = uuid4().hex
            _, legacy_out = _publish_one_legacy_variant(
                staging / leaf, slot=slot, signal_frame=signal_frame, instruments=instruments,
                config=config, price_fetcher=price_fetcher, factor_id=factor_id, pool_name=pool_name,
                horizons=horizons, entry_offset_bars=entry_offset_bars, n_quantiles=n_quantiles,
                min_cs=min_cs, start=start, signal_end=signal_end, inference_options=inference_options,
                precomputed_labels=variant_labels, neutralization_meta=neutralization_meta[mode],
                attribution_neutralization_meta=shared_neu_meta,
                raw_factor_values_sha256=shared_raw_sha,
                legacy_factor_df=variant_df if (mode == 'raw' and return_legacy_results) else None, pricing=pricing,
                keys=keys, verified_calendar=verified, max_loss=max_loss,
                mount_root=mount_root, expected_mount_id=expected_mount_id, protected=protected,
            )
            staged.append((staging / leaf, base_directory / leaf))
            if mode == 'raw' and return_legacy_results:
                raw_legacy_results = legacy_out
        for src, dst in staged:
            if mount_root is not None:
                verify_mount_root(mount_root, expected_id=expected_mount_id, label='publication_dir')
            shutil.move(str(src), str(dst))
    finally:
        if mount_root is None or _mount_is_valid(mount_root, expected_mount_id):
            shutil.rmtree(staging, ignore_errors=True)
    return raw_legacy_results if return_legacy_results else None


def publish_legacy_daily_evaluation(
    destination: Path, *, pricing: pd.Series, factors: pd.DataFrame, price_fetcher: PriceFetcher,
    factor_id: str, pool_name: str, horizons: tuple[int, ...], entry_offset_bars: int, n_quantiles: int,
    min_cross_section_size: int = 3, max_loss: float = 0.35,
    split: Any = None, bootstrap: Any = None, hac_lag: Any = None,
    direction: Any = None, standardization: Any = None, calibration_scenario: Any = None,
    trial_selection: Any = None, return_legacy_results: bool = False,
    neutralization_meta: Mapping[str, Any] | None = None,
    raw_factor_values_sha256: str | None = None,
    raw_factor_df: pd.DataFrame | None = None,
    attribution_neutralization_meta: Mapping[str, Any] | None = None,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
) -> dict[str, pd.DataFrame] | None:
    """Use the same daily price snapshot and pool values as the historical runner."""
    import pandas as pd

    from backtest_and_analysis.time_series.artifacts import (
        LegacyEvaluationOutputError, validate_evaluation_output_dir,
    )
    from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
    from utils.data_revision import frame_digest

    n_quantiles = _validate_legacy_daily_params(max_loss, n_quantiles)
    if neutralization_meta is not None:
        _validate_neutralization_meta(neutralization_meta)
        if (
            neutralization_meta.get('mode') != 'raw'
            and raw_factor_values_sha256 is None
            and raw_factor_df is None
        ):
            raise ValueError(
                "Non-raw neutralization publication requires raw_factor_values_sha256 or raw_factor_df"
            )
    if return_legacy_results:
        from backtest_and_analysis.evaluation.labels import validate_daily_horizons
        horizons = tuple(dict.fromkeys(validate_daily_horizons(horizons, entry_offset_bars)))
    destination = Path(destination)
    completed = False
    preserve_summary = False
    try:
        validate_evaluation_output_dir(destination)
        if return_legacy_results:
            import numpy as np
            from backtest_and_analysis.alphalens_runner import InsufficientCrossSectionAssets, MaxLossExceededError
            from backtest_and_analysis.analysis_runner.daily_evaluation import _minimal_evaluation_results
            if not factors.empty and len(factors.columns.unique()) < 2:
                raise InsufficientCrossSectionAssets()
            coverage = (factors.count().sum() / factors.size) if factors.size > 0 else 0.0
            if factors.empty or coverage < 0.05:
                input_count = int(np.isfinite(factors.to_numpy(dtype=float, na_value=np.nan)).sum()) if not factors.empty else 0
                if input_count > 0 and 1.0 > max_loss:
                    raise MaxLossExceededError(f"max_loss exceeded: loss=1, max_loss={max_loss:.6g}, retained=0/{input_count}")
                return _minimal_evaluation_results(horizons, trading_calendar=pricing.attrs.get('trading_calendar'))
        raw_inference = {
            'split': split, 'bootstrap': bootstrap, 'hac_lag': hac_lag, 'direction': direction,
            'standardization': standardization, 'calibration_scenario': calibration_scenario,
            'trial_selection': trial_selection,
        }
        min_cs, inference_options, verified, on_grid, dates, start, signal_end, config, slot, keys = (
            _prepare_legacy_daily_context(
                pricing=pricing, factors=factors, price_fetcher=price_fetcher,
                min_cross_section_size=min_cross_section_size,
                calibration_scenario=calibration_scenario, raw_inference=raw_inference,
            )
        )
        signals = factors.loc[on_grid].set_axis(pd.DatetimeIndex(dates.map(keys)))
        signal_frame = bar_factor_frame(signals)
        shared_raw_sha = (
            raw_factor_values_sha256
            if raw_factor_values_sha256 is not None
            else (
                frame_digest(bar_factor_frame(raw_factor_df.loc[on_grid].set_axis(pd.DatetimeIndex(dates.map(keys)))))
                if raw_factor_df is not None
                else frame_digest(signal_frame)
            )
        )
        _, legacy_out = _publish_one_legacy_variant(
            destination, slot=slot, signal_frame=signal_frame,
            instruments=signals.columns.tolist(), config=config, price_fetcher=price_fetcher,
            factor_id=factor_id, pool_name=pool_name, horizons=horizons,
            entry_offset_bars=entry_offset_bars, n_quantiles=n_quantiles, min_cs=min_cs,
            start=start, signal_end=signal_end, inference_options=inference_options,
            neutralization_meta=neutralization_meta,
            attribution_neutralization_meta=attribution_neutralization_meta,
            raw_factor_values_sha256=shared_raw_sha,
            legacy_factor_df=factors if return_legacy_results else None, pricing=pricing,
            keys=keys, verified_calendar=verified, max_loss=max_loss,
        )
        completed = True
        return legacy_out if return_legacy_results else None
    except LegacyEvaluationOutputError:
        preserve_summary = True
        raise
    finally:
        if not completed and not preserve_summary and destination.is_dir():
            (destination / 'summary.json').unlink(missing_ok=True)


def _can_probe_neutralization_exposures(conn: Any, config: Mapping[str, Any]) -> bool:
    """Return True when DB exposes tradable state and both exposure tables with required columns."""
    import duckdb
    from utils.data_store import quote
    from utils.dynamic_stock_pool import DynamicStockPoolManager, StockFilter

    price_tbl = str(config.get('price_table') or 'price_data')
    fund_tbl = str(config.get('fundamental_table') or 'factor_data')
    ind_tbl = str(config.get('industry_table') or 'industry_membership')
    try:
        for tbl, col in ((fund_tbl, 'natural_log_of_market_cap'), (ind_tbl, 'sw_l1_code')):
            conn.execute(f"SELECT {quote(col)} FROM {_quote_table_ref(tbl)} LIMIT 0")
        DynamicStockPoolManager(
            db_connection=conn, price_table=price_tbl, fundamental_table=fund_tbl,
            data_config_path=config.get('data_config_path'),
        )._resolve_selection([StockFilter(f, '==', 0) for f in ('is_st', 'paused', 'is_new_stock')])
        return True
    except (RuntimeError, ValueError, duckdb.Error):
        return False


def resolve_daily_neutralization_modes(
    config: Mapping[str, Any], *, conn: Any = None,
) -> tuple[str, ...]:
    """Resolve effective neutralization modes for a daily evaluation run.

    Explicit ``neutralization_modes`` are validated strictly and never degraded.
    When omitted, auto-default uses all 4 modes if exposure/state tables exist,
    otherwise logs a warning and falls back to ``('raw',)``.
    """
    import logging
    from contextlib import suppress
    from factor_synthesis.core.single_factor_neutralization import (
        NEUTRALIZATION_MODES, validate_neutralization_modes,
    )
    from utils.data_store import connect_read_only

    explicit_modes = config.get('neutralization_modes')
    if explicit_modes is not None:
        return validate_neutralization_modes(explicit_modes)
    duckdb_path = config.get('duckdb_path')
    if conn is None and not duckdb_path:
        return ('raw',)
    owns_conn = conn is None
    active_conn = conn if conn is not None else connect_read_only(str(duckdb_path))
    try:
        if _can_probe_neutralization_exposures(active_conn, config):
            return NEUTRALIZATION_MODES
        logging.getLogger(__name__).warning(
            "Exposure/state tables unavailable for automatic 4-mode neutralization; falling back to ('raw',)."
        )
        return ('raw',)
    finally:
        if owns_conn:
            with suppress(Exception):
                active_conn.close()


def publish_daily_bar_evaluation(
    config: Mapping[str, Any],
    *,
    factor_name: str,
    pool_name: str,
    factors: pd.DataFrame,
    pricing: pd.Series,
    price_fetcher: PriceFetcher,
    runner: Any = None,
    periods: tuple[int, ...] | None = None,
    n_quantiles: int | None = None,
    execution_lag: int | None = None,
    min_cross_section_size: int = 3,
    shared_context: Any = None,
    engine: Any = None,
    pool_mask: pd.DataFrame | pd.MultiIndex | None = None,
    return_legacy_results: bool = True,
) -> dict[str, pd.DataFrame] | None:
    """Publish 1..4 neutralization variants for a daily single-factor evaluation."""
    import logging
    from contextlib import suppress
    import pandas as pd
    from utils.file_lock import fetcher_lock
    from factor_synthesis.core.single_factor_neutralization import (
        NEUTRALIZATION_MODES, _build_sample_mask_wide, _normalize_dates,
        build_neutralization_metadata, generate_neutralized_variants, validate_neutralization_modes,
    )
    from utils.batch_shared_data import BatchSharedDataContext
    from utils.data_store import connect_read_only

    directory = config.get('_bar_evaluation_directory')
    if directory is None:
        return None
    inference_options = {k: config[k] for k in _INFERENCE_OPTIONS if config.get(k) is not None}
    resolved_periods = tuple(periods if periods is not None else runner.periods)
    resolved_lag = int(execution_lag if execution_lag is not None else runner.execution_lag)
    resolved_quantiles = int(n_quantiles if n_quantiles is not None else runner.n_quantiles)
    explicit_modes = config.get('neutralization_modes')
    has_db_context = shared_context is not None or engine is not None or bool(config.get('duckdb_path'))
    if explicit_modes is None and not has_db_context and pool_mask is None:
        with fetcher_lock(price_fetcher):
            return publish_legacy_daily_evaluation(
                directory / uuid4().hex, pricing=pricing, factors=factors, price_fetcher=price_fetcher,
                factor_id=factor_name, pool_name=pool_name, horizons=resolved_periods,
                entry_offset_bars=resolved_lag, n_quantiles=resolved_quantiles,
                min_cross_section_size=min_cross_section_size, return_legacy_results=return_legacy_results, **inference_options,
            )
    modes = ('raw',) if (explicit_modes is None and not has_db_context) else (
        validate_neutralization_modes(explicit_modes) if explicit_modes is not None else NEUTRALIZATION_MODES
    )
    neu_cfg = config.get('neutralization') if isinstance(config.get('neutralization'), Mapping) else {}
    neu_kw = dict(
        winsorize_method=str(neu_cfg.get('winsorize_method', 'quantile')),
        winsorize_percentile=float(neu_cfg.get('winsorize_percentile', 0.025)),
        mad_n=float(neu_cfg.get('mad_n', 3.0)),
        min_group=neu_cfg.get('min_group', 5),
        industry_missing=str(neu_cfg.get('industry_missing', 'unknown')),
        min_stocks=int(neu_cfg.get('min_stocks', 100)),
    )
    exposure_rev: str | None = None
    raw_df_override: pd.DataFrame | None = None
    variants: dict[str, pd.DataFrame] | None = None
    sample_scope = 'pool_intersect_tradable'
    if has_db_context:
        conn = engine if engine is not None else (connect_read_only(str(config['duckdb_path'])) if config.get('duckdb_path') else None)
        if conn is None:
            raise ValueError('Neutralized bar evaluation requires an engine or duckdb_path')
        owns_conn = engine is None
        price_tbl = str(config.get('price_table') or 'price_data')
        fund_tbl = str(config.get('fundamental_table') or 'factor_data')
        ind_tbl = str(config.get('industry_table') or 'industry_membership')
        if explicit_modes is None:
            can_filter = _can_probe_neutralization_exposures(conn, config)
            if not can_filter:
                logging.getLogger(__name__).warning(
                    "Exposure/state tables unavailable for automatic 4-mode neutralization; falling back to ('raw',)."
                )
                modes = ('raw',)
        else:
            import duckdb
            from utils.data_store import quote
            for req_modes, tbl, col in (
                (('industry', 'both'), ind_tbl, 'sw_l1_code'),
                (('market_cap', 'both'), fund_tbl, 'natural_log_of_market_cap'),
            ):
                matched = [m for m in modes if m in req_modes]
                if matched:
                    try:
                        conn.execute(f"SELECT {quote(col)} FROM {_quote_table_ref(tbl)} LIMIT 0")
                    except (RuntimeError, ValueError, duckdb.Error) as exc:
                        if owns_conn:
                            with suppress(Exception):
                                conn.close()
                        raise ValueError(
                            f"Neutralization mode(s) {matched} require {tbl}.{col}: {exc}"
                        ) from exc
            can_filter = any(m != 'raw' for m in modes)
        if not can_filter:
            from utils.dynamic_stock_pool import DynamicStockPoolManager, StockFilter
            try:
                DynamicStockPoolManager(
                    db_connection=conn, price_table=price_tbl, fundamental_table=fund_tbl,
                    data_config_path=config.get('data_config_path'),
                )._resolve_selection(
                    [StockFilter(f, '==', 0) for f in ('is_st', 'paused', 'is_new_stock')],
                    allow_missing_fundamental=True,
                )
                can_filter = True
            except (RuntimeError, ValueError):
                can_filter = False
        if can_filter:
            ctx = shared_context if shared_context is not None else BatchSharedDataContext(use_batch_shared_returns=False)
            owns_ctx = shared_context is None
            try:
                start_str = pd.DatetimeIndex(factors.index).min().strftime('%Y-%m-%d')
                end_str = pd.DatetimeIndex(factors.index).max().strftime('%Y-%m-%d')
                snap = ctx.get_or_load_neutralization_exposures(
                    conn, start_date=start_str, end_date=end_str, stocks=factors.columns.tolist(),
                    db_path=config.get('duckdb_path'),
                    fundamental_table=fund_tbl,
                    price_table=price_tbl,
                    industry_table=str(config.get('industry_table') or 'industry_membership'),
                    data_config_path=config.get('data_config_path'),
                )
                exposure_rev = snap.exposure_revision
                variants = generate_neutralized_variants(
                    factors, modes=modes, pool_mask=pool_mask, tradable_rows=snap.tradable_rows,
                    market_cap_wide=snap.market_cap_wide, industry_wide=snap.industry_wide, **neu_kw,
                )
                if 'raw' not in variants:
                    import numpy as np
                    factor_dates = _normalize_dates(pd.DatetimeIndex(pd.to_datetime(factors.index)).tz_localize(None), 'factor_df')
                    raw_mask = _build_sample_mask_wide(factor_dates, factors.columns, pool_mask, snap.tradable_rows).to_numpy(dtype=bool)
                    raw_vals = np.where(raw_mask, factors.to_numpy(dtype=float, na_value=np.nan), np.nan)
                    raw_df_override = pd.DataFrame(raw_vals, index=factors.index, columns=factors.columns, dtype=float)
            finally:
                if owns_ctx:
                    ctx.close()
                if owns_conn:
                    with suppress(Exception):
                        conn.close()
        elif owns_conn:
            with suppress(Exception):
                conn.close()
    if variants is None:
        if pool_mask is not None:
            factor_dates = _normalize_dates(pd.DatetimeIndex(pd.to_datetime(factors.index)).tz_localize(None), 'factor_df')
            norm_mask: Any = pool_mask
            if isinstance(pool_mask, pd.DataFrame):
                norm_mask = pool_mask.set_axis(pd.DatetimeIndex(pd.to_datetime(pool_mask.index)).tz_localize(None))
            elif isinstance(pool_mask, pd.MultiIndex):
                lv0 = pd.DatetimeIndex(pd.to_datetime(pool_mask.get_level_values(0))).tz_localize(None)
                norm_mask = pd.MultiIndex.from_arrays([lv0, pool_mask.get_level_values(1)], names=pool_mask.names)
            mask = _build_sample_mask_wide(factor_dates, factors.columns, norm_mask, None)
            raw_filtered, sample_scope = factors.where(mask.to_numpy(dtype=bool)), 'pool_only'
        else:
            raw_filtered, sample_scope = factors, 'unfiltered'
        variants = {'raw': raw_filtered}
    neu_meta = {
        m: build_neutralization_metadata(m, exposure_revision=exposure_rev, sample_scope=sample_scope, **neu_kw)
        for m in modes
    }
    attribution_neu_meta = build_attribution_neutralization_meta(
        exposure_revision=exposure_rev, sample_scope=sample_scope, **neu_kw,
    )
    if modes == ('raw',):
        with fetcher_lock(price_fetcher):
            return publish_legacy_daily_evaluation(
                directory / uuid4().hex, pricing=pricing, factors=variants['raw'], price_fetcher=price_fetcher,
                factor_id=factor_name, pool_name=pool_name, horizons=resolved_periods,
                entry_offset_bars=resolved_lag, n_quantiles=resolved_quantiles,
                min_cross_section_size=min_cross_section_size,
                neutralization_meta=neu_meta['raw'],
                attribution_neutralization_meta=attribution_neu_meta,
                return_legacy_results=return_legacy_results, **inference_options,
            )
    with fetcher_lock(price_fetcher):
        return publish_legacy_daily_evaluation_variants(
            directory, pricing=pricing, variants=variants, neutralization_meta=neu_meta,
            price_fetcher=price_fetcher, factor_id=factor_name, pool_name=pool_name,
            horizons=resolved_periods, entry_offset_bars=resolved_lag, n_quantiles=resolved_quantiles,
            min_cross_section_size=min_cross_section_size, return_legacy_results=return_legacy_results,
            raw_factor_df=raw_df_override,
            attribution_neutralization_meta=attribution_neu_meta,
            **inference_options,
        )


def ingest_legacy_daily_evaluations(
    directory: Path, results_db: Path, *, expected_count: int, run_id: str,
    mount_root: str | Path | None = None,
    expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
) -> dict[str, Any]:
    """Ingest every publication from the completed single-factor execution."""
    from backtest_and_analysis.time_series import sha256_file
    from backtest_and_analysis.bar_evaluation import BarEvaluationPreconditionError, ingest_evaluation
    from backtest_and_analysis.bar_evaluation.schema import _catalog_columns
    from utils.duckdb_lock import acquire_exclusive_write_conn

    evaluations: list[Path] = []
    runs, artifacts = [], []
    try:
        evaluations = sorted(directory.iterdir())
        if len(evaluations) != expected_count:
            raise ValueError('Daily evaluation publication count does not match completed analyses')
        has_non_raw = False
        for path in evaluations:
            summary_path = path / 'summary.json'
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                neu = (summary.get('data_identity') or {}).get('neutralization')
                mode = neu.get('mode') if isinstance(neu, Mapping) else 'raw'
                if mode is not None and mode != 'raw':
                    has_non_raw = True
                    break
        resolved_db = Path(results_db).expanduser().resolve()
        if has_non_raw and resolved_db.exists():
            with acquire_exclusive_write_conn(
                resolved_db, mount_root=mount_root, expected_mount_id=expected_mount_id, protected=protected,
            ) as session:
                catalog = _catalog_columns(session.conn)
            if 'bar_evaluation_runs' in catalog and 'neutralization_mode' not in catalog['bar_evaluation_runs']:
                raise BarEvaluationPreconditionError(
                    'bar_evaluation_runs missing neutralization_mode column; '
                    'upgrade explicitly with migrate_bar_evaluation_db(db_path)'
                )
        for path in evaluations:
            publication = [
                dict(artifact_type=kind, path=str(path / name), sha256=sha256_file(path / name))
                for kind, name in (
                    ('evaluation_summary', 'summary.json'), ('per_bar_labels', 'per_bar_labels.csv'),
                    ('ic_by_horizon', 'ic_by_horizon.csv'), ('quantile_stats', 'quantile_stats.csv'),
                )
            ]
            receipt = ingest_evaluation(
                results_db, evaluation_dir=path, artifacts=publication, run_id=run_id,
                mount_root=mount_root, expected_mount_id=expected_mount_id, protected=protected,
            )
            runs.append(dict(identity_hash=receipt.identity_hash, status=receipt.status))
            artifacts.extend(publication)
    except Exception as exc:
        raise BarEvaluationStoreFailure(exc, evaluations[len(runs):]) from exc
    database = dict(path=str(results_db), runs=runs)
    if len(runs) == 1:
        database.update(runs[0])
    return dict(results_db=database, artifacts=artifacts)

def _read_tabular_input(path: Path, kind: str):
    if path.suffix.lower() != ".parquet":
        from backtest_and_analysis.time_series import read_bar_csv, read_factor_csv

        return read_bar_csv(path) if kind == "bars" else read_factor_csv(path)
    import pandas as pd
    from utils.contracts.bar_contracts import validate_bar_frame, validate_factor_frame
    from utils.contracts.csv_reader import _record_raw_coverage

    frame = pd.read_parquet(path).rename(columns={"timestamp": "timestamp_utc", "symbol": "instrument_id"})
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], format="ISO8601", utc=True).astype("datetime64[ns, UTC]")
    for col in ("instrument_id", "frequency", "source", "data_version"):
        if col in frame:
            frame[col] = frame[col].astype("string")
    if kind == "bars":
        frame = validate_bar_frame(frame).reset_index(drop=True)
        _record_raw_coverage(frame)
        return frame
    return validate_factor_frame(frame).reset_index(drop=True)


def _evaluate_csv(config: dict[str, Any], options: dict[str, Any], *, destination: Path | None = None):
    from backtest_and_analysis.time_series import BarReturnLabeler, evaluate_bars, sha256_file
    from utils.data_store import authorize_remote_input_file
    from utils.session_calendar import SessionCalendar

    paths = {}
    continuous = config.get('continuous_futures')
    if continuous is not None:
        from utils.bars.continuous import ADJUSTMENTS
        if not isinstance(continuous, dict) or continuous.get('adjust') not in ADJUSTMENTS:
            raise ValueError(f'continuous_futures requires explicit adjust: {ADJUSTMENTS}')
        if not isinstance(continuous.get('db'), str) or not continuous['db'].strip():
            raise ValueError('continuous_futures requires an explicit db path')
        if config.get('bars_csv') is not None:
            raise ValueError('Supply continuous_futures or bars_csv, not both')
        paths['continuous_db'] = authorize_remote_input_file(continuous['db'], label='continuous_futures.db')
    for name in ('bars_csv', 'factors_csv'):
        if name == 'bars_csv' and continuous is not None:
            continue
        value = config.get(name)
        if value is None and name == 'factors_csv':
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} must be a nonempty CSV path')
        paths[name] = authorize_remote_input_file(value, label=name)
    hashes = {str(path): sha256_file(path) for path in paths.values()} if destination is not None else {}
    bars = _read_tabular_input(paths['bars_csv'], 'bars') if continuous is None else None
    factors = _read_tabular_input(paths['factors_csv'], 'factors') if 'factors_csv' in paths else None
    calendar_options = {name: config[name] for name in ('start_date', 'end_date') if name in config}
    if overrides_path := config.get('calendar_overrides_path'):
        calendar_options['overrides_path'] = authorize_remote_input_file(
            overrides_path, label='calendar_overrides_path'
        )
    for name, value in calendar_options.items():
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f'{name} must be a nonempty session date')

    def calendar(identifier: str) -> SessionCalendar:
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError('calendar must be a nonempty calendar name')
        try:
            return SessionCalendar(identifier, **calendar_options)
        except RuntimeError as exc:
            raise AnalysisPreconditionError('time_series_precondition_failed',
                f'Invalid calendar {identifier}: {exc}') from exc

    if continuous is not None:
        calendars = None  # Bound to concrete-contract metadata below.
    elif 'calendar_by_instrument' in config:
        mapping = config['calendar_by_instrument']
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError('calendar_by_instrument must be a nonempty instrument-to-calendar object')
        calendars = {identifier: calendar(name) for identifier, name in mapping.items()}
    else:
        calendars = calendar(config.get('calendar'))
    with ExitStack() as stack:
        source = None
        if continuous is not None:
            from utils.bars.continuous import ContinuousBarSource
            from backtest_and_analysis.time_series.factor_bridge import continuous_factor_input
            source = stack.enter_context(ContinuousBarSource(duckdb_path=paths['continuous_db']))
            bars = continuous_factor_input(source, continuous)
            calendars = source.get_calendars(bars)
        labeler = BarReturnLabeler(calendars,
            view=continuous.get('view', 'ETH') if continuous is not None else config.get('view', 'ETH'),
            horizons=config.get('horizons', [1, 5, 15, 60]),
            entry_offset_bars=config.get('entry_offset_bars', 1),
            bucket_strategy=(bars.attrs['continuous']['bucket_strategy'] if source else config.get('bucket_strategy')),
            boundary_policy=config.get('boundary_policy', 'same_session'), continuous_source=source)
        if destination is None:
            from backtest_and_analysis.time_series.evaluator import _prepare_bar_evaluation

            _prepare_bar_evaluation(labeler, **options)
            if factors is None and "factor_value" not in bars:
                raise ValueError("Supply factors_csv or a factor_value Bar column")
            for instrument, group in bars.groupby("instrument_id"):
                session_calendar = calendars.get(instrument) if isinstance(calendars, dict) else calendars
                if session_calendar is None:
                    raise ValueError(f"Calendar is missing for instrument {instrument}")
                for timestamp in (group.timestamp_utc.min(), group.timestamp_utc.max()):
                    session_calendar.session_at(timestamp, "ETH")
            return {"analysis_mode": options["analysis_mode"], "inputs": {key: str(path) for key, path in paths.items()},
                    "horizons": list(labeler.horizons), "view": labeler.view}, {}
        result = evaluate_bars(bars, factors, labeler, **options)
    if hashes != {str(path): sha256_file(path) for path in paths.values()}:
        raise ValueError('Input CSV changed during evaluation')
    return result, hashes


def main() -> int:
    from backtest_and_analysis.time_series.artifacts import (
        LegacyEvaluationOutputError, validate_evaluation_output_dir,
    )

    destination = Path(sys.argv[2])
    try:
        validate_evaluation_output_dir(destination)
        config = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
        payload = evaluate(config, destination)
    except Exception as exc:
        if not isinstance(exc, LegacyEvaluationOutputError):
            destination.joinpath('summary.json').unlink(missing_ok=True)
        precondition = isinstance(exc, (ValueError, TypeError, KeyError, FileNotFoundError, PermissionError))
        exit_code = getattr(exc, 'exit_code', 2 if precondition else 3)
        details = {'exception_type': type(exc).__name__, **getattr(exc, 'details', {})}
        payload = dict(ok=False, exit_code=exit_code,
            error=dict(code=getattr(exc, 'code', 'time_series_precondition_failed' if precondition
                                    else 'time_series_execution_failed'), message=str(exc),
                       details=details))
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    return payload['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
