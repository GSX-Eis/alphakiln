"""Backend execution dispatch, snapshot bar validation, and import parameter assembly for `backtest`."""
from __future__ import annotations

import contextlib, hashlib, io, json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np, pandas as pd

from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import write_execution_record_artifact
from factor_synthesis.vectorbt_adapter.futures_execution import FuturesExecutionConfig, execute_portfolio_simulation
from factor_synthesis.vectorbt_adapter.slot_provider import sanitize_execution_prices
from targets._contracts.manifest import DeployArtifactManifest
from tools.agent_harness import runner
from tools.agent_harness.handlers import _backtest_config as _bt_cfg, _backtest_diagnostics as _bt_diag
from tools.backtest_backends.crypto_perp_native import CryptoPerpConfig, CryptoPerpStrategy, run_crypto_perp_backtest
from tools.backtest_backends.env import sha256_file
from tools.backtest_backends.importer import ContractSpecRecord, ImportVerificationOptions, VerificationPolicy
from tools.backtest_backends.launcher import (
    EXIT_CONFIG_ERROR, JOB_DIRNAME, RECORD_DIRNAME, RUN_META_FILENAME, FailureReason,
    _sha256_canonical_json, _try_reuse, compute_adapter_run_key, compute_run_key, launch_backend,
)
from tools.backtest_backends.snapshot import SNAPSHOT_ROLE_PIT_EVENTS, BacktestSnapshotResult
from tools.backtest_backends.strategy_loader import load_strategy_class, load_strategy_params
from utils.contracts import execution_rules
from utils.contracts.execution_record import (
    RECORD_METADATA_FILENAME, TABLE_SCHEMAS, BackendId, ExecutionRecordError,
)
from utils.local_outputs import reserve_output_directory
from utils.protected_paths import safe_cleanup_owned_dir, write_bytes_anchored
from utils.session_calendar import calendar_annual_sessions
from utils.slots.contracts import InstrumentSpec
from utils.time_axis import BarSchedule, Frequency

_OWNED_RECORD_FILENAMES: frozenset[str] = frozenset(
    {RECORD_METADATA_FILENAME, *(f"{name}.parquet" for name in TABLE_SCHEMAS)}
)
_RulesTuple = tuple[Path | None, bytes | None, str | None, execution_rules.ExecutionRuleSet | None]


@dataclass(frozen=True)
class _BacktestExecPlan:
    backend_id: BackendId
    cache_root: Path
    cfg_bt: Mapping[str, Any]
    run_spec: dict[str, Any]
    sig_manifest: DeployArtifactManifest
    sig_df: pd.DataFrame
    pack_dir: Path
    signal_sha: str
    sig_instruments: Sequence[str]
    snap: BacktestSnapshotResult
    resolved_slot: Any
    contract_specs: Mapping[str, ContractSpecRecord]
    futures_cfg: FuturesExecutionConfig
    execution_price_field: str
    explicit_margin_rate: bool
    params: _bt_cfg._NumericBacktestParams
    parsed_venue_capitals: dict[str, float] | None
    explicit_ruleset: execution_rules.ExecutionRuleSet | None
    explicit_rules_sha: str | None
    nautilus_rules: _RulesTuple
    resolved_strategy: Any
    cfg_allowed_strategy_roots: Any
    protected: Sequence[Path]


@dataclass(frozen=True)
class _BackendExecOutcome:
    ok: bool
    record_dir: Path | None = None
    run_key: str | None = None
    reused: bool = False
    backend_version: str | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    cp_cfg: CryptoPerpConfig | None = None
    ext_exec_dir: Path | None = None
    rules_file: Path | None = None
    nautilus_rules_bytes: bytes | None = None
    nautilus_rules_sha: str | None = None
    error_reason: str | None = None
    error_exit_code: int | None = None
    error_message: str | None = None
    error_metrics: dict[str, Any] | None = None


class _SnapshotBarFeed:
    def __init__(self, bars_df: pd.DataFrame, *, view: str, bucket_strategy: str, provider_kind: str) -> None:
        self._bars, self.view, self.bucket_strategy, self.provider_kind = bars_df, view, bucket_strategy, provider_kind

    def read_execution_bars(self, instruments: Sequence[str], frequency: Any, *, start_utc: Any, end_utc: Any) -> pd.DataFrame:
        del frequency, start_utc, end_utc
        inst_set = {str(i).strip() for i in instruments}
        return self._bars.loc[self._bars["instrument_id"].isin(inst_set)].copy()


class _SnapshotUniverse:
    def __init__(self, specs: Mapping[str, ContractSpecRecord], *, asset_class: str, currency: str) -> None:
        self._specs, self._asset_class, self._currency = specs, asset_class, currency

    def resolve_active_contract(self, instrument_id: str, as_of_utc: Any, session_date: str | None = None) -> str:
        del as_of_utc, session_date
        return str(instrument_id)

    def instrument_spec(self, contract_id: str) -> InstrumentSpec:
        rec = self._specs.get(contract_id)
        mult = float(rec.multiplier) if (rec is not None and rec.multiplier is not None) else 1.0
        exp = date.fromisoformat(rec.expiry_date) if (rec is not None and rec.expiry_date) else None
        qty_step = float(rec.qty_step) if (rec is not None and rec.qty_step is not None) else (float(rec.lot_size) if (rec is not None and rec.lot_size is not None) else 1.0)
        min_qty = float(rec.min_qty) if (rec is not None and rec.min_qty is not None) else None
        min_notional = float(rec.min_notional) if (rec is not None and rec.min_notional is not None) else 0.0
        default_kind = "dated_futures" if self._asset_class == "futures" else "spot"
        inst_kind = rec.instrument_kind if (rec is not None and rec.instrument_kind) else default_kind
        return InstrumentSpec(
            contract_id, self._asset_class, self._currency,
            qty_step=qty_step, contract_multiplier=mult, expiry_date=exp, min_qty=min_qty, min_notional=min_notional,
            instrument_kind=inst_kind, venue=rec.venue if rec is not None else None,  # type: ignore[arg-type]
            settlement_currency=rec.settlement_currency if rec is not None else None,
            pnl_model=(rec.pnl_model if (rec is not None and rec.pnl_model) else "linear"),  # type: ignore[arg-type]
            product_root=rec.product_root if rec is not None else None,
        )


def _load_snapshot_bars_and_validate_signals(
    snap: BacktestSnapshotResult, sig_df: pd.DataFrame, slot: Any, frequency: str, *, allow_missing_bars: bool = False,
) -> tuple[pd.DataFrame, list[str], dict[tuple[str, int, str], pd.Timestamp]]:
    """Load snapshot bars and verify every signal timestamp equals a bar start in its session."""
    cal, freq_obj = slot.calendar, Frequency.parse(frequency)
    view = str(snap.manifest.pit_metadata.get("view") or getattr(getattr(slot, "bar_feed", None), "view", "ETH"))
    bucket_strategy = snap.manifest.pit_metadata.get("bucket_strategy")
    if not isinstance(bucket_strategy, str):
        raise ValueError("Snapshot pit_metadata is missing bucket_strategy")
    sched = BarSchedule(cal, freq_obj, view=view, bucket_strategy=bucket_strategy)
    sessions = [s.strftime("%Y-%m-%d") for s in cal.sessions(snap.date_window["start"], snap.date_window["label_end"])]
    grid_meta = {
        int(pd.Timestamp(s_ts).tz_convert("UTC").value): s_str
        for s_str in sessions for grid in (sched.for_session(s_str),) for s_ts in grid["start_utc"]
    }
    frames = [
        df
        for info in snap.manifest.tables.values() if isinstance(info, Mapping) and isinstance(info.get("relpath"), str)
        for df in (pd.read_parquet(snap.snapshot_dir / info["relpath"]),) if {"instrument_id", "timestamp_utc", "close"}.issubset(df.columns)
    ]
    cols = ["instrument_id", "timestamp_utc", "open", "high", "low", "close", "volume"]
    bars_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    raw_ts = pd.to_datetime(bars_df["timestamp_utc"], utc=True)
    inst_series = bars_df["instrument_id"].astype(str).str.strip()
    bar_sids: list[str] = []
    exact_bars: dict[tuple[str, int, str], pd.Timestamp] = {}
    for inst, ts in zip(inst_series, raw_ts):
        ts_utc = pd.Timestamp(ts)
        start_ns = int(ts_utc.value)
        if (s_str := grid_meta.get(start_ns)) is None:
            raise ValueError(f"Snapshot bar {ts_utc} for {inst} is outside the declared calendar bar schedule")
        bar_sids.append(s_str)
        exact_bars[(inst, start_ns, s_str)] = ts_utc

    sig_ts_col = pd.to_datetime(sig_df["timestamp_utc"], utc=True)
    for idx, row in enumerate(sig_df.to_dict(orient="records")):
        inst, s_str, ts_val = str(row["instrument_id"]).strip(), str(row["session_id"]).strip(), pd.Timestamp(sig_ts_col.iloc[idx])
        ok = (not pd.isna(ts_val) and grid_meta.get(int(ts_val.value)) == s_str) if allow_missing_bars else (not pd.isna(ts_val) and (inst, int(ts_val.value), s_str) in exact_bars)
        if not ok:
            raise ValueError(
                f"Signal timestamp {ts_val.isoformat() if pd.notna(ts_val) else row.get('timestamp_utc')!r} "
                f"for {inst} (session {s_str}) does not match any {'declared calendar' if allow_missing_bars else 'snapshot'} bar start"
            )
    return bars_df.assign(instrument_id=inst_series, timestamp_utc=raw_ts), bar_sids, exact_bars


def _execute_vectorbt_native(
    *, exec_dir: Path, run_key: str, sig_manifest: DeployArtifactManifest, sig_df: pd.DataFrame, signal_sha: str,
    snap: BacktestSnapshotResult, slot: Any, contract_specs: Mapping[str, ContractSpecRecord],
    futures_config: FuturesExecutionConfig, initial_capital: float, fee_rate: float, slippage_rate: float,
    backend_config_sha256: str, bars_df: pd.DataFrame, bar_sids: Sequence[str],
    exact_bars: Mapping[tuple[str, int, str], pd.Timestamp], protected: Sequence[Path] = (),
) -> Path:
    """Execute v2 signal pack via ``execute_portfolio_simulation`` and write ``execution_record.v2``."""
    cal, freq_obj = slot.calendar, Frequency.parse(sig_manifest.frequency)
    view = str(snap.manifest.pit_metadata.get("view") or getattr(getattr(slot, "bar_feed", None), "view", "ETH"))
    bucket_strategy = snap.manifest.pit_metadata["bucket_strategy"]
    raw_ts, inst_series = bars_df["timestamp_utc"], bars_df["instrument_id"]

    is_daily = freq_obj.kind == "session"
    panel_idx_vals = [pd.Timestamp(s) for s in bar_sids] if is_daily else raw_ts
    bars_df = bars_df.assign(
        instrument_id=inst_series, concrete_instrument_id=inst_series,
        timestamp_utc=raw_ts, session_id=list(bar_sids), _panel_idx=panel_idx_vals,
    )
    session_open_utc = {s: ts for s, ts in zip(bar_sids, raw_ts)} if is_daily else None
    bar_groups = bars_df.groupby(["_panel_idx", "instrument_id"], sort=True, observed=True)
    has_bar = bar_groups.size().unstack(fill_value=0).gt(0)
    close_panel = bar_groups["close"].last().unstack().astype(float)
    open_panel = (
        bar_groups["open"].last().unstack().astype(float)
        if "open" in bars_df.columns
        else pd.DataFrame(np.nan, index=has_bar.index, columns=has_bar.columns, dtype=float)
    )
    target_df = pd.DataFrame(np.nan, index=has_bar.index, columns=has_bar.columns, dtype=float)
    bar_signals: dict[pd.Timestamp, dict[str, tuple[float, str | None, str | None]]] = {}
    sig_ts_col = pd.to_datetime(sig_df["timestamp_utc"], utc=True)
    for idx, row in enumerate(sig_df.to_dict(orient="records")):
        inst, s_str = str(row["instrument_id"]).strip(), str(row["session_id"]).strip()
        matched_ts = exact_bars[(inst, int(pd.Timestamp(sig_ts_col.iloc[idx]).value), s_str)]
        panel_key = pd.Timestamp(s_str) if is_daily else matched_ts
        leg = str(row["leg_id"]) if row.get("leg_id") is not None and not pd.isna(row.get("leg_id")) else None
        sg = str(row["spread_group_id"]) if row.get("spread_group_id") is not None and not pd.isna(row.get("spread_group_id")) else None
        bar_signals.setdefault(panel_key, {})[inst] = (float(row["target_weight"]), leg, sg)
    for bar_ts, sigs in bar_signals.items():
        observed = has_bar.loc[bar_ts]
        for col in observed.index[observed]:
            target_df.at[bar_ts, col] = sigs[col][0] if col in sigs else 0.0

    is_futures = _bt_cfg._is_futures_slot(slot)
    execution_mode = "futures_contract" if is_futures else "nominal_weight"
    effective_cfg = replace(futures_config, execution_mode=execution_mode)
    prof = getattr(slot, "market_db_profile", None)
    kind, ccy = ("futures" if is_futures else "equity"), str(getattr(prof, "currency", None) or "CNY")
    slot_micro = getattr(slot, "microstructure", None)
    if slot_micro is None or not hasattr(slot_micro, "tradability_mask"):
        slot_micro = SimpleNamespace(tradability_mask=lambda grid, instrument_id=None: pd.Series(True, index=grid.index, dtype=bool))
    snap_slot = SimpleNamespace(
        slot_id=getattr(slot, "slot_id", "vectorbt_native"), slot_config_hash=getattr(slot, "slot_config_hash", ""),
        adjustment_policy=getattr(slot, "adjustment_policy", "none"), calendar=cal, market_db_profile=prof,
        bar_feed=_SnapshotBarFeed(bars_df, view=view, bucket_strategy=bucket_strategy, provider_kind=kind),
        universe=_SnapshotUniverse(contract_specs, asset_class=kind, currency=ccy), microstructure=slot_micro,
    )
    year_freq = f"{int(round(calendar_annual_sessions(cal)))}D"
    pf, _ = execute_portfolio_simulation(
        execution_mode=execution_mode, futures_config=effective_cfg,
        target_weights=target_df if execution_mode == "futures_contract" else (target_df * float(initial_capital)),
        price_aligned=close_panel, open_aligned=open_panel, use_open=True, slot=snap_slot,
        frequency=sig_manifest.frequency, init_cash=initial_capital, buy_cost_rate=fee_rate,
        sell_cost_rate=fee_rate, slippage=slippage_rate, allow_short=True,
        vbt_freq="1D" if freq_obj.kind == "session" else sig_manifest.frequency, year_freq=year_freq,
        last_order_fees=None, portfolio_audit_enabled=False, sanitize_prices_fn=sanitize_execution_prices,
    )
    orders_df = pf.orders.records_readable.copy()
    missing_marks = ~np.isfinite(close_panel) | close_panel.le(0)
    if missing_marks.to_numpy().any():
        holdings = pf.lots_history if is_futures else pf.assets()
        unmarked = missing_marks & holdings.ne(0)
        if not orders_df.empty:
            session_by_bar = dict(zip(panel_idx_vals, bar_sids))
            last_bars = bars_df.groupby(["session_id", "instrument_id"], observed=True)["_panel_idx"].max()
            for ts, col in zip(orders_df["Timestamp"], orders_df["Column"]):
                last_bar = last_bars.at[(session_by_bar[ts], col)]
                if missing_marks.at[last_bar, col]:
                    unmarked.at[last_bar, col] = True
        invalid = unmarked.to_numpy()
        if invalid.any():
            i, j = np.unravel_index(invalid.argmax(), invalid.shape)
            bar_ts, inst = unmarked.index[i], unmarked.columns[j]
            session = str(bar_ts.date()) if is_daily else None
            physical_ts = session_open_utc[session] if session_open_utc is not None else bar_ts
            label = f"{physical_ts.isoformat()} (session {session})" if is_daily else physical_ts.isoformat()
            raise ExecutionRecordError(f"Missing close for {inst} at bar {label}")
    if not orders_df.empty:
        sig_pairs = [bar_signals.get(pd.Timestamp(t), {}).get(c, (0.0, None, None)) for t, c in zip(orders_df["Timestamp"], orders_df["Column"].astype(str))]
        orders_df = orders_df.assign(**{"Leg Id": [p[1] for p in sig_pairs], "Spread Group Id": [p[2] for p in sig_pairs]})
    vbt_runner = SimpleNamespace(
        slot=snap_slot, frequency=sig_manifest.frequency, init_cash=initial_capital, slippage=slippage_rate,
        buy_cost_rate=fee_rate, sell_cost_rate=fee_rate, allow_short=True, execution_mode=execution_mode,
        futures_config=effective_cfg, effective_entry_price_field="open", return_series_trial_id="vbt",
    )
    prov = {
        "bundle_hash": sig_manifest.bundle_hash, "signal_file_sha256": signal_sha,
        "snapshot_manifest_sha256": snap.manifest_sha256, "backend_config_sha256": backend_config_sha256,
    }
    rec_out = exec_dir / RECORD_DIRNAME
    if rec_out.exists() or rec_out.is_symlink():
        safe_cleanup_owned_dir(rec_out, controlled_root=exec_dir, protected=protected, allowed_filenames=_OWNED_RECORD_FILENAMES, label="record_dir")
    written, _ = write_execution_record_artifact(
        vbt_runner, pf, orders_frame=orders_df, provenance_overrides=prov,
        output_record_dir=rec_out, fill_timestamp_lookup=session_open_utc,
    )
    if written is None:
        raise ExecutionRecordError("vectorbt_native failed to write execution_record.v2")
    rec_meta_raw = json.loads((Path(written) / RECORD_METADATA_FILENAME).read_text(encoding="utf-8"))
    run_meta_payload: dict[str, Any] = {
        "backend_id": BackendId.VECTORBT_NATIVE.value, "run_key": run_key, "record_dir": RECORD_DIRNAME, "calendar_id": cal.calendar_id,
    }
    if rec_meta_raw.get("periods_per_year") is not None:
        run_meta_payload["periods_per_year"] = rec_meta_raw["periods_per_year"]
    if isinstance(pf_diag := getattr(pf, "diagnostics", None), Mapping):
        diag_path = exec_dir / _bt_diag._NAUTILUS_DIAGNOSTICS_FILENAME
        if diag_path.is_symlink():
            raise ExecutionRecordError(f"Refusing to write symlinked diagnostics path: {diag_path}")
        _bt_diag._write_json_anchored(
            diag_path,
            {k: int(pf_diag.get(k, 0)) for k in ("min_notional_rejected_events", "lot_floored_to_zero_events", "margin_clipped_events", "liquidation_count", "blocked_order_count")},
            protected=protected, label="diagnostics.json", must_be_under=exec_dir,
        )
    _bt_diag._write_json_anchored(exec_dir / RUN_META_FILENAME, run_meta_payload, protected=protected, label=RUN_META_FILENAME, must_be_under=exec_dir)
    return Path(written)


def _run_vectorbt_native_backend(
    plan: _BacktestExecPlan, *, bars_df: pd.DataFrame, bar_sids: Sequence[str], exact_bars: Mapping[tuple[str, int, str], pd.Timestamp],
) -> _BackendExecOutcome:
    config_sha = _sha256_canonical_json(plan.run_spec)
    run_key = compute_run_key(
        bundle_hash=plan.sig_manifest.bundle_hash, snapshot_manifest_sha256=plan.snap.manifest_sha256,
        run_spec=plan.run_spec, lockfile_sha256=hashlib.sha256(b"vectorbt_native").hexdigest(), runner_source_sha256=sha256_file(Path(__file__)),
    )
    exec_dir = _bt_cfg._validate_output_path(plan.cache_root / plan.backend_id.value / run_key, label="backend_execution_dir", protected=plan.protected, must_be_under=plan.cache_root)
    with reserve_output_directory(exec_dir, overwrite=True):
        if (exec_dir / RECORD_DIRNAME).is_symlink() or (exec_dir / RUN_META_FILENAME).is_symlink():
            raise ExecutionRecordError(f"Refusing to touch symlinked execution path under {exec_dir}")
        cached = _try_reuse(
            exec_dir, backend_id=plan.backend_id, run_key=run_key, bundle_hash=plan.sig_manifest.bundle_hash,
            snapshot_manifest_sha256=plan.snap.manifest_sha256, backend_config_sha256=config_sha,
        )
        if cached is not None and _bt_cfg._is_futures_slot(plan.resolved_slot):
            diag_p = exec_dir / _bt_diag._NAUTILUS_DIAGNOSTICS_FILENAME
            if diag_p.is_symlink() or not diag_p.is_file():
                cached = None
        if cached is not None:
            record_dir, reused = cached[0], True
        else:
            record_dir = _execute_vectorbt_native(
                exec_dir=exec_dir, run_key=run_key, sig_manifest=plan.sig_manifest, sig_df=plan.sig_df, signal_sha=plan.signal_sha,
                snap=plan.snap, slot=plan.resolved_slot, contract_specs=plan.contract_specs, futures_config=plan.futures_cfg,
                initial_capital=plan.params.initial_capital, fee_rate=plan.params.fee_rate, slippage_rate=plan.params.slippage_rate,
                backend_config_sha256=config_sha, bars_df=bars_df, bar_sids=bar_sids, exact_bars=exact_bars, protected=plan.protected,
            )
            reused = False
    return _BackendExecOutcome(ok=True, record_dir=record_dir, run_key=run_key, reused=reused)


def _run_crypto_perp_backend(
    plan: _BacktestExecPlan, *, adapter: Any, sensitive_strategy_items: Sequence[str | Path | None],
) -> _BackendExecOutcome:
    if plan.explicit_ruleset is not None:
        _bt_cfg._validate_crypto_perp_margins(
            plan.futures_cfg, plan.explicit_ruleset, sorted(set(plan.sig_instruments) | set(plan.snap.instruments)),
            slot=plan.resolved_slot, explicit_margin_rate=plan.explicit_margin_rate, contract_specs=plan.contract_specs,
        )
    cp_cfg = CryptoPerpConfig(
        # Shared futures default to raise, while perpetual signals hold through missing bars.
        missing_execution_bar_policy=(
            plan.futures_cfg.missing_execution_bar_policy
            if _bt_cfg._has_explicit_futures_field(plan.cfg_bt, "missing_execution_bar_policy") else "hold"
        ),
        initial_capital=plan.params.initial_capital, margin_mode=str(plan.cfg_bt.get("margin_mode", "isolated")),  # type: ignore[arg-type]
        leverage=plan.futures_cfg.leverage, target_weight_basis=plan.futures_cfg.target_weight_basis,  # type: ignore[arg-type]
        fee_rate=plan.params.fee_rate, slippage_rate=plan.params.slippage_rate,
        liquidation_fee_rate=_bt_cfg._parse_backtest_number("liquidation_fee_rate", plan.cfg_bt.get("liquidation_fee_rate", 0.005)),
        l2_insufficient_depth_policy=str(plan.cfg_bt.get("l2_insufficient_depth_policy", "partial")),  # type: ignore[arg-type]
        l2_reference_price=plan.params.l2_reference_price, slippage_overrides=plan.params.slippage_overrides,  # type: ignore[arg-type]
        venue_capitals=plan.parsed_venue_capitals,
        default_margin_rate=plan.futures_cfg.margin_rate if plan.explicit_margin_rate else 0.1,
        default_maintenance_margin_rate=plan.futures_cfg.maintenance_margin_rate if plan.futures_cfg.maintenance_margin_rate is not None else 0.05,
    )
    plan.run_spec.update({**asdict(cp_cfg), "rules_sha256": plan.explicit_rules_sha})
    if plan.resolved_strategy is not None:
        plan.run_spec["strategy_ref"] = plan.resolved_strategy.strategy_ref
        plan.run_spec["strategy_source_sha256"] = plan.resolved_strategy.source_sha256
        if plan.resolved_strategy.params_sha256 is not None:
            plan.run_spec["strategy_params_sha256"] = plan.resolved_strategy.params_sha256
        pit_shas = sorted(str(info["sha256"]) for info in plan.snap.manifest.tables.values() if isinstance(info, Mapping) and info.get("role") == SNAPSHOT_ROLE_PIT_EVENTS and info.get("sha256"))
        if pit_shas:
            plan.run_spec["pit_events_sha256"] = pit_shas[0]
    config_sha = _sha256_canonical_json(plan.run_spec)
    run_key = compute_adapter_run_key(
        adapter, bundle_hash=plan.sig_manifest.bundle_hash, snapshot_manifest_sha256=plan.snap.manifest_sha256,
        run_spec=plan.run_spec, lockfile_sha256=hashlib.sha256(b"crypto_perp_native").hexdigest(),
    )
    exec_dir = _bt_cfg._validate_output_path(plan.cache_root / plan.backend_id.value / run_key, label="backend_execution_dir", protected=plan.protected, must_be_under=plan.cache_root)
    stdout_tail, stderr_tail = "", ""
    with reserve_output_directory(exec_dir, overwrite=True):
        diag_p = exec_dir / _bt_diag._NAUTILUS_DIAGNOSTICS_FILENAME
        if (exec_dir / RECORD_DIRNAME).is_symlink() or (exec_dir / RUN_META_FILENAME).is_symlink() or diag_p.is_symlink():
            raise ExecutionRecordError(f"Refusing to touch symlinked execution path under {exec_dir}")
        cached = _try_reuse(
            exec_dir, backend_id=plan.backend_id, run_key=run_key, bundle_hash=plan.sig_manifest.bundle_hash,
            snapshot_manifest_sha256=plan.snap.manifest_sha256, backend_config_sha256=config_sha,
            strategy_source_sha256=plan.resolved_strategy.source_sha256 if plan.resolved_strategy is not None else None,
            strategy_params_sha256=plan.resolved_strategy.params_sha256 if plan.resolved_strategy is not None else None,
        )
        if cached is not None and not diag_p.is_file():
            cached = None
        if cached is not None:
            record_dir, reused, launched_ver = cached[0], True, cached[1].backend_version
        else:
            rec_out = exec_dir / RECORD_DIRNAME
            if rec_out.exists() or rec_out.is_symlink():
                safe_cleanup_owned_dir(rec_out, controlled_root=exec_dir, protected=plan.protected, allowed_filenames=_OWNED_RECORD_FILENAMES, label="record_dir")
            strat_inst: CryptoPerpStrategy | None = None
            strat_out, strat_err = io.StringIO(), io.StringIO()
            try:
                with contextlib.ExitStack() as stack:
                    if plan.resolved_strategy is not None:
                        stack.enter_context(contextlib.redirect_stdout(strat_out))
                        stack.enter_context(contextlib.redirect_stderr(strat_err))
                        strat_cls = load_strategy_class(plan.resolved_strategy, expected_sha256=plan.resolved_strategy.source_sha256, base_class=CryptoPerpStrategy)
                        strat_params = load_strategy_params(plan.resolved_strategy, expected_sha256=plan.resolved_strategy.params_sha256)
                        strat_inst = _bt_cfg._instantiate_crypto_perp_strategy(strat_cls, strat_params)
                    cp_res = run_crypto_perp_backtest(
                        record_dir=rec_out, snapshot_dir=plan.snap, signal_pack=plan.pack_dir, slot=plan.resolved_slot,
                        contract_specs=plan.contract_specs, rules=plan.explicit_ruleset, config=cp_cfg,
                        bundle_hash=plan.sig_manifest.bundle_hash, signal_file_sha256=plan.signal_sha,
                        snapshot_manifest_sha256=plan.snap.manifest_sha256, backend_config_sha256=config_sha, diagnostics_path=diag_p,
                        strategy=strat_inst,
                        strategy_source_sha256=plan.resolved_strategy.source_sha256 if plan.resolved_strategy is not None else None,
                        strategy_params_sha256=plan.resolved_strategy.params_sha256 if plan.resolved_strategy is not None else None,
                    )
            finally:
                if plan.resolved_strategy is not None:
                    if plan.resolved_strategy.is_external:
                        stdout_tail, stderr_tail = "", ""
                    else:
                        sens_tokens = _bt_cfg._collect_sensitive_strategy_tokens(sensitive_strategy_items)
                        stdout_tail = _bt_cfg._redact_sensitive_text(runner._tail(strat_out.getvalue()), sens_tokens)
                        stderr_tail = _bt_cfg._redact_sensitive_text(runner._tail(strat_err.getvalue()), sens_tokens)
            _bt_diag._write_json_anchored(
                exec_dir / RUN_META_FILENAME,
                {"backend_id": plan.backend_id.value, "run_key": run_key, "record_dir": RECORD_DIRNAME, "calendar_id": plan.resolved_slot.calendar.calendar_id, "periods_per_year": float(calendar_annual_sessions(plan.resolved_slot.calendar))},
                protected=plan.protected, label=RUN_META_FILENAME, must_be_under=exec_dir,
            )
            record_dir, reused, launched_ver = cp_res.record_dir, False, cp_res.backend_version
    return _BackendExecOutcome(ok=True, record_dir=record_dir, run_key=run_key, reused=reused, backend_version=launched_ver, stdout_tail=stdout_tail, stderr_tail=stderr_tail, cp_cfg=cp_cfg)


def _run_external_backend(
    plan: _BacktestExecPlan, *, adapter: Any, env_chk: Any, env_root: Any, timeout_sec: float,
    on_rules_file: Callable[[Path], tuple[Path, ...]],
) -> _BackendExecOutcome:
    protected = plan.protected
    nautilus_rules_file, nautilus_rules_bytes, nautilus_rules_sha, _ = plan.nautilus_rules
    plan.run_spec.update({
        "lot_rounding": plan.futures_cfg.lot_rounding, "leverage": plan.futures_cfg.leverage,
        "target_weight_basis": plan.futures_cfg.target_weight_basis, "slippage_rate": plan.params.slippage_rate,
        "insufficient_margin_policy": plan.futures_cfg.insufficient_margin_policy,
        "liquidation_policy": plan.futures_cfg.liquidation_policy,
        "missing_execution_bar_policy": plan.futures_cfg.missing_execution_bar_policy,
        "roll_close_fallback_policy": plan.futures_cfg.roll_close_fallback_policy,
    })
    if plan.parsed_venue_capitals is not None:
        plan.run_spec["venue_capitals"] = dict(plan.parsed_venue_capitals)
    if (init_pc := plan.cfg_bt.get("initial_prev_close")) is not None:
        plan.run_spec["initial_prev_close"] = _bt_cfg._parse_initial_prev_close(init_pc)
    if nautilus_rules_file is None or nautilus_rules_bytes is None or nautilus_rules_sha is None:
        nautilus_rules_file = _bt_cfg._resolve_nautilus_rules_file(plan.cfg_bt)
        protected = on_rules_file(nautilus_rules_file)
        nautilus_rules_bytes = nautilus_rules_file.read_bytes()
        nautilus_rules_sha = hashlib.sha256(nautilus_rules_bytes).hexdigest()
    rules_file = nautilus_rules_file
    plan.run_spec["rules_sha256"] = nautilus_rules_sha
    ext_inputs: dict[str, Any] = {
        "signal_pack": plan.pack_dir, "snapshot_dir": plan.snap.snapshot_dir, "snapshot_manifest": plan.snap.manifest_path,
        "slot": plan.resolved_slot, "contract_specs": plan.contract_specs, "rules_file": rules_file,
    }
    if plan.resolved_strategy is not None:
        plan.run_spec["strategy_ref"] = plan.resolved_strategy.strategy_ref
        plan.run_spec["strategy_source_sha256"] = plan.resolved_strategy.source_sha256
        ext_inputs["strategy_ref"] = (
            f"{plan.resolved_strategy.source_path}:{plan.resolved_strategy.class_name}"
            if plan.resolved_strategy.is_external else plan.resolved_strategy.strategy_ref
        )
        if plan.cfg_allowed_strategy_roots is not None:
            ext_inputs["allowed_strategy_roots"] = plan.cfg_allowed_strategy_roots
        if plan.resolved_strategy.params_path is not None and plan.resolved_strategy.params_sha256 is not None:
            plan.run_spec["strategy_params_sha256"] = plan.resolved_strategy.params_sha256
            ext_inputs["strategy_params"] = plan.resolved_strategy.params_path
    lock_sha = getattr(env_chk, "lockfile_sha256", None) or hashlib.sha256(plan.backend_id.value.encode()).hexdigest()
    ext_key = (
        compute_adapter_run_key(adapter, bundle_hash=plan.sig_manifest.bundle_hash, snapshot_manifest_sha256=plan.snap.manifest_sha256, run_spec=plan.run_spec, lockfile_sha256=lock_sha)
        if (hasattr(adapter, "runner_source_paths") or hasattr(adapter, "runner_source_path"))
        else compute_run_key(bundle_hash=plan.sig_manifest.bundle_hash, snapshot_manifest_sha256=plan.snap.manifest_sha256, run_spec=plan.run_spec, lockfile_sha256=lock_sha, runner_source_sha256=lock_sha)
    )
    ext_exec_dir = _bt_cfg._validate_output_path(plan.cache_root / plan.backend_id.value / ext_key, label="backend_execution_dir", protected=protected, must_be_under=plan.cache_root)
    launch_res = launch_backend(
        adapter, execution_dir=ext_exec_dir, bundle_hash=plan.sig_manifest.bundle_hash,
        snapshot_manifest_sha256=plan.snap.manifest_sha256, run_spec=plan.run_spec,
        inputs=ext_inputs, timeout_sec=timeout_sec, env_root=env_root, protected=protected,
    )
    ext_strategy_active = plan.resolved_strategy is not None and plan.resolved_strategy.is_external
    if ext_strategy_active:
        if (launch_res.stdout or launch_res.stderr) and ext_exec_dir.is_dir():
            diag_blob = f"=== STDOUT ===\n{launch_res.stdout}\n=== STDERR ===\n{launch_res.stderr}\n".encode("utf-8", errors="replace")
            try:
                write_bytes_anchored(ext_exec_dir / JOB_DIRNAME / "external_strategy_stdio.log", diag_blob, protected=protected, label="external_strategy_stdio", must_be_under=ext_exec_dir)
            except ValueError:
                pass
        stdout_tail, stderr_tail = "", ""
    else:
        stdout_tail, stderr_tail = runner._tail(launch_res.stdout), runner._tail(launch_res.stderr)
    if not launch_res.ok or launch_res.record_dir is None:
        reason = launch_res.failure_reason.value if launch_res.failure_reason else FailureReason.BACKEND_FAILED.value
        exit_code = runner.EXIT_PRECONDITION if launch_res.exit_code == EXIT_CONFIG_ERROR else runner.EXIT_EXECUTION
        if ext_strategy_active:
            err_msg = f"{launch_res.error or reason} (external strategy diagnostics redacted; inspect local job/runner.log)"
        else:
            err_msg = launch_res.error or reason
            err_lines = [ln.strip() for ln in (launch_res.stderr or "").splitlines() if ln.strip() and ln.strip() != "\x1b[0m"]
            last_err = next((ln for ln in reversed(err_lines) if "runner runtime error:" in ln or "runner config error:" in ln), err_lines[-1] if err_lines else "")
            if last_err:
                err_msg = f"{err_msg}: {last_err}"
        return _BackendExecOutcome(
            ok=False, stdout_tail=stdout_tail, stderr_tail=stderr_tail, error_reason=reason, error_exit_code=exit_code,
            error_message=err_msg, error_metrics={"repair_command": launch_res.repair_command, "run_key": launch_res.run_key},
        )
    record_dir, run_key, reused = launch_res.record_dir, launch_res.run_key, launch_res.reused
    launched_ver = launch_res.metadata.backend_version if launch_res.metadata else None
    ext_meta_path = record_dir.parent / RUN_META_FILENAME
    if not ext_meta_path.is_symlink() and ext_meta_path.is_file():
        ext_meta = json.loads(ext_meta_path.read_text(encoding="utf-8"))
        if isinstance(ext_meta, dict) and (ext_meta.get("periods_per_year") is None or ext_meta.get("calendar_id") is None):
            if ext_meta.get("calendar_id") is None:
                ext_meta["calendar_id"] = plan.resolved_slot.calendar.calendar_id
            if ext_meta.get("periods_per_year") is None:
                ext_meta["periods_per_year"] = float(calendar_annual_sessions(plan.resolved_slot.calendar))
            _bt_diag._write_json_anchored(ext_meta_path, ext_meta, protected=protected, label=RUN_META_FILENAME, must_be_under=record_dir.parent)
    return _BackendExecOutcome(
        ok=True, record_dir=record_dir, run_key=run_key, reused=reused, backend_version=launched_ver,
        stdout_tail=stdout_tail, stderr_tail=stderr_tail, ext_exec_dir=ext_exec_dir,
        rules_file=rules_file, nautilus_rules_bytes=nautilus_rules_bytes, nautilus_rules_sha=nautilus_rules_sha,
    )


def _resolve_import_params(plan: _BacktestExecPlan, outcome: _BackendExecOutcome) -> tuple[ImportVerificationOptions | None, str | None]:
    backend_id, resolved_slot, contract_specs, futures_cfg = plan.backend_id, plan.resolved_slot, plan.contract_specs, plan.futures_cfg
    use_futures_unit = backend_id == BackendId.NAUTILUS or _bt_cfg._is_futures_slot(resolved_slot)
    all_import_cids = sorted(set(plan.sig_instruments) | set(plan.snap.instruments))
    import_margin_rates: dict[str, float] | None = None
    import_product_roots: dict[str, str] | None = None
    import_mmr: dict[str, float] | None = None
    import_fill_model, import_val_src, import_margin_mode = "bar", "bar_close", "cross"
    import_venue_map: dict[str, str] | None = None
    import_venue_caps: Mapping[str, float] | None = None
    import_slippage_rate: float | None = None
    import_slippage_overrides: Mapping[str, Any] | None = None
    import_l2_reference_price: str = plan.params.l2_reference_price
    import_carry_kind: str | None = None
    import_fund_hours: Sequence[int] | None = None

    if backend_id == BackendId.CRYPTO_PERP_NATIVE:
        assert outcome.cp_cfg is not None
        cp_cfg = outcome.cp_cfg
        use_futures_unit, import_val_src, import_margin_mode = True, "mark_price", cp_cfg.margin_mode
        if plan.explicit_ruleset is not None:
            import_fill_model = plan.explicit_ruleset.fill_model.kind
            import_carry_kind = plan.explicit_ruleset.carry_model.kind
            import_fund_hours = plan.explicit_ruleset.carry_model.settlement_hours if import_carry_kind == "funding_rate" else None
            res_r = {cid: plan.explicit_ruleset.resolve(cid, slot=resolved_slot, instrument_kind="linear_perp", product_root=contract_specs[cid].product_root if cid in contract_specs else None) for cid in all_import_cids}
            import_margin_rates = {cid: float(r.margin_rate) for cid, r in res_r.items()}
            import_mmr = {cid: float(r.maintenance_margin_rate if r.maintenance_margin_rate is not None else r.margin_rate) for cid, r in res_r.items()}
        else:
            import_fill_model = "l2_orderbook" if any(info.get("role") == "orderbook_l2" for info in plan.snap.manifest.tables.values()) else "bar_open"
            import_margin_rates = {cid: float(cp_cfg.default_margin_rate) for cid in all_import_cids}
            import_mmr = {cid: float(cp_cfg.default_maintenance_margin_rate) for cid in all_import_cids}
        import_slippage_rate = cp_cfg.slippage_rate if import_fill_model in ("bar_open", "bar_close", "l2_orderbook") else None
        import_slippage_overrides = cp_cfg.slippage_overrides if import_fill_model in ("bar_open", "bar_close", "l2_orderbook") else None
        import_l2_reference_price = cp_cfg.l2_reference_price
        import_venue_map = {cid: str((contract_specs[cid].venue if cid in contract_specs and contract_specs[cid].venue else (cid.rsplit(".", 1)[1] if "." in cid else ""))).strip() for cid in all_import_cids}
        import_venue_caps = dict(cp_cfg.venue_capitals) if cp_cfg.venue_capitals is not None else None
    elif backend_id == BackendId.NAUTILUS:
        assert outcome.ext_exec_dir is not None and outcome.rules_file is not None
        nautilus_ruleset = plan.nautilus_rules[3]
        staged_rules_path = _bt_cfg._find_staged_rules_file(outcome.ext_exec_dir)
        need_ruleset = futures_cfg.target_weight_basis == "margin" or futures_cfg.roll_close_fallback_policy == "last_close"
        if staged_rules_path is not None:
            if staged_rules_path.is_symlink():
                return None, f"Refusing to read symlinked staged rules file: {staged_rules_path}"
            staged_bytes = staged_rules_path.read_bytes()
            staged_sha = hashlib.sha256(staged_bytes).hexdigest()
            if staged_sha != plan.run_spec["rules_sha256"]:
                return None, f"Staged rules sha256 mismatch: {staged_sha} != {plan.run_spec['rules_sha256']} ({staged_rules_path})"
            if nautilus_ruleset is None:
                nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(staged_bytes, suffix=staged_rules_path.suffix, label=str(staged_rules_path))
        elif need_ruleset and nautilus_ruleset is None:
            if outcome.nautilus_rules_bytes is None or outcome.nautilus_rules_sha != plan.run_spec["rules_sha256"]:
                return None, "Cannot verify Nautilus rules snapshot for reconciliation (missing staged and pre-read rules)"
            nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(outcome.nautilus_rules_bytes, suffix=outcome.rules_file.suffix, label=f"{outcome.rules_file} (locked snapshot)")
        elif nautilus_ruleset is None and outcome.nautilus_rules_bytes is not None and outcome.nautilus_rules_sha == plan.run_spec["rules_sha256"]:
            nautilus_ruleset = execution_rules.load_execution_rules_from_bytes(outcome.nautilus_rules_bytes, suffix=outcome.rules_file.suffix, label=f"{outcome.rules_file} (locked snapshot)")
        import_fill_model, import_slippage_rate = "bar_open", plan.params.slippage_rate
        if nautilus_ruleset is not None:
            import_fill_model = "l2_orderbook" if nautilus_ruleset.fill_model.kind == "l2_orderbook" else "bar_open"
            import_carry_kind = nautilus_ruleset.carry_model.kind
            if need_ruleset or staged_rules_path is not None or plan.explicit_ruleset is not None:
                resolved_rules = {
                    cid: nautilus_ruleset.resolve(
                        cid, slot=resolved_slot,
                        product_root=contract_specs[cid].product_root if cid in contract_specs else None,
                        instrument_kind=contract_specs[cid].instrument_kind if cid in contract_specs else None,
                    )
                    for cid in all_import_cids
                }
                import_margin_rates = {cid: float(r.margin_rate) for cid, r in resolved_rules.items()}
                import_mmr = {cid: float(r.maintenance_margin_rate if r.maintenance_margin_rate is not None else r.margin_rate) for cid, r in resolved_rules.items()}
                import_product_roots = {cid: str(r.product_root) for cid, r in resolved_rules.items()}
        nautilus_venue_map = {cid: _bt_cfg._resolve_contract_venue(cid, contract_specs.get(cid), resolved_slot) for cid in all_import_cids}
        nautilus_venues = sorted({v for v in nautilus_venue_map.values() if v})
        if plan.parsed_venue_capitals is not None:
            import_venue_map, import_venue_caps = nautilus_venue_map, dict(plan.parsed_venue_capitals)
        elif len(nautilus_venues) > 1:
            import_venue_map, import_venue_caps = nautilus_venue_map, {v: plan.params.initial_capital / len(nautilus_venues) for v in nautilus_venues}
    elif use_futures_unit:
        import_margin_rates = {cid: float(futures_cfg.margin_rate_for(cid)) for cid in all_import_cids}
    elif backend_id == BackendId.VECTORBT_NATIVE:
        import_fill_model = "bar_open" if plan.execution_price_field == "open" else "bar"
        import_slippage_rate = plan.params.slippage_rate

    return ImportVerificationOptions(
        initial_capital=plan.params.initial_capital,
        weight_tolerance=plan.params.weight_tol,
        allow_roll_close_fallback=backend_id == BackendId.NAUTILUS and futures_cfg.roll_close_fallback_policy == "last_close",
        allow_close_liquidation=(backend_id == BackendId.NAUTILUS and futures_cfg.liquidation_policy == "liquidate") or backend_id == BackendId.CRYPTO_PERP_NATIVE,
        require_exact_open=plan.execution_price_field == "open" and backend_id != BackendId.CRYPTO_PERP_NATIVE and import_fill_model != "l2_orderbook",
        target_weight_basis=futures_cfg.target_weight_basis if use_futures_unit else "notional",
        leverage=futures_cfg.leverage if use_futures_unit else 1.0,
        margin_rates=import_margin_rates, product_roots=import_product_roots, fill_model=import_fill_model,
        valuation_price_source=import_val_src, maintenance_margin_rates=import_mmr, margin_mode=import_margin_mode,
        venue_by_instrument=import_venue_map, venue_capitals=import_venue_caps,
        liquidation_fee_rate=outcome.cp_cfg.liquidation_fee_rate if outcome.cp_cfg is not None else None,
        slippage_rate=import_slippage_rate, slippage_overrides=import_slippage_overrides,
        l2_reference_price=import_l2_reference_price, carry_model_kind=import_carry_kind, funding_settlement_hours=import_fund_hours,
        reconcile_target_weights=not (backend_id == BackendId.CRYPTO_PERP_NATIVE and plan.resolved_strategy is not None),
        verification_policy=VerificationPolicy(
            close_liq_l2_cutoff_before_session_end=(import_val_src == "mark_price"),
            require_full_liquidation=(import_val_src == "mark_price"),
            allow_l2_same_ts_stepping=(backend_id == BackendId.NAUTILUS and plan.resolved_strategy is not None),
            allow_expiry_settlement=True,
            allow_liquidation_open=(
                backend_id == BackendId.NAUTILUS
                and futures_cfg.liquidation_policy == "liquidate"
                and bool(import_mmr)
            ),
        ),
    ), None
