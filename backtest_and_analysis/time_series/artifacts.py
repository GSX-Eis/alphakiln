"""Publish Bar evaluation tables, with summary.json as the completion marker."""
from __future__ import annotations

import csv
import json
import math
import os
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from backtest_and_analysis.evaluation.types import interval_usability_payload

from .contracts import ContractValidationError, ResultIdentity
from .evaluator import EvaluationResult, RESULT_SCHEMA_VERSION, _mode, _prepare


def _json_value(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Mapping):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat().replace('+00:00', 'Z')
    if isinstance(value, Enum):
        return value.value
    return value


def _format_utc_datetime_column(series: pd.Series) -> pd.Series:
    if str(series.dt.tz) not in ('UTC', 'Etc/UTC'):
        return series.map(_json_value)
    utc = series if str(series.dt.tz) == 'UTC' else series.dt.tz_convert('UTC')
    ns = pd.DatetimeIndex(utc).as_unit('ns').asi8
    nat = pd.NaT.value
    valid = ns != nat
    if not valid.any():
        return pd.Series(None, index=series.index, dtype=object)
    if np.all((ns[valid] % 1_000_000_000) == 0):
        if len(ns) >= 64:
            codes, uniques = pd.factorize(ns, sort=False)
            if len(uniques) * 2 <= len(ns):
                formatted_uniques = np.where(
                    uniques != nat,
                    pd.DatetimeIndex(uniques, tz='UTC').strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy(dtype=object),
                    None,
                )
                return pd.Series(formatted_uniques[codes], index=series.index, dtype=object)
        return utc.dt.strftime('%Y-%m-%dT%H:%M:%SZ').where(valid, None)
    return series.map(_json_value)


def _csv_table(frame: pd.DataFrame) -> pd.DataFrame:
    table = frame.copy()
    for name in table:
        if isinstance(table[name].dtype, pd.DatetimeTZDtype):
            table[name] = _format_utc_datetime_column(table[name])
        elif name in ('exclusion_counts', 'nonzero_exclusion_counts'):
            table[name] = table[name].map(lambda v: json.dumps(_json_value(v), allow_nan=False)
                                         if isinstance(v, Mapping) else None)
        elif name == 'exclusion_reason':
            table[name] = [v.value if isinstance(v, Enum) else v for v in table[name].tolist()]
    return table


DIAGNOSTICS_CSV = 'diagnostics_report.csv'
DIAGNOSTICS_MARKDOWN = 'diagnostics_report.md'
LEGACY_EVALUATION_SIDECAR = 'evaluation_v2.json'


class LegacyEvaluationOutputError(ContractValidationError):
    """The output directory still holds a legacy Bar sidecar."""


def validate_evaluation_output_dir(destination: Path) -> None:
    sidecar = destination / LEGACY_EVALUATION_SIDECAR
    try:
        sidecar.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return
    raise LegacyEvaluationOutputError(
        f'Legacy Bar evaluation sidecar exists at {sidecar}. Choose a new output directory.')


def write_evaluation_artifacts(
    evaluation_result: EvaluationResult, output_dir: str | Path, *,
    result_identity: ResultIdentity, config: Mapping[str, Any] | None = None,
    code_version_source: str | None = None, diagnostics_report: Mapping[str, Any] | None = None,
    mount_root: str | Path | None = None, expected_mount_id: tuple[int, int] | None = None,
    protected: Sequence[Path] = (),
) -> dict[str, Path]:
    """Stage the evaluation files on the destination filesystem, publish summary last.

    Each rename is atomic. Readers must require summary.json; a failed retry
    removes that completion marker even if older CSV files remain for diagnosis.
    Label-only evaluation cannot reconstruct source/calendar provenance: supply
    metadata on the result, or use evaluate_bars to retain it automatically.
    Standard-table interval usability and any calendar-grid inference are
    published together in the completion marker.
    """
    destination = Path(output_dir)
    validate_evaluation_output_dir(destination)
    if mount_root is not None:
        from utils.protected_paths import ensure_anchored_dir, verify_mount_root
        ensure_anchored_dir(destination, protected=protected, label='evaluation_output_dir', mount_root=mount_root, expected_mount_id=expected_mount_id)
        verify_mount_root(mount_root, expected_id=expected_mount_id, label='evaluation_output_dir')
    else:
        destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination / 'summary.json'
    summary_path.unlink(missing_ok=True)
    if not isinstance(evaluation_result, EvaluationResult):
        raise ContractValidationError('evaluation_result must be an EvaluationResult')
    if not isinstance(result_identity, ResultIdentity):
        raise ContractValidationError('result_identity must be a ResultIdentity')
    result = evaluation_result
    _mode(result.analysis_mode)
    slot_artifact = "slot_id" in result.data_identity
    _prepare(result.per_bar_labels, None, minimum_offset=0 if slot_artifact else 1)
    if result_identity.result_schema_version != RESULT_SCHEMA_VERSION:
        raise ContractValidationError(f'result_schema_version must be {RESULT_SCHEMA_VERSION}')
    calendar_hash = result.calendar_identity.get('calendar_hash')
    if calendar_hash is not None and calendar_hash != result_identity.calendar_hash:
        raise ContractValidationError('result_identity calendar_hash does not match evaluation')
    if config is not None and not isinstance(config, Mapping):
        raise ContractValidationError('config must be a mapping')
    if code_version_source is not None and code_version_source not in ('git', 'env', 'package', 'unknown'):
        raise ContractValidationError('Invalid code_version_source')
    payload = dict(
        result_schema_version=RESULT_SCHEMA_VERSION, analysis_mode=result.analysis_mode,
        frequency=result.data_identity['frequencies'][0] if slot_artifact else 'bar',
        return_unit=result.data_identity.get('return_unit', 'percent'),
        config=dict(config) if config is not None else {}, data_identity=result.data_identity,
        calendar_identity=dict(calendar_id=None, calendar_hash=result_identity.calendar_hash,
                               view=None, boundary_policy=None) | result.calendar_identity,
        result_identity={name: getattr(result_identity, name)
                         for name in ResultIdentity.__dataclass_fields__}
                        | {'identity_hash': result_identity.identity_hash()},
        ic_by_horizon=result.ic_by_horizon.to_dict('records'),
        quantile_stats=result.quantile_stats.to_dict('records'),
        exclusion_summary=result.exclusion_summary,
        cross_sections=result.cross_sections.to_dict('records'),
        interval_usability=[
            dict(frequency=frequency, horizon_bars=horizon, instrument_id=instrument, **interval_usability_payload(usability))
            for (frequency, horizon, instrument), usability in result.ic_inference.items()
        ],
        splits=result.splits, trial_ledger=result.trial_ledger,
        portfolio_metrics=result.portfolio_metrics)
    if code_version_source is not None:
        payload['result_identity']['code_version_source'] = code_version_source
    if diagnostics_report is not None:
        payload['diagnostics_report'] = diagnostics_report
    try:
        payload = _json_value(payload)
        summary = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    except (ValueError, TypeError) as exc:
        raise ContractValidationError(f'Evaluation metadata must be JSON serializable: {exc}') from exc
    tables = {'per_bar_labels': result.per_bar_labels, 'ic_by_horizon': result.ic_by_horizon,
              'quantile_stats': result.quantile_stats}
    paths = {name: destination / f'{name}.csv' for name in tables}
    if diagnostics_report is not None:
        paths.update(diagnostics_report_csv=destination / DIAGNOSTICS_CSV,
                     diagnostics_report_markdown=destination / DIAGNOSTICS_MARKDOWN)
    paths['summary'] = summary_path
    # Publication staging is retained only inside this synchronous transaction.
    if mount_root is not None:
        verify_mount_root(mount_root, expected_id=expected_mount_id, label='evaluation_output_dir')
    with TemporaryDirectory(prefix='.bar-evaluation-', dir=destination, ignore_cleanup_errors=mount_root is not None) as staging:
        staged = Path(staging)
        for name, table in tables.items():
            _csv_table(table).to_csv(staged / paths[name].name, index=False)
        if 'diagnostics_report_csv' in paths:
            from .diagnostics_report import diagnostics_csv_columns, diagnostics_rows, render_diagnostics_markdown
            report = payload['diagnostics_report']
            rows = diagnostics_rows(report)
            with (staged / DIAGNOSTICS_CSV).open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=diagnostics_csv_columns(report))
                writer.writeheader()
                writer.writerows(rows)
            (staged / DIAGNOSTICS_MARKDOWN).write_text(render_diagnostics_markdown(report, rows), encoding='utf-8')
        (staged / 'summary.json').write_text(summary, encoding='utf-8')
        try:
            for path in paths.values():
                if mount_root is not None:
                    verify_mount_root(mount_root, expected_id=expected_mount_id, label='evaluation_output_dir')
                os.replace(staged / path.name, path)
        except BaseException:
            try:
                if mount_root is not None:
                    verify_mount_root(mount_root, expected_id=expected_mount_id, label='evaluation_output_dir')
                summary_path.unlink(missing_ok=True)
            except ValueError:
                pass
            raise
    return paths
