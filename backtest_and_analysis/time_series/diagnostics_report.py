"""Diagnostics on the expected Bar grid for each instrument."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from html import escape
from typing import Any

import pandas as pd

from backtest_and_analysis.evaluation.types import BOOTSTRAP_V3_P, DirectionalAccuracy, ReturnDistribution

from .evaluator import EXCLUSION_COLUMNS, EvaluationResult, _counts

_VALID_RETURN_UNITS = ('percent', 'decimal')


def _validated_return_unit(value: Any) -> str:
    if not isinstance(value, str) or value not in _VALID_RETURN_UNITS:
        raise ValueError(f"return_unit must be 'percent' or 'decimal', got {value!r}")
    return value


def evaluate_diagnostics(result: EvaluationResult) -> dict[str, Any]:
    """Render diagnostics retained by the Bar evaluation."""
    return_unit = _validated_return_unit(result.data_identity.get('return_unit', 'percent'))
    if 'train' in result.splits:
        horizons = []
        groups = result.per_bar_labels.groupby(list(KEY_COLUMNS), sort=False)
        for split, evaluation in result.splits.items():
            for row in evaluation['horizons']:
                labels = groups.get_group(tuple(row[name] for name in KEY_COLUMNS))
                clock = labels.signal_available_at
                keep = clock <= evaluation['train_end'] if split == 'train' else clock >= evaluation['oos_start']
                counts = _counts(pd.Categorical(
                    labels.loc[keep, 'exclusion_reason'], categories=EXCLUSION_COLUMNS,
                ).codes)
                horizons.append(dict(
                    **row, split=split,
                    counts={k: counts[k] for k in (*COUNT_COLUMNS[:3], 'exclusion_counts')},
                ))
        return dict(schema='time_series_diagnostics.v2', return_unit=return_unit,
                    quantile_scope='fitted_on_train', horizons=horizons)

    counts = {(row.instrument_id, row.frequency, row.horizon_bars): row
              for row in result.ic_by_horizon.itertuples(index=False) if row.scope == 'per_instrument'}
    if 'full' not in result.splits:
        raise ValueError('Full diagnostics require evaluate_bars(..., diagnostics=True)')
    rows = result.splits['full']['horizons']
    horizons = []
    for row in sorted(rows, key=lambda row: tuple(row[name] for name in KEY_COLUMNS)):
        tally = counts[tuple(row[name] for name in KEY_COLUMNS)]
        usability = {key: value for key, value in row['interval_usability'].items()
                     if key not in ('verified_horizon', 'adaptive_observation', 'calibration_mismatch_reasons')}
        evidence = usability['calibration_evidence']
        if evidence is not None:
            usability['calibration_evidence'] = {
                key: value for key, value in evidence.items()
                if key not in ('method_version', 'domain_id', 'report_sha256')
            }
        horizons.append(dict(
            **{key: row[key] for key in (*KEY_COLUMNS, 'grid_start_utc', 'grid_end_utc')},
            counts=dict(total_count=int(tally.total_count), valid_count=int(tally.valid_count),
                        excluded_count=int(tally.excluded_count), exclusion_counts=tally.exclusion_counts),
            ic=row['ic'], bootstrap=_diagnostic_bootstrap(row['bootstrap']),
            interval_usability=usability,
            **{key: row[key] for key in ('direction', 'return_distribution',
                                       'buckets', 'non_overlapping_ic')},
        ))
    return dict(schema='time_series_diagnostics.v1', return_unit=return_unit,
                quantile_scope='full_sample_descriptive_only', horizons=horizons)


def _prefixed(prefix: str, values: Mapping[str, Any]) -> dict[str, Any]:
    return {f'{prefix}_{key}': value for key, value in values.items()}


KEY_COLUMNS = ('instrument_id', 'frequency', 'horizon_bars')
COUNT_COLUMNS = ('total_count', 'valid_count', 'excluded_count',
                 *(f'excluded_{reason}' for reason in EXCLUSION_COLUMNS))
IC_COLUMNS = ('ic_sample_count', 'ic_spearman_ic', 'ic_reason')
# Preserve the original interval columns for legacy reports.
BOOTSTRAP_FIELDS = ('grid_size', 'block_length', 'seed', 'n_boot', 'valid_replicates',
                    'min_valid_replicates', 'alpha', 'lower', 'upper', 'reason')
P_VALUE_FIELDS = ('method_version', 'p_value', 'p_value_reason')
BOOTSTRAP_COLUMNS = tuple(f'bootstrap_{name}' for name in BOOTSTRAP_FIELDS)
DIRECTION_COLUMNS = tuple(f'direction_{field.name}' for field in fields(DirectionalAccuracy))
RETURN_COLUMNS = tuple(f'return_{field.name}' for field in fields(ReturnDistribution))
DIAGNOSTICS_CSV_COLUMNS = (
    *KEY_COLUMNS, 'scope', 'index', *COUNT_COLUMNS, *IC_COLUMNS,
    *BOOTSTRAP_COLUMNS, *DIRECTION_COLUMNS, *RETURN_COLUMNS,
)


def _diagnostic_bootstrap(bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    names = BOOTSTRAP_FIELDS
    if bootstrap.get('method_version') == BOOTSTRAP_V3_P[0]:
        names += P_VALUE_FIELDS
    return {name: bootstrap[name] for name in names}


def _pvalue_columns(report: Mapping[str, Any]) -> tuple[str, ...]:
    if any(row['bootstrap'].get('method_version') == BOOTSTRAP_V3_P[0] for row in report['horizons']):
        return tuple(f'bootstrap_{name}' for name in P_VALUE_FIELDS)
    return ()


def diagnostics_csv_columns(report: Mapping[str, Any]) -> tuple[str, ...]:
    columns = (*DIAGNOSTICS_CSV_COLUMNS, *_pvalue_columns(report))
    if report['schema'] == 'time_series_diagnostics.v2':
        return ('split', *columns, 'split_purged_count')
    return columns


def diagnostics_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten the same JSON rows for CSV and Markdown publication."""
    rows = []
    for horizon in report['horizons']:
        key = {name: horizon[name] for name in KEY_COLUMNS}
        purge = {}
        if 'split' in horizon:
            key['split'] = horizon['split']
            purge['split_purged_count'] = horizon['split_purged_count']
        count = horizon['counts']
        rows.append(dict(
            **key, scope='overall', **{name: count[name] for name in COUNT_COLUMNS[:3]},
            **_prefixed('excluded', count['exclusion_counts']), **_prefixed('ic', horizon['ic']),
            **_prefixed('bootstrap', _diagnostic_bootstrap(horizon['bootstrap'])),
            **purge, **_prefixed('direction', horizon['direction']),
            **_prefixed('return', horizon['return_distribution']),
        ))
        for q, bucket in horizon['buckets'].items():
            rows.append(dict(**key, scope='bucket', index=q, **_prefixed('direction', bucket['direction']),
                             **_prefixed('return', bucket['return_distribution'])))
        for offset, ic in horizon['non_overlapping_ic'].items():
            rows.append(dict(**key, scope='offset', index=offset, **_prefixed('ic', ic)))
    return rows


def _markdown_cell(value: Any) -> str:
    if value is None:
        return '—'
    if isinstance(value, float):
        return format(value, '.8g')
    return escape(str(value)).replace('|', '&#124;').replace('\r', ' ').replace('\n', ' ')


def render_diagnostics_markdown(report: Mapping[str, Any], rows: list[dict[str, Any]]) -> str:
    return_unit = _validated_return_unit(report.get('return_unit'))
    split = report['schema'] == 'time_series_diagnostics.v2'
    purge = ('split_purged_count',) if split else ()
    bootstrap_columns = (*BOOTSTRAP_COLUMNS, *_pvalue_columns(report))
    lines = [
        '# Time-series diagnostics report', '',
        f"Schema `{report['schema']}`. Returns are in {return_unit}.",
        ('Quantile buckets use the frozen training fit. Label counts precede split purging.' if split
         else 'Full-sample quantile buckets are descriptive.'), '',
    ]
    sections = [
        ('Counts and Spearman IC', ('overall',), (*COUNT_COLUMNS, *purge, *IC_COLUMNS)),
        ('Bootstrap Spearman intervals', ('overall',), bootstrap_columns),
        ('Direction accuracy', ('overall', 'bucket'), ('scope', 'index', *DIRECTION_COLUMNS)),
        ('Conditional return distribution', ('overall', 'bucket'), ('scope', 'index', *RETURN_COLUMNS)),
        ('Non-overlapping offsets', ('offset',), ('index', *IC_COLUMNS)),
    ]
    for title, scopes, values in sections:
        columns = (*(('split',) if split else ()), *KEY_COLUMNS, *values)
        lines.extend([f'## {title}', '', '| ' + ' | '.join(columns) + ' |',
                      '| ' + ' | '.join('---' for _ in columns) + ' |'])
        for row in rows:
            if row['scope'] in scopes:
                lines.append('| ' + ' | '.join(_markdown_cell(row.get(name)) for name in columns) + ' |')
        lines.append('')
        if values == bootstrap_columns:
            for horizon in report['horizons']:
                if (usability := horizon.get('interval_usability')) is None:
                    continue
                instrument, frequency, bars = (_markdown_cell(horizon[name]) for name in KEY_COLUMNS)
                descriptive = 'yes' if usability['descriptive_stats_usable'] else 'no'
                significance = 'yes' if usability['significance_interpretation_usable'] else 'no'
                prefix = f"{horizon['split']} · " if split else ''
                lines.append(
                    f"- {prefix}{instrument} {frequency}, horizon {bars} · "
                    f"Calibration **{usability['calibration_status']}**. "
                    f"Descriptive statistics usable **{descriptive}**. "
                    f"Significance interpretation usable **{significance}**."
                )
            lines.append('')
    return '\n'.join(lines)
