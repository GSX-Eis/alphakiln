"""Quality-diversity bucketing, seed/elite variants, and ensemble synthesis."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from ..ensemble import (
    EnsembleMember,
    build_ensemble_expression,
    select_ensemble_members,
)
from ..expression import (
    deserialize_expression,
    expression_complexity,
    referenced_features,
)
from ..feature_space import FeatureSpace
from ..objective import _coerce_bool_mask
from ..search_base import SearchCandidate
from ..search_random import score_candidate
from . import gates as _gates
from . import metrics as _metrics
from .metrics import _metric_float, _reranker_attr, _task_manager_ast_hash


def _feature_family(ref: str) -> str:
    value = str(ref or "").strip().lower()
    if not value:
        return "unknown"
    if any(marker in value for marker in ("imbalance", "concentration", "gap")):
        return "intraday_microstructure"
    if (
        "market_cap" in value
        or value in {"size", "cube_of_size"}
        or value.endswith("_size")
    ):
        return "size.market_cap"
    if "volume" in value or "turnover" in value:
        return "liquidity.volume"
    if "money" in value or "amount" in value:
        return "liquidity.money"
    if value in {"open", "high", "low", "close", "vwap"} or (
        value.startswith("daily_")
        and any(
            value.endswith(f"_{name}")
            for name in ("open", "high", "low", "close", "vwap")
        )
    ):
        return "price"
    if value.startswith("intraday_"):
        return "intraday"
    if value.startswith("fd_"):
        return "factor_data"
    return "other"


def _window_values(expr) -> list[int]:
    values: list[int] = []
    if getattr(expr, "kind", "") == "window":
        try:
            values.append(int(float(expr.value)))
        except Exception:
            return values
    for child in getattr(expr, "children", []) or []:
        values.extend(_window_values(child))
    return values


def _complexity_band(complexity: int) -> str:
    if complexity <= 4:
        return "c01_04"
    if complexity <= 8:
        return "c05_08"
    if complexity <= 16:
        return "c09_16"
    return "c17_plus"


def _window_band(expr) -> str:
    windows = _window_values(expr)
    if not windows:
        return "w_none"
    max_window = max(windows)
    if max_window <= 5:
        return "w_short"
    if max_window <= 20:
        return "w_medium"
    return "w_long"


def _transform_class(expr, feature_space: FeatureSpace) -> str:
    if getattr(expr, "kind", "") != "operator":
        return str(getattr(expr, "kind", "unknown"))
    op_name = str(expr.value)
    operator = feature_space.operators.get(op_name)
    category = operator.category if operator is not None else "operator"
    return f"{category}:{op_name}"


def _qd_bucket_key(expr, feature_space: FeatureSpace) -> str:
    refs = sorted(referenced_features(expr))
    families = sorted({_feature_family(ref) for ref in refs}) or ["unknown"]
    return "|".join(
        [
            "+".join(families[:3]),
            _transform_class(expr, feature_space),
            f"refs{len(refs)}",
            _complexity_band(expression_complexity(expr)),
            _window_band(expr),
        ]
    )


def _replace_feature(expr, old_ref: str, new_ref: str):
    if expr.kind == "feature" and str(expr.value) == old_ref:
        return type(expr)(kind="feature", value=new_ref)
    if not expr.children:
        return expr
    return type(expr)(
        kind=expr.kind,
        value=expr.value,
        children=tuple(
            _replace_feature(child, old_ref, new_ref) for child in expr.children
        ),
    )


def _window_node(window: int):
    from ..expression import ExpressionNode

    return ExpressionNode(kind="window", value=int(window))


def _feature_node(name: str):
    from ..expression import ExpressionNode

    return ExpressionNode(kind="feature", value=str(name))


def _op_node(name: str, *children):
    from ..expression import ExpressionNode

    return ExpressionNode(kind="operator", value=str(name), children=children)


def _ensemble_ic_key(rerank_config: dict) -> str:
    gate_period = rerank_config.get("gate_period")
    if gate_period is not None:
        return str(int(gate_period))
    periods = [int(p) for p in rerank_config.get("periods", [1, 5, 10])]
    return str(periods[-1]) if periods else "10"


def _prediction_has_cross_sectional_dispersion(
    prediction: "pd.Series | None",
    dates: pd.Series,
    *,
    valid_mask: pd.Series | np.ndarray | None = None,
    min_good_date_frac: float = 0.5,
) -> bool:
    """Return ``True`` when a member can be cross-sectionally z-scored.

    ``build_ensemble_expression`` wraps every member in ``cs_zscore`` and folds
    the terms together with ``add``. A member that is constant within each date
    -- e.g. ``sign(...)`` of a same-sign base expression -- has zero
    cross-sectional variance, so ``cs_zscore`` divides by a zero std and yields
    NaN on every date. A single such all-NaN term then NaNs the entire ``add``
    composite (``rank_ic_count == 0``), which is exactly how the IC-weighted
    blend silently collapses. Reject these members before they enter the blend.
    """
    if prediction is None:
        return False
    values = (
        pd.Series(prediction, dtype=float)
        .reset_index(drop=True)
        .replace([np.inf, -np.inf], np.nan)
    )
    date_values = pd.Series(np.asarray(dates)).reset_index(drop=True)
    if valid_mask is not None:
        mask = _coerce_bool_mask(valid_mask, len(values))
        values = values.loc[mask].reset_index(drop=True)
        date_values = date_values.loc[mask].reset_index(drop=True)
    total_dates = int(date_values.nunique())
    if total_dates <= 0:
        return False
    frame = pd.DataFrame({"date": date_values, "value": values}).dropna(
        subset=["value"]
    )
    if frame.empty:
        return False
    good_dates = int((frame.groupby("date")["value"].nunique() >= 2).sum())
    return (good_dates / total_dates) >= float(min_good_date_frac)


def _ensure_member_valid_metrics(
    row: Dict[str, Any],
    member_expr: Any,
    valid_panel: pd.DataFrame | None,
    valid_rerank_config: dict,
) -> Dict[str, Any]:
    """Selection-window (valid, e.g. 2024) period metrics for a candidate row.

    Member selection for the ensemble / elite-diversification passes must read
    SELECTION-window metrics, never the holdout: sourcing member admission,
    orientation, or weights from the OOS panel fits the composite on the very
    window it is gated on and inflates its holdout IC (the leak that admitted
    composites with near-zero in-sample signal). Rows that already carry
    ``valid_period_metrics`` (primary-gate passers score it in ``build_row``)
    are returned as-is; other rows are scored once on the valid panel with the
    same lightweight machinery and the result is backfilled onto the row so
    downstream consumers (e.g. the harness alternate-candidate path) see it.
    """
    existing = row.get("valid_period_metrics")
    if isinstance(existing, dict) and existing:
        return existing
    if valid_panel is None or valid_panel.empty:
        return {}
    candidate = SearchCandidate(
        expression=member_expr,
        train_metrics={},
        valid_metrics={},
        score=0.0,
        complexity=expression_complexity(member_expr),
    )
    lightweight = _reranker_attr("_evaluate_candidate_lightweight", _gates._evaluate_candidate_lightweight)(
        candidate, valid_panel, valid_rerank_config
    )
    metrics = lightweight["period_metrics"] if lightweight.get("ok") else {}
    if metrics:
        row["valid_period_metrics"] = metrics
    return metrics if isinstance(metrics, dict) else {}


def _maybe_add_ensemble_candidate(
    *,
    candidate_rows: list[Dict[str, Any]],
    qd_archive: dict,
    oos_panel: pd.DataFrame,
    valid_panel: pd.DataFrame | None,
    valid_rerank_config: dict,
    rerank_config: dict,
    feature_space: FeatureSpace,
    build_row: Any,
    ensemble_rank: int,
) -> None:
    """Synthesize one IC-weighted composite candidate and let it compete.

    Builds a composite from the top decorrelated single-factor candidate rows,
    evaluates it through the same lightweight gate via ``build_row``, appends it
    to ``candidate_rows`` and (when it passes the primary gate) to the QD
    archive so the standard selection picks it up. No-op when ensembling is
    disabled or fewer than two usable members exist (single-best behavior).

    Holdout hygiene: every SUPERVISED member decision -- admission, the
    ``min_member_ic`` floor, sign orientation, IC weights, and the
    economic-alignment check -- reads the SELECTION window
    (``valid_period_metrics``, e.g. 2024), never the OOS holdout the composite
    is subsequently gated on. The holdout panel is only used for label-free
    structure: the cross-sectional dispersion guard and pairwise member
    decorrelation, which keep the composite evaluable/diversified on the gate
    window without observing its returns.
    """
    ensemble_cfg = rerank_config.get("ensemble", {}) or {}
    if not ensemble_cfg.get("enabled", False):
        return

    ic_key = _ensemble_ic_key(rerank_config)
    max_factors = int(ensemble_cfg.get("max_factors", 4))
    # Bound member scoring: only the strongest candidates can plausibly enter a
    # max_factors-member blend. ``consider_cap_factor`` widens the pool when
    # elite diversification enriches candidate_rows with variants; it defaults
    # to 4 so behaviour is unchanged unless explicitly raised.
    consider_cap = max(max_factors * int(ensemble_cfg.get("consider_cap_factor", 4)), 8)

    # Pre-cap by the search's own robust train/valid score (a holdout-clean
    # quantity present on every candidate payload) so the valid-window scoring
    # work below stays bounded without ever ranking members by holdout metrics.
    pool: list[tuple[float, Dict[str, Any]]] = []
    for row in candidate_rows:
        if bool(row.get("duplicate_seed")) or row.get("source") == "ensemble":
            continue
        payload = row.get("candidate") if isinstance(row.get("candidate"), dict) else {}
        score = _metric_float(payload.get("score"))
        pool.append((score if score is not None else -1.0e18, row))
    pool.sort(key=lambda item: item[0], reverse=True)

    members: list[EnsembleMember] = []
    for _, row in pool[:consider_cap]:
        ast = (row.get("candidate") or {}).get("expression_ast")
        if not isinstance(ast, dict):
            continue
        try:
            member_expr = deserialize_expression(ast)
        except Exception:
            continue
        valid_metrics = _reranker_attr("_ensure_member_valid_metrics", _ensure_member_valid_metrics)(
            row, member_expr, valid_panel, valid_rerank_config
        )
        entry = valid_metrics.get(ic_key) if isinstance(valid_metrics, dict) else None
        ic = (
            _metric_float(entry.get("rank_ic_mean"))
            if isinstance(entry, dict)
            else None
        )
        if ic is None:
            continue
        # Economic alignment (Lever 2): build_ensemble_expression orients each
        # member by sign(IC). A member whose long-short return disagrees with its
        # IC sign would have its long-short flipped *negative* once oriented,
        # cancelling the spread the long-short strategy actually trades. Keep only
        # members whose IC and long-short agree (ic * ls > 0) -- both measured on
        # the selection window -- so the blend compounds a positive long-short.
        ls = (
            _metric_float(entry.get("long_short_return_mean"))
            if isinstance(entry, dict)
            else None
        )
        if ls is not None and float(ic) * float(ls) <= 0.0:
            continue
        refs = sorted(referenced_features(member_expr))
        family = _feature_family(refs[0]) if refs else "unknown"
        try:
            prediction = _reranker_attr("_evaluate_expression_for_rerank", _metrics._evaluate_expression_for_rerank)(
                member_expr, oos_panel, rerank_config
            )
            if prediction is not None and "in_pool" in oos_panel.columns:
                in_pool_mask = _coerce_bool_mask(oos_panel["in_pool"], len(oos_panel))
                prediction = pd.Series(
                    prediction, index=oos_panel.index, dtype=float
                ).where(in_pool_mask)
        except Exception:
            prediction = None
        # Cross-sectional dispersion guard: a member that is constant within each
        # date (e.g. a ``sign(...)`` variant of a same-sign base) z-scores to NaN
        # and, via the composite's ``add``, would NaN the whole blend. Drop it.
        # (Label-free use of the OOS panel: no holdout returns are observed.)
        oos_in_pool_mask = (
            _coerce_bool_mask(oos_panel["in_pool"], len(oos_panel))
            if "in_pool" in oos_panel.columns
            else None
        )
        if not _prediction_has_cross_sectional_dispersion(
            prediction, oos_panel["date"], valid_mask=oos_in_pool_mask
        ):
            continue
        members.append(
            EnsembleMember(
                rank=int(row.get("rank") or 0),
                expression=member_expr,
                ic=float(ic),
                family=family,
                prediction=prediction,
            )
        )

    selected_members = _reranker_attr("select_ensemble_members", select_ensemble_members)(
        members,
        max_factors=max_factors,
        max_abs_corr=float(ensemble_cfg.get("max_abs_corr", 0.7)),
        min_member_ic=float(ensemble_cfg.get("min_member_ic", 0.01)),
        one_per_family=bool(ensemble_cfg.get("one_per_family", True)),
    )
    composite_expr = _reranker_attr("build_ensemble_expression", build_ensemble_expression)(
        selected_members,
        available_operators=set(feature_space.operators),
        min_members=int(ensemble_cfg.get("min_members", 2)),
    )
    if composite_expr is None:
        return

    ensemble_candidate = SearchCandidate(
        expression=composite_expr,
        train_metrics={},
        valid_metrics={},
        score=0.0,
        complexity=expression_complexity(composite_expr),
    )
    ensemble_row, ensemble_passed, ensemble_sort_key = build_row(
        int(ensemble_rank),
        ensemble_candidate,
        {"attempted": False, "optimized": False, "reason": "ensemble_synthesis"},
        source="ensemble",
        duplicate_seed=False,
    )
    ensemble_row["ensemble_members"] = [
        {
            "rank": member.rank,
            "ic": member.ic,
            "family": member.family,
            "expression": member.expression.to_string(),
        }
        for member in selected_members
    ]
    candidate_rows.append(ensemble_row)
    if ensemble_passed:
        _reranker_attr("_add_qd_candidate", _add_qd_candidate)(
            qd_archive,
            str(ensemble_row["qd_bucket_key"]),
            (ensemble_sort_key, ensemble_row, ensemble_candidate, int(ensemble_rank)),
        )


def _maybe_diversify_elites(
    *,
    candidate_rows: list[Dict[str, Any]],
    qd_archive: dict,
    train_panel: pd.DataFrame,
    valid_panel: pd.DataFrame,
    valid_rerank_config: dict,
    feature_space: FeatureSpace,
    mining_config: dict,
    rerank_config: dict,
    build_row: Any,
    existing_expression_hashes: set[str],
    start_rank: int,
) -> dict[str, int]:
    """Spin decorrelated variants around the run's own top elites (Lever 3).

    The original seeded-QD only generates variants when the search *exactly*
    rediscovers a known/promoted expression (``duplicate_seed`` -- an AST-hash
    match against the novelty context). With a mutating GP and the size family
    excluded that match essentially never fires (``seed_count`` stays 0), so the
    IC-weighted ensemble starves on the three or four decorrelated members a
    single search surfaces and its composite IC tops out below the gate even
    though the decorrelation ceiling is well above it.

    This pass decouples variant generation from exact rediscovery: it takes the
    strongest *sign-aligned* in-run elites -- ranked on the selection-window
    (valid) metrics, the same holdout-clean pool the ensemble draws from -- and
    spins ``_generate_seed_variants`` around each, scoring the variants
    through the identical lightweight gate and appending them to
    ``candidate_rows`` (and the QD archive when they pass). The ensemble builder
    then has materially more orthogonal members to decorrelate, lifting the
    composite toward the achievable ceiling without touching any gate threshold.

    No-op unless ``post_rerank.ensemble.diversify_elites.enabled`` is set, so the
    default behaviour is byte-for-byte unchanged.
    """
    summary = {"generated": 0, "scored": 0, "passed": 0, "next_rank": int(start_rank)}
    ensemble_cfg = rerank_config.get("ensemble", {}) or {}
    div_cfg = ensemble_cfg.get("diversify_elites", {}) or {}
    if not div_cfg.get("enabled", False):
        return summary

    elite_count = max(1, int(div_cfg.get("elite_count", 3)))
    max_variants_per_elite = max(0, int(div_cfg.get("max_variants_per_elite", 16)))
    if max_variants_per_elite == 0:
        return summary
    min_member_ic = float(ensemble_cfg.get("min_member_ic", 0.01))
    ic_key = _ensemble_ic_key(rerank_config)

    # Rank the in-run search elites the way the ensemble does: strongest |IC|
    # first, keep only sign-aligned (ic * long_short > 0) non-duplicate singles.
    # Elite choice is a SUPERVISED selection decision, so it reads the
    # selection-window (valid) metrics -- never the OOS holdout -- to keep the
    # variant pool (and thus the downstream ensemble) holdout-clean.
    eligible: list[tuple[float, Dict[str, Any], Any]] = []
    for row in candidate_rows:
        if row.get("source") != "search_hall" or bool(row.get("duplicate_seed")):
            continue
        ast = (row.get("candidate") or {}).get("expression_ast")
        if not isinstance(ast, dict):
            continue
        try:
            seed_expr = deserialize_expression(ast)
        except Exception:
            continue
        valid_metrics = _reranker_attr("_ensure_member_valid_metrics", _ensure_member_valid_metrics)(
            row, seed_expr, valid_panel, valid_rerank_config
        )
        entry = valid_metrics.get(ic_key) if isinstance(valid_metrics, dict) else None
        if not isinstance(entry, dict):
            continue
        ic = _metric_float(entry.get("rank_ic_mean"))
        if ic is None or abs(ic) < min_member_ic:
            continue
        ls = _metric_float(entry.get("long_short_return_mean"))
        if ls is not None and float(ic) * float(ls) <= 0.0:
            continue
        eligible.append((abs(float(ic)), row, seed_expr))
    eligible.sort(key=lambda item: item[0], reverse=True)

    # Dedup variants against the novelty context AND everything already scored.
    seen_hashes: set[str] = set(existing_expression_hashes)
    for row in candidate_rows:
        row_hash = row.get("expression_hash")
        if row_hash:
            seen_hashes.add(str(row_hash))

    rank_cursor = int(start_rank)
    for _, row, seed_expr in eligible[:elite_count]:
        variants = _reranker_attr("_generate_seed_variants", _generate_seed_variants)(
            seed_expr,
            feature_space,
            mining_config,
            max_variants=max_variants_per_elite,
        )
        summary["generated"] += len(variants)
        seed_hash = str(row.get("expression_hash") or "")
        seed_string = seed_expr.to_string()
        for variant_expr, variant_operator in variants:
            variant_hash = _task_manager_ast_hash(variant_expr)
            if variant_hash in seen_hashes:
                continue
            seen_hashes.add(variant_hash)
            scored = _reranker_attr("score_candidate", score_candidate)(
                variant_expr, train_panel, valid_panel, mining_config
            )
            if scored is None:
                continue
            summary["scored"] += 1
            variant_row, variant_passed, variant_sort_key = build_row(
                rank_cursor,
                scored,
                {"attempted": False, "optimized": False, "reason": "elite_variant"},
                source="elite_variant",
                duplicate_seed=False,
                seed_rank=int(row.get("rank") or 0),
                seed_expression=seed_string,
                seed_expression_hash=seed_hash,
                variant_operator=variant_operator,
            )
            candidate_rows.append(variant_row)
            rank_cursor += 1
            if variant_passed:
                summary["passed"] += 1
                _reranker_attr("_add_qd_candidate", _add_qd_candidate)(
                    qd_archive,
                    str(variant_row["qd_bucket_key"]),
                    (variant_sort_key, variant_row, scored, int(variant_row["rank"])),
                )
    summary["next_rank"] = rank_cursor
    return summary


def _candidate_windows(feature_space: FeatureSpace, mining_config: dict) -> list[int]:
    raw = feature_space.windows or tuple(
        mining_config.get("search", {}).get("windows", [3, 5, 10, 20])
    )
    values: list[int] = []
    for value in raw:
        try:
            parsed = int(value)
        except Exception:
            continue
        if parsed > 0 and parsed not in values:
            values.append(parsed)
    return sorted(values)[:5]


def _seed_substitution_features(ref: str, feature_space: FeatureSpace) -> list[str]:
    features = sorted(feature_space.features)
    same_family = [
        name
        for name in features
        if name != ref and _feature_family(name) == _feature_family(ref)
    ]
    other_family = [
        name for name in features if name != ref and name not in same_family
    ]
    return (same_family + other_family)[:10]


def _append_variant(
    variants: list[tuple[Any, str]],
    seen_strings: set[str],
    expr,
    operator: str,
    *,
    max_variants: int,
) -> None:
    if len(variants) >= max_variants:
        return
    key = expr.to_string()
    if key in seen_strings:
        return
    seen_strings.add(key)
    variants.append((expr, operator))


def _generate_seed_variants(
    seed_expr,
    feature_space: FeatureSpace,
    mining_config: dict,
    *,
    max_variants: int,
) -> list[tuple[Any, str]]:
    variants: list[tuple[Any, str]] = []
    seen_strings = {seed_expr.to_string()}
    windows = _candidate_windows(feature_space, mining_config)

    for op_name in (
        "neg",
        "abs",
        "log",
        "sqrt",
        "cs_rank",
        "cs_zscore",
        "cs_demean",
        "cs_scale",
        "sign",
        "neutralize_size",
        "neutralize_styles",
    ):
        if op_name not in feature_space.operators:
            continue
        if seed_expr.kind == "operator" and str(seed_expr.value) == op_name:
            continue
        _append_variant(
            variants,
            seen_strings,
            _op_node(op_name, seed_expr),
            f"unary:{op_name}",
            max_variants=max_variants,
        )

    refs = sorted(referenced_features(seed_expr))
    for ref in refs:
        for replacement in _seed_substitution_features(ref, feature_space):
            _append_variant(
                variants,
                seen_strings,
                _replace_feature(seed_expr, ref, replacement),
                f"feature_substitution:{ref}->{replacement}",
                max_variants=max_variants,
            )

    feature_refs = sorted(feature_space.features)[:10]
    for ref in feature_refs:
        feature = _feature_node(ref)
        for op_name in ("add", "sub", "mul", "div"):
            if op_name not in feature_space.operators:
                continue
            _append_variant(
                variants,
                seen_strings,
                _op_node(op_name, seed_expr, feature),
                f"binary:{op_name}:seed_feature",
                max_variants=max_variants,
            )
            if op_name in {"sub", "div"}:
                _append_variant(
                    variants,
                    seen_strings,
                    _op_node(op_name, feature, seed_expr),
                    f"binary:{op_name}:feature_seed",
                    max_variants=max_variants,
                )

    for op_name in (
        "delay",
        "delta",
        "pct_change",
        "ts_mean",
        "ts_std",
        "ts_rank",
        "ts_zscore",
        "decay_linear",
        "ema",
    ):
        if op_name not in feature_space.operators:
            continue
        for window in windows:
            _append_variant(
                variants,
                seen_strings,
                _op_node(op_name, seed_expr, _window_node(window)),
                f"window:{op_name}:{window}",
                max_variants=max_variants,
            )

    if "ts_residual" in feature_space.operators:
        for ref in feature_refs[:5]:
            for window in windows[:3]:
                _append_variant(
                    variants,
                    seen_strings,
                    _op_node(
                        "ts_residual",
                        seed_expr,
                        _feature_node(ref),
                        _window_node(window),
                    ),
                    f"residual:ts_residual:{ref}:{window}",
                    max_variants=max_variants,
                )

    return variants


QDArchiveItem = tuple[
    tuple[float, float, float, float],
    Dict[str, Any],
    SearchCandidate,
    int,
]


def _add_qd_candidate(
    archive: dict[str, QDArchiveItem],
    key: str,
    item: QDArchiveItem,
) -> None:
    existing = archive.get(key)
    if existing is None or item[0] > existing[0]:
        archive[key] = item
