"""Compile symbolic expressions into standalone FactorBase factor files."""

from __future__ import annotations

from functools import lru_cache
import re
from pathlib import Path

from .expression import referenced_features, to_factor_code
from .feature_space import FeatureSpace, OperatorSpec, build_operator_registry
from .operator_runtime import (
    INTRADAY_AGGREGATION_SOURCE,
    runtime_namespace_source_for_operators,
    runtime_source_for_operators,
)
from .search_base import SearchCandidate


def _class_name_from_path(path: Path) -> str:
    stem = re.sub(r"[^0-9a-zA-Z_]+", "_", path.stem)
    parts = [part for part in stem.split("_") if part]
    if not parts:
        return "SymbolicMinedFactor"
    name = "".join(part[:1].upper() + part[1:] for part in parts)
    if name[0].isdigit():
        name = "Symbolic" + name
    return name


def _expression_uses_operator(node, names: set[str]) -> bool:
    if node.kind == "operator" and str(node.value) in names:
        return True
    return any(_expression_uses_operator(child, names) for child in node.children)


@lru_cache(maxsize=1)
def _default_operator_registry() -> dict[str, OperatorSpec]:
    operators = build_operator_registry(
        {"search": {"enable_full_dsl": True, "constants": {"enabled": True}}}
    )
    # Historical sequence expressions still require their original warmup on replay.
    operators["sequence"] = OperatorSpec(
        "sequence", 1, 2, category="auxiliary", arg_types=("window",), lookback="rolling",
    )
    return operators


def _used_operators(node) -> set[str]:
    operators = {str(node.value)} if node.kind == "operator" else set()
    for child in node.children:
        operators.update(_used_operators(child))
    return operators


def _required_history_periods(node, feature_space: FeatureSpace | None = None) -> int:
    """Return min history bars from OperatorSpec; exact truncation parity holds when recursive_state=False, while recursive_state=True (IIR) guarantees non-NaN min warmup and needs same-start history for exact I5 parity."""
    if node.kind == "feature":
        return 1
    if node.kind in {"constant", "window"}:
        return 0

    child_history = max(
        (
            _required_history_periods(child, feature_space)
            for child in node.children
            if child.kind != "window"
        ),
        default=1,
    )
    windows = [
        max(1, int(float(child.value)))
        for child in node.children
        if child.kind == "window"
    ]
    if not windows:
        return child_history
    window = max(windows)
    operator = str(node.value)
    operators = (
        feature_space.operators
        if feature_space is not None
        else _default_operator_registry()
    )
    spec = operators.get(operator) or _default_operator_registry().get(operator)
    lookback = spec.lookback if spec is not None else ""
    if lookback == "lag":
        return max(1, child_history) + window
    if lookback == "rolling":
        return max(1, child_history) + window - 1
    return max(child_history, 1)


def _namespace_expression_code(node) -> str:
    if node.kind == "feature":
        return f"features[{str(node.value)!r}]"
    if node.kind == "constant":
        return repr(float(node.value))
    if node.kind == "window":
        return repr(int(node.value))
    args = ", ".join(_namespace_expression_code(child) for child in node.children)
    return f"namespace[{str(node.value)!r}]({args})"


def _used_specs(candidate: SearchCandidate, feature_space: FeatureSpace):
    refs = referenced_features(candidate.expression)
    if _expression_uses_operator(
        candidate.expression, {"neutralize_size", "neutralize_styles"}
    ):
        for style_name in (
            "fd_val_market_cap",
            "fd_natural_log_of_market_cap",
            "fd_cube_of_size",
        ):
            if style_name in feature_space.features:
                refs.add(style_name)
    return {name: feature_space.features[name] for name in refs}


def compile_factor_file(
    candidate: SearchCandidate,
    config: dict,
    feature_space: FeatureSpace,
    output_path: str | Path,
    *,
    factor_value_cache_dir: str | Path | None = None,
    date_level_pool_filter: bool = False,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_factor_class(
            candidate,
            config,
            feature_space,
            path,
            factor_value_cache_dir=factor_value_cache_dir,
            date_level_pool_filter=date_level_pool_filter,
        ),
        encoding="utf-8",
    )
    return path


def _serialize_factor_value_cache_dir(
    factor_value_cache_dir: str | Path | None,
    output_path: Path,
) -> str | None:
    """Return a portable relative cache path inside output_path.parent or None."""
    if not factor_value_cache_dir:
        return None
    cache_path = Path(factor_value_cache_dir)
    output_dir = output_path.resolve().parent
    try:
        rel = cache_path.resolve().relative_to(output_dir)
    except ValueError:
        return None
    if (
        rel.drive
        or rel.root
        or rel.is_absolute()
        or ".." in rel.parts
        or any("\\" in part or ":" in part for part in rel.parts)
    ):
        return None
    return rel.as_posix()


def render_factor_class(
    candidate: SearchCandidate,
    config: dict,
    feature_space: FeatureSpace,
    output_path: Path,
    *,
    factor_value_cache_dir: str | Path | None = None,
    date_level_pool_filter: bool = False,
) -> str:
    # Unified compiled output preserves the continuous grid for rolling/lag ops
    # and applies pool masking lazily; ``date_level_pool_filter`` is kept only
    # for caller signature compatibility.
    _ = date_level_pool_filter
    specs = _used_specs(candidate, feature_space)
    class_name = _class_name_from_path(output_path)
    expression_code = to_factor_code(candidate.expression)
    runtime_expression_code = _namespace_expression_code(candidate.expression)
    expression_text = candidate.expression.to_string()
    used_operators = _used_operators(candidate.expression)
    runtime_source = runtime_source_for_operators(used_operators)
    runtime_namespace_source = runtime_namespace_source_for_operators(used_operators)
    uses_intraday = any(spec.source == "price_5m" for spec in specs.values())
    data_frequency = "5m" if uses_intraday else "daily"
    required_history_window = _required_history_periods(
        candidate.expression, feature_space
    ) * (48 if uses_intraday else 1)
    price_fields = sorted(
        {
            field
            for spec in specs.values()
            if spec.source in {"price_daily", "price_5m"}
            for field in (spec.field, *tuple(spec.dependencies))
        }
    )
    if price_fields and "factor" not in price_fields:
        price_fields.append("factor")
    factor_data_fields = sorted(
        {spec.field for spec in specs.values() if spec.source == "factor_data"}
    )

    daily_features = sorted(
        name for name, spec in specs.items() if spec.source == "price_daily"
    )
    intraday_specs = {
        name: {
            "name": name,
            "field": spec.field,
            "aggregator": spec.aggregator,
            "dependencies": list(spec.dependencies),
        }
        for name, spec in specs.items()
        if spec.source == "price_5m"
    }
    factor_features = sorted(
        name for name, spec in specs.items() if spec.source == "factor_data"
    )
    intraday_prepare_source = (
        f"""        work = work.sort_values(["code", "date"], kind="mergesort").copy()
        work["code"] = work["code"].astype(str)
        if work.duplicated(subset=["date", "code"]).any():
            raise ValueError("Intraday panel contains duplicate (date, code) rows")
        work["trading_date"] = work["date"].dt.normalize()
        grouped = work.groupby(["trading_date", "code"], sort=True)
        pieces = []

        base_price_fields = sorted(
            {{name.replace("daily_", "", 1) for name in {class_name}.DAILY_FEATURES}}
            | {{
                field
                for spec in {class_name}.INTRADAY_SPECS.values()
                for field in [spec["field"], *spec.get("dependencies", [])]
            }}
        )
        for field in base_price_fields:
            daily_col = f"daily_{{field}}"
            if daily_col in work.columns:
                pieces.append(grouped[daily_col].last().rename(daily_col))
                continue
            if field not in work.columns:
                continue
            agg = _daily_agg_for_field(field)
            field_num = pd.to_numeric(work[field], errors="coerce").astype(float)
            field_grp = field_num.groupby([work["trading_date"], work["code"]], sort=True)
            if agg == "sum":
                pieces.append(field_grp.sum(min_count=1).rename(daily_col))
            else:
                pieces.append(field_grp.agg(agg).rename(daily_col))

        for feature_name, spec in {class_name}.INTRADAY_SPECS.items():
            series = _aggregate_intraday_feature_series(work, grouped, spec)
            if series is not None:
                pieces.append(series.rename(feature_name))

        for feature_name in {class_name}.FACTOR_FEATURES:
            if feature_name in work.columns:
                pieces.append(grouped[feature_name].last().rename(feature_name))

        if not pieces:
            return pd.DataFrame()
        frame = pd.concat(pieces, axis=1).reset_index().rename(columns={{"trading_date": "date"}})"""
        if uses_intraday
        else '        raise ValueError("Daily symbolic factor cannot use intraday preparation")'
    )

    return f'''"""
Generated symbolic factor.

Expression: {expression_text}
Validation score: {candidate.score:.8f}
Complexity: {candidate.complexity}

This file is self-contained and intentionally does not depend on the symbolic
mining runtime or generated artifacts.
"""

import numpy as np
import pandas as pd

from utils.factor_base import FactorBase


{runtime_source}

{INTRADAY_AGGREGATION_SOURCE if uses_intraday else ""}

{runtime_namespace_source}


def _normalize_date_column(df):
    result = df.copy()
    result["date"] = pd.to_datetime(result["date"], format="mixed", errors="coerce")
    result = result.dropna(subset=["date", "code"])
    return result


def _daily_agg_for_field(field):
    if field == "open":
        return "first"
    if field == "high":
        return "max"
    if field == "low":
        return "min"
    if field in {{"close", "factor"}}:
        return "last"
    if field in {{"volume", "money"}}:
        return "sum"
    return "last"


def _align_feature_frame_grid(frame, calendar=None):
    if frame.empty:
        return frame
    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    if work["date"].dt.tz is not None:
        work["date"] = work["date"].dt.tz_localize(None)
    work = work.dropna(subset=["date", "code"])
    if work.empty:
        return work
    work["code"] = work["code"].astype(str)
    if work.duplicated(subset=["date", "code"]).any():
        raise ValueError(
            "Panel contains duplicate (date, code) rows before calendar alignment"
        )
    work = work.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    if calendar is not None:
        # Validate calendar coverage across the observed range before dropping in-coverage non-sessions.
        sessions = pd.DatetimeIndex(
            pd.to_datetime(
                calendar.sessions(work["date"].min(), work["date"].max()),
                errors="coerce",
            )
        ).normalize()
        if sessions.tz is not None:
            sessions = sessions.tz_localize(None)
        sessions = sessions.dropna().unique().sort_values()
        work = work[work["date"].isin(sessions)].copy()
        if work.empty:
            return work
        target_dates = sessions[
            (sessions >= work["date"].min()) & (sessions <= work["date"].max())
        ]
    else:
        target_dates = pd.DatetimeIndex(work["date"].drop_duplicates().sort_values())
    first_obs_by_code = work.groupby("code", sort=False)["date"].min().sort_index()
    if target_dates.empty or first_obs_by_code.empty:
        return work
    n_dates = len(target_dates)
    starts = target_dates.searchsorted(first_obs_by_code.to_numpy())
    date_positions = np.concatenate([np.arange(int(start), n_dates) for start in starts])
    grid = pd.DataFrame({{
        "date": target_dates.take(date_positions),
        "code": np.concatenate([
            np.repeat(str(code), n_dates - int(start))
            for code, start in zip(first_obs_by_code.index, starts)
        ]),
    }})
    grid["code"] = grid["code"].astype(work["code"].dtype)
    aligned = grid.merge(work, on=["date", "code"], how="left")
    return aligned.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def _prepare_feature_frame(data, uses_intraday, align_grid=True, calendar=None):
    if data.empty:
        return pd.DataFrame()

    work = _normalize_date_column(data)
    if work.empty:
        return pd.DataFrame()

    for raw_name in {class_name}.FACTOR_DATA_FIELDS:
        feature_name = f"fd_{{raw_name}}"
        if raw_name in work.columns and feature_name not in work.columns:
            work[feature_name] = work[raw_name]

    if uses_intraday:
{intraday_prepare_source}
    else:
        frame = work.sort_values(["date", "code"], kind="mergesort").copy()
        frame["date"] = frame["date"].dt.normalize()
        frame["code"] = frame["code"].astype(str)
        if frame.duplicated(subset=["date", "code"]).any():
            raise ValueError("Panel contains duplicate (date, code) rows")
        frame = frame.reset_index(drop=True)
        for feature_name in {class_name}.DAILY_FEATURES:
            raw_name = feature_name.replace("daily_", "", 1)
            if raw_name in frame.columns and feature_name not in frame.columns:
                frame[feature_name] = frame[raw_name]

    cleaned = frame.replace([np.inf, -np.inf], np.nan)
    if align_grid:
        return _align_feature_frame_grid(cleaned, calendar=calendar)
    return cleaned


class {class_name}(FactorBase):
    """Symbolic mined factor generated for run_analysis_main.py."""

    EXPRESSION_CODE = {expression_code!r}
    EXPRESSION_TEXT = {expression_text!r}
    PRICE_FIELDS = {price_fields!r}
    FACTOR_DATA_FIELDS = {factor_data_fields!r}
    DAILY_FEATURES = {daily_features!r}
    INTRADAY_SPECS = {intraday_specs!r}
    FACTOR_FEATURES = {factor_features!r}
    DATA_FREQUENCY = {data_frequency!r}
    OUTPUT_FREQUENCY = "daily"
    REQUIRED_HISTORY_WINDOW = {required_history_window!r}
    FACTOR_VALUE_CACHE_DIR = {_serialize_factor_value_cache_dir(factor_value_cache_dir, output_path)!r}
    SYMBOLIC_FACTOR_METADATA = {{
        "price_fields": PRICE_FIELDS,
        "factor_data_fields": FACTOR_DATA_FIELDS,
        "daily_features": DAILY_FEATURES,
        "intraday_specs": INTRADAY_SPECS,
        "factor_features": FACTOR_FEATURES,
        "data_frequency": DATA_FREQUENCY,
        "required_history_window": REQUIRED_HISTORY_WINDOW,
    }}

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("data_frequency", self.DATA_FREQUENCY)
        if len(args) < 7 and (
            kwargs.get("monthly_stock_pools") is not None
            or kwargs.get("stock_pools_by_period") is not None
        ):
            kwargs.setdefault("use_dynamic_pool", True)
        super().__init__(*args, **kwargs)

    def _get_raw_data_for_factor(self):
        frames = []
        if self.PRICE_FIELDS:
            price_df = self._fetch_raw_data(fields=self.PRICE_FIELDS, table_name="price_data")
            if not price_df.empty:
                frames.append(price_df)

        if self.FACTOR_DATA_FIELDS:
            factor_df = self._fetch_raw_data(fields=self.FACTOR_DATA_FIELDS, table_name="factor_data")
            if not factor_df.empty:
                factor_df = _normalize_date_column(factor_df)
                factor_df["date_key"] = factor_df["date"].dt.normalize()
                rename_map = {{field: f"fd_{{field}}" for field in self.FACTOR_DATA_FIELDS if field in factor_df.columns}}
                factor_df = factor_df.rename(columns=rename_map)
                keep_cols = ["date_key", "code"] + list(rename_map.values())
                factor_df = factor_df[keep_cols]
                if factor_df.duplicated(subset=["date_key", "code"]).any():
                    raise ValueError("Factor data contains duplicate (date, code) rows")

                if frames:
                    base = frames[0].copy()
                    base = _normalize_date_column(base)
                    base["date_key"] = base["date"].dt.normalize()
                    frames[0] = base.merge(factor_df, on=["date_key", "code"], how="left").drop(columns=["date_key"])
                else:
                    frames.append(factor_df.rename(columns={{"date_key": "date"}}))

        if not frames:
            return pd.DataFrame()
        return frames[0]

    def _get_prepared_stock_chunk_spec(self):
        # Reduce stock chunks first; align calendar grid and CS/rolling once on merged panel.
        return (
            lambda data: _prepare_feature_frame(
                data, uses_intraday={uses_intraday!r}, align_grid=False
            ),
            self._calculate_from_prepared_features,
            "date_level_pool_feature_panel",
            0,
        )

    def _resolve_trading_calendar(self):
        explicit = getattr(self, "trading_calendar", None)
        if explicit is not None and hasattr(explicit, "sessions"):
            return explicit
        explicit_session = getattr(self, "session_calendar", None)
        if explicit_session is not None and hasattr(explicit_session, "sessions"):
            return explicit_session
        slot = getattr(self, "slot", None)
        slot_cal = getattr(slot, "calendar", None) if slot is not None else None
        if slot_cal is not None and hasattr(slot_cal, "sessions"):
            if (
                not hasattr(slot_cal, "load_profile")
                or getattr(slot_cal, "override", None) is not None
            ):
                return slot_cal
        db_conn = getattr(self, "db_connection", None)
        cal_db = getattr(self, "calendar_duckdb_path", None) or getattr(
            self, "duckdb_path", None
        )
        bindings = getattr(self, "data_bindings", None)
        if db_conn is not None or cal_db or bindings:
            load_trading_calendar = None
            try:
                load_trading_calendar = None
                from utils.trading_calendar import load_trading_calendar
            except Exception:
                load_trading_calendar = None
            if load_trading_calendar is None:
                is_cloud = getattr(self, "_is_cloud_environment", None)
                if callable(is_cloud) and is_cloud():
                    return None
                raise RuntimeError(
                    "Authoritative TradingCalendar loader unavailable with local DB/bindings configured"
                )
            if db_conn is not None:
                try:
                    return load_trading_calendar(connection=db_conn)
                except Exception as exc:
                    if not (cal_db or bindings):
                        raise ValueError(
                            "Failed to load authoritative TradingCalendar from db_connection: {{}}".format(
                                exc
                            )
                        ) from exc
            return load_trading_calendar(duckdb_path=cal_db, bindings=bindings)
        return None

    def _date_level_pool_mask(self, feature_frame, pools):
        try:
            date_level_pool_mask_for_long_df = None
            from utils.dynamic_stock_pool import date_level_pool_mask_for_long_df
        except Exception:
            date_level_pool_mask_for_long_df = None
        if date_level_pool_mask_for_long_df is not None:
            return date_level_pool_mask_for_long_df(
                feature_frame["date"], feature_frame["code"], pools
            )
        # Fallback for cloud bundles after strip_package_imports removes `utils.*`.
        if not pools:
            return np.zeros(len(feature_frame), dtype=bool)
        parsed_dates = pd.DatetimeIndex(
            pd.to_datetime(feature_frame["date"], errors="coerce")
        ).normalize()
        if parsed_dates.tz is not None:
            parsed_dates = parsed_dates.tz_localize(None)
        code_values = feature_frame["code"].astype(str)
        pool_items = sorted(
            ((pd.to_datetime(key).normalize(), set(members or ())) for key, members in pools.items()),
            key=lambda item: item[0],
        )
        mask = np.zeros(len(feature_frame), dtype=bool)
        for idx, (start_dt, members) in enumerate(pool_items):
            if not members:
                continue
            in_window = parsed_dates >= start_dt
            if idx + 1 < len(pool_items):
                in_window = in_window & (parsed_dates < pool_items[idx + 1][0])
            in_members = code_values.isin(members).to_numpy(dtype=bool)
            mask |= np.asarray(in_window, dtype=bool) & in_members
        return mask

    def _calculate_from_prepared_features(self, feature_frame):
        if feature_frame.empty:
            return pd.DataFrame()
        feature_frame = _align_feature_frame_grid(
            feature_frame.replace([np.inf, -np.inf], np.nan),
            calendar=self._resolve_trading_calendar(),
        )
        if feature_frame.empty:
            return pd.DataFrame()

        pools = getattr(self, "monthly_stock_pools", None)
        if pools is None:
            pools = getattr(self, "stock_pools_by_period", None)
        in_pool = None
        if pools is not None:
            in_pool = pd.Series(
                self._date_level_pool_mask(feature_frame, pools),
                index=feature_frame.index,
                dtype=bool,
            )

        features = {{name: feature_frame[name] for name in {sorted(specs)!r} if name in feature_frame.columns}}
        missing = set({sorted(specs)!r}) - set(features)
        if missing:
            self.logger.warning("Symbolic factor missing features: %s", sorted(missing))
            return pd.DataFrame()

        namespace = runtime_namespace(
            features,
            feature_frame["date"],
            feature_frame["code"],
            in_pool=in_pool,
        )
        try:
            values = {runtime_expression_code}
        except Exception as exc:
            self.logger.error("Symbolic expression evaluation failed: %s", exc)
            return pd.DataFrame()

        if np.isscalar(values):
            values = pd.Series(float(values), index=feature_frame.index)
        else:
            values = pd.Series(values, index=feature_frame.index)
        values = values.replace([np.inf, -np.inf], np.nan)
        if in_pool is not None and bool(getattr(self, "use_dynamic_pool", False)):
            values = values.where(in_pool)

        result = pd.DataFrame({{
            "date": feature_frame["date"],
            "code": feature_frame["code"],
            "factor": values,
        }}).dropna(subset=["date", "code"])
        if result.empty:
            return pd.DataFrame()
        factor_df = result.pivot(index="date", columns="code", values="factor").sort_index()
        factor_df = factor_df[(factor_df.index >= pd.to_datetime(self.start_date)) & (factor_df.index <= pd.to_datetime(self.end_date))]
        return factor_df

    def calculate_factor(self, data):
        feature_frame = _prepare_feature_frame(
            data, uses_intraday={uses_intraday!r}, align_grid=False
        )
        if feature_frame.empty:
            return pd.DataFrame()
        return self._calculate_from_prepared_features(feature_frame)
'''
