"""Fail-closed disk cache for Causal Gate v2 verification evidence."""
from __future__ import annotations

import abc, ast, collections.abc, contextvars, datetime, enum, functools, hashlib, importlib.util, inspect, json, logging, math, os, re, sys, sysconfig
import tempfile, time, types, typing, zoneinfo
try:
    import _abc
except ImportError:
    _abc = None
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import MISSING as _DC_MISSING, asdict, fields as dc_fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils import pit_replay
from utils.contracts.factor_contract import effective_factor_contract
from utils.data_revision import capture_factor_inputs, normalize_factor_inputs
from utils.data_store import SideChannelDbReadError, forbidden_factor_db_read
from utils.dynamic_stock_pool import StockFilter
from utils.factor_base import FactorBase
from utils.factor_core import intraday_streaming, slot_execution_mode
from utils.factor_core.cache import factor_core_source_hashes
from utils.factor_core.execution import REBALANCE_POOL_SPEC_HOOK_ERRORS, validate_rebalance_pool_spec
from utils.market_db.identity import slot_market_db_identity

logger = logging.getLogger(__name__)
_CACHE_SUBDIR, _CACHE_SCHEMA, _REPO_ROOT = "causal_gate_v2", "causal_gate_v2", Path(__file__).resolve().parents[2]
CUTOFF_SAMPLING_STRATEGY = "tail_boundary_v3"
_CORE_FILES = tuple(_REPO_ROOT / r for r in (
    "backtest_and_analysis/evaluation/causal_gate.py", "backtest_and_analysis/evaluation/causal_gate_cache.py",
    "utils/contracts/factor_contract.py", "utils/contracts/execution_result.py",
    "utils/pit.py", "utils/pit_replay.py", "utils/price_adjustment.py"))
_REPO_PREFIXES, _EXT_KEYS = ("utils", "slots", "backtest_and_analysis", "data_pipeline", "tools"), (
    "stdlib", "platstdlib", "purelib", "platlib")
_FRAMEWORK_RUNTIME_ATTRS = frozenset((
    "logger _uses_legacy_panel_adapter _ashare_panel universe_id slot_execution_mode last_slot_execution_mode "
    "db_connection factor_name start_date end_date stock_pool cache_dir use_dynamic_pool stock_filters "
    "max_stocks_per_month sort_by ascending rebalance_period_months rebalance_schedule pool_schedule "
    "fundamental_table price_table data_frequency analysis_mode session_view output_frequency label_config "
    "data_version session_calendar source_revision _frequency_route dynamic_pool_mode db_backend duckdb_path "
    "parquet_dir use_duckdb_cache duckdb_cache_size_mb data_bindings calendar_duckdb_path data_config_path "
    "source_policy _local_data_config _duckdb_adapter dynamic_pool_manager slot slot_id slot_config_hash "
    "pit_enabled pit_factor_column pit_window all_stocks stock_pools_by_period last_raw_data "
    "last_performance_metrics market_bars market_bar_grid instrument_metadata market_calendars calendar_hash "
    "rth_reference_calendar _require_causal_verification _warned_unverified_pit_replay _causal_gate_passed "
    "_causal_gate_price_scale_invariant _causal_gate_scope _causal_gate_unfiltered_union_verified "
    "_causal_gate_intraday_streaming _causal_gate_report "
    "_verified_prepared_chunk_sizes "
    "_slot_input_window _prefetched_slot_bar_reader _panel_cache_disabled _batch_shared_data").split())
_FACTOR_METHOD_ATTRS = (
    "calculate_factor", "_get_raw_data_for_factor", "_apply_pit_adjustment",
    "reduce_intraday_session", "calculate_daily_from_reduced",
    "_get_prepared_stock_chunk_spec", "_get_rebalance_pool_spec",
    "init_incremental_state", "step_incremental", "_get_cache_inputs",
    "get_factor_contract", "get_warmup_sessions")
_SCALAR_CONTRACT_ATTRS = (
    "calendar_hash rth_reference_calendar start_date end_date dynamic_pool_mode max_stocks_per_month "
    "sort_by ascending rebalance_period_months rebalance_schedule pool_schedule universe_id data_frequency "
    "output_frequency analysis_mode session_view pit_factor_column pit_window price_table fundamental_table "
    "data_bindings data_version db_backend source_policy label_config").split()
_WINDOW_FIELDS = frozenset({
    "gate_window_years", "effective_gate_window_years", "effective_gate_start_date",
    "effective_gate_end_date", "gate_window_expanded", "gate_window_expansion_reason",
})
_PAYLOAD_KEYS = frozenset({
    "window_digest",
    "cache_schema", "cache_key", "gate_result", "verified_prepared_chunk_sizes", "causal_gate_scope",
    "unfiltered_union_verified", "intraday_streaming_verified",
})
_CLASS_META_KEYS = frozenset("__module__ __doc__ __dict__ __weakref__ __annotations__ __firstlineno__ "
                             "__static_attributes__ __slots__ __abstractmethods__ _abc_impl".split())
_STDLIB_ABC_TYPES: dict[tuple[str, str], type] = {
    **{("collections.abc", name): getattr(collections.abc, name) for name in collections.abc.__all__},
    ("abc", "ABCMeta"): abc.ABCMeta,
}
_STDLIB_ABC_HOOKS: dict[type, Any] = {
    cls: cls.__dict__.get("__subclasshook__")
    for (mod, _), cls in _STDLIB_ABC_TYPES.items()
    if mod == "collections.abc"
}
_STDLIB_ABCMETA_CHECKS = (abc.ABCMeta.__instancecheck__, abc.ABCMeta.__subclasscheck__)
_DC_DUNDERS = frozenset("__init__ __repr__ __eq__ __ne__ __lt__ __le__ __gt__ __ge__ "
                        "__hash__ __setattr__ __delattr__".split())
_GATE_BOOL_KEYS = ("ok", "fast_path_requested", "fast_path_allowed", "historical_revision")
_GATE_STR_KEYS = ("schema_version status factor_name factor_class requested_mode candidate_mode "
                  "resolved_mode resolved_reason historical_revision_reason").split()
_GATE_TUPLE_KEYS = ("checks_performed", "truncation_cutoffs", "pit_sample_cutoffs")
_MISSING = object()


def _qname(v: Any) -> str:
    c = v if isinstance(v, type) else type(v)
    return f"{c.__module__}.{c.__qualname__}"


def _json_dumps(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(val: Any) -> str:
    raw = (val.read_bytes() if isinstance(val, Path) else
           val if isinstance(val, bytes) else _json_dumps(val).encode("utf-8"))
    return hashlib.sha256(raw).hexdigest()


def _is_repo_infra_file(path: Path) -> bool:
    return any(path.is_relative_to((_REPO_ROOT / p).resolve()) for p in _REPO_PREFIXES)


def _disk_source_path(obj: Any) -> Path | None:
    try:
        src = inspect.getsourcefile(obj)
    except (OSError, TypeError):
        return None
    return p if (src and not src.startswith("<") and (p := Path(src).resolve()).is_file()) else None


def _classify_py_path(path: Path) -> tuple[bool, Path | None]:
    is_ext = any(p in ("site-packages", "dist-packages") for p in path.parts) or any(
        (b := sysconfig.get_path(k)) and path.is_relative_to(Path(b).resolve()) for k in _EXT_KEYS)
    return (True, None) if (is_ext or path.suffix not in (".py", ".pyw")) else (
        (True, path) if path.is_file() else (False, None))


def _resolve_module_file(mod_name: str, mod_obj: types.ModuleType | None = None) -> tuple[bool, Path | None]:
    """Resolve a module to a local .py file, returning (False, None) for unpinned dynamic modules."""
    is_std = mod_name in sys.builtin_module_names or mod_name.split(".")[0] in sys.stdlib_module_names
    if (mod := mod_obj or sys.modules.get(mod_name)) is not None:
        if mfile := getattr(mod, "__file__", None):
            return _classify_py_path(Path(mfile).resolve())
        spec = getattr(mod, "__spec__", None)
        is_pkg = spec is not None and getattr(spec, "submodule_search_locations", None) is not None
        ok_o = getattr(spec, "origin", None) in ("built-in", "frozen", None) and (is_std or is_pkg)
        return (True, None) if ok_o else (False, None)
    if is_std:
        return True, None
    with suppress(ImportError, ValueError, AttributeError):
        origin = getattr(importlib.util.find_spec(mod_name), "origin", None)
        if origin and origin not in ("built-in", "frozen", "namespace"):
            return _classify_py_path(Path(origin).resolve())
    return True, None


_CURRENT_AST_BYTES: contextvars.ContextVar[tuple[str, str, bytes] | None] = contextvars.ContextVar(
    "_CURRENT_AST_BYTES", default=None,
)


def _is_repo_closure_target(path: Path, repo_root: Path) -> bool:
    if any(part in ("site-packages", "dist-packages", ".venv") for part in path.parts):
        return False
    if _is_repo_infra_file(path):
        return True
    return path.is_relative_to(repo_root) and _classify_py_path(path)[1] is not None


@functools.lru_cache(maxsize=4096)
def _parse_repo_infra_imports(resolved_path_str: str, content_sha256: str, package_name: str) -> tuple[str, ...]:
    """Extract normalized module names imported by an infra .py file, memoized by (path, sha256)."""
    staged = _CURRENT_AST_BYTES.get()
    if staged is not None and staged[0] == resolved_path_str and staged[1] == content_sha256:
        raw_bytes = staged[2]
    else:
        raw_bytes = Path(resolved_path_str).read_bytes()
        if _sha256(raw_bytes) != content_sha256:
            raise OSError(f"Concurrent file modification while parsing {resolved_path_str}")
    tree = ast.parse(raw_bytes.decode("utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                mods.extend(".".join(parts[:i]) for i in range(1, len(parts) + 1))
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level > 0:
                if not package_name:
                    continue
                segs = package_name.split(".")
                up = node.level - 1
                if up > len(segs):
                    continue
                prefix = ".".join(segs[: len(segs) - up])
                base = f"{prefix}.{base}" if (prefix and base) else (prefix or base)
            if base:
                parts = base.split(".")
                mods.extend(".".join(parts[:i]) for i in range(1, len(parts) + 1))
            for alias in node.names:
                if alias.name != "*":
                    mods.append(f"{base}.{alias.name}" if base else alias.name)
    return tuple(dict.fromkeys(mods))


def _collect_repo_infra_closure(seed_paths: Iterable[Path]) -> dict[str, str]:
    """Collect transitive in-repo .py SHA-256 digests via single-read static AST import BFS."""
    repo_root = _REPO_ROOT.resolve()
    search_roots = tuple(dict.fromkeys([
        repo_root,
        *(Path(sp or ".").resolve() for sp in sys.path if Path(sp or ".").is_dir()),
    ]))
    mod_cache: dict[str, Path | None] = {}

    def _resolve_mod(mod_name: str) -> Path | None:
        if mod_name in mod_cache:
            return mod_cache[mod_name]
        top = mod_name.split(".", 1)[0]
        if not mod_name or mod_name in sys.builtin_module_names or top in sys.stdlib_module_names:
            mod_cache[mod_name] = None
            return None
        parts = mod_name.split(".")
        found: Path | None = None
        for root in search_roots:
            for cand in (root.joinpath(*parts).with_suffix(".py"), root.joinpath(*parts, "__init__.py")):
                if cand.is_file():
                    resolved = cand.resolve()
                    found = resolved if _is_repo_closure_target(resolved, repo_root) else None
                    mod_cache[mod_name] = found
                    return found
        if (mod := sys.modules.get(mod_name)) is not None:
            mfile = getattr(mod, "__file__", None)
            if mfile and not str(mfile).startswith("<"):
                resolved = Path(mfile).resolve()
                if resolved.is_file() and _is_repo_closure_target(resolved, repo_root):
                    found = resolved
        mod_cache[mod_name] = found
        return found

    def _pkg_for(path: Path) -> str:
        if path.is_relative_to(repo_root):
            return ".".join(path.relative_to(repo_root).parts[:-1])
        parts: list[str] = []
        cur = path.parent
        while cur != cur.parent and (cur / "__init__.py").is_file():
            parts.append(cur.name)
            cur = cur.parent
        if parts:
            return ".".join(reversed(parts))
        for root in search_roots:
            if path.is_relative_to(root):
                return ".".join(path.relative_to(root).parts[:-1])
        return ""

    closure: dict[str, str] = {}
    visited: set[Path] = set()
    queue: deque[Path] = deque()
    for raw_seed in seed_paths:
        sp = Path(raw_seed).resolve()
        if _is_repo_closure_target(sp, repo_root):
            queue.append(sp)

    while queue:
        path = queue.popleft()
        if path in visited:
            continue
        visited.add(path)
        if not path.is_file():
            raise OSError(f"Missing repo infra file: {path}")
        raw_bytes = path.read_bytes()
        digest = _sha256(raw_bytes)
        key = path.relative_to(repo_root).as_posix() if path.is_relative_to(repo_root) else str(path)
        closure[key] = digest
        cur = path.parent
        while cur != cur.parent and cur != repo_root and (init_py := (cur / "__init__.py")).is_file():
            init_res = init_py.resolve()
            if _is_repo_closure_target(init_res, repo_root) and init_res not in visited:
                queue.append(init_res)
            cur = cur.parent
        pkg = _pkg_for(path)
        token = _CURRENT_AST_BYTES.set((str(path), digest, raw_bytes))
        try:
            imported_mods = _parse_repo_infra_imports(str(path), digest, pkg)
        finally:
            _CURRENT_AST_BYTES.reset(token)
        for mod_name in imported_mods:
            if (target := _resolve_mod(mod_name)) is not None and target not in visited:
                queue.append(target)
    return closure


def _resolve_module_attr(mod: types.ModuleType | None, qualname: Any) -> Any:
    """Resolve a dotted non-local qualname on a loaded module, returning _MISSING on failure."""
    if not isinstance(mod, types.ModuleType) or not isinstance(qualname, str) or not qualname or "<locals>" in qualname:
        return _MISSING
    obj: Any = mod
    for part in qualname.split("."):
        if (obj := getattr(obj, part, _MISSING)) is _MISSING:
            return _MISSING
    return obj


def _is_bound_external_type(cls: type, csrc: Path) -> bool:
    """Return True iff cls is genuinely bound to an installed stdlib/site-packages module."""
    if _is_repo_infra_file(csrc) or _classify_py_path(csrc) != (True, None):
        return False
    ma = getattr(cls, "__module__", None)
    if not isinstance(ma, str) or not ma:
        return False
    mod = sys.modules.get(ma)
    mfile = getattr(mod, "__file__", None) if isinstance(mod, types.ModuleType) else None
    if not mfile or str(mfile).startswith("<"):
        return False
    mpath = Path(mfile).resolve()
    if _is_repo_infra_file(mpath) or _classify_py_path(mpath) != (True, None) or _resolve_module_file(ma, mod) != (True, None):
        return False
    if _resolve_module_attr(mod, getattr(cls, "__qualname__", None)) is not cls:
        return False
    for raw_attr in cls.__dict__.values():
        fns = (
            (raw_attr.__func__,) if isinstance(raw_attr, (staticmethod, classmethod))
            else (raw_attr.fget, raw_attr.fset, raw_attr.fdel) if isinstance(raw_attr, property)
            else (raw_attr,)
        )
        for fn in fns:
            if isinstance(fn, types.FunctionType):
                cf = fn.__code__.co_filename
                if not cf or cf.startswith("<"):
                    return False
                cf_path = Path(cf).resolve()
                if _is_repo_infra_file(cf_path) or _classify_py_path(cf_path) != (True, None):
                    return False
    return True


def _is_bound_external_native_type(cls: type, csrc: Path) -> bool:
    """Return True iff cls is a bound external native/extension type with no Python methods."""
    if not _is_bound_external_type(cls, csrc):
        return False
    if bool(getattr(cls, "__flags__", 0) & (1 << 8)):
        return True
    return (
        not any(
            isinstance(v, (types.FunctionType, staticmethod, classmethod, property))
            for v in cls.__dict__.values()
        )
        and any(
            isinstance(
                v,
                (types.MethodDescriptorType, types.ClassMethodDescriptorType,
                 types.GetSetDescriptorType, types.MemberDescriptorType),
            )
            for k, v in cls.__dict__.items() if k not in _CLASS_META_KEYS
        )
    )


def _check_mro_not_orphan(cls: type, src: Path) -> bool:
    """Reject local factor MRO classes detached from their sys.modules binding."""
    if _is_repo_infra_file(src):
        return True
    mod = sys.modules.get(cls.__module__)
    mfile = getattr(mod, "__file__", None) if mod is not None else None
    if not mfile or str(mfile).startswith("<") or Path(mfile).resolve() != src:
        return False
    return _resolve_module_attr(mod, cls.__qualname__) is cls


_SCALAR_ENCODERS: tuple[tuple[Any, Callable[[Any], Any]], ...] = (
    ((type(None), str), lambda v: ["prim", type(v).__name__, v]), ((bool, np.bool_), lambda v: ["bool", bool(v)]),
    ((int, np.integer), lambda v: ["int", int(v)]), ((complex,), lambda v: ["complex", str(v)]),
    ((bytes, bytearray), lambda v: ["bytes", _sha256(bytes(v))]), ((Path,), lambda v: ["path", str(v)]),
    ((re.Pattern,), lambda v: ["regex", v.pattern, v.flags]),
    ((logging.Logger,), lambda v: ["logger", v.name]), ((types.ModuleType,), lambda v: ["module", v.__name__]),
)


def _encode_tzinfo(tz: datetime.tzinfo | None) -> list[Any]:
    if tz is None:
        return ["none"]
    tz_type = type(tz)
    if tz_type is datetime.timezone:
        return ["datetime.timezone", repr(tz)]
    if tz_type is zoneinfo.ZoneInfo:
        key = getattr(tz, "key", None)
        if not isinstance(key, str) or not key:
            raise TypeError("ZoneInfo without key cannot be stably cached")
        return ["zoneinfo.ZoneInfo", key]
    tz_mod = getattr(tz_type, "__module__", "") or ""
    tz_qual = getattr(tz_type, "__qualname__", "") or ""
    if tz_mod == "pytz" and tz_qual == "UTC" and getattr(tz, "zone", None) == "UTC":
        return ["pytz.UTC"]
    if tz_mod == "pytz" and tz_qual == "_FixedOffset" and type(getattr(tz, "_minutes", None)) is int:
        return ["pytz._FixedOffset", tz._minutes]
    if tz_mod == "pytz.tzfile":
        zone = getattr(tz, "zone", None)
        if isinstance(zone, str) and zone and tz_qual == zone:
            return [
                "pytz.tzfile",
                zone,
                repr(getattr(tz, "_utcoffset", None)),
                repr(getattr(tz, "_dst", None)),
                getattr(tz, "_tzname", None),
            ]
    raise TypeError(f"Unsupported custom tzinfo type: {tz_type.__qualname__}")


def _encode_temporal_scalar(val: Any) -> list[Any] | None:
    if val is pd.NaT:
        return ["pd_nat"]
    val_type = type(val)
    if val_type is pd.Timestamp:
        if pd.isna(val):
            return ["pd_nat"]
        return ["pd_ts", str(val), val.unit, int(val.asm8.view("i8")), int(val.fold), _encode_tzinfo(val.tzinfo)]
    if val_type in (datetime.datetime, datetime.date, datetime.time, datetime.timedelta):
        if val_type in (datetime.datetime, datetime.time):
            return ["dt", val_type.__name__, repr(val), _encode_tzinfo(val.tzinfo)]
        return ["dt", val_type.__name__, repr(val)]
    return None


class _LiveFingerprinter:
    """Deterministic recursive fingerprint of loaded factor classes, helpers, and callables."""

    def __init__(
        self, factor: Any, helper_hashes: dict[str, str], on_local_module: Callable[[str], None] | None = None,
    ) -> None:
        self.factor, self.helper_hashes, self._on_local_module, self._active, self.infra_files = (
            factor, helper_hashes, on_local_module, {}, set(),
        )

    def _abc_registration_state(self, root: type) -> list[Any]:
        seen, stack, reg_fps, hook_fps = set(), [root], set(), set()
        while stack:
            cls = stack.pop()
            if cls in seen:
                continue
            seen.add(cls)
            if cls in _STDLIB_ABC_HOOKS and cls.__dict__.get("__subclasshook__") is not _STDLIB_ABC_HOOKS[cls]:
                raise TypeError(f"Mutated stdlib ABC __subclasshook__ cannot be cached: {cls.__qualname__}")
            if _abc is not None:
                try:
                    raw_reg = _abc._get_dump(cls)[0]
                except TypeError as exc:
                    raise TypeError(f"Unable to inspect ABC registration state for {cls.__qualname__}") from exc
            else:
                raw_reg = getattr(cls, "_abc_registry", None)
            if raw_reg is None:
                raise TypeError(f"Unable to inspect ABC registration state for {cls.__qualname__}")
            for entry in raw_reg:
                target = entry() if callable(entry) else entry
                if target is None:
                    continue
                tsrc = _disk_source_path(target)
                if tsrc is not None and _is_bound_external_native_type(target, tsrc):
                    reg_fps.add(_sha256(self._pinned_ref("type", target.__module__, target.__qualname__, None)))
                    continue
                if (tsrc is None and bool(getattr(target, "__flags__", 0) & (1 << 9))
                        and _resolve_module_attr(
                            sys.modules.get(getattr(target, "__module__", "")),
                            getattr(target, "__qualname__", None),
                        ) is not target):
                    raise TypeError(f"Dynamic ABC virtual subclass cannot be cached: {target.__qualname__}")
                reg_fps.add(_sha256(self.fingerprint(target)))
            if cls is not root and "__subclasshook__" in cls.__dict__ and cls not in _STDLIB_ABC_HOOKS:
                csrc = _disk_source_path(cls)
                if csrc is None or not _is_bound_external_type(cls, csrc):
                    hook_fps.add(_sha256(self.fingerprint(cls)))
            stack.extend(cls.__subclasses__())
        return [sorted(reg_fps), sorted(hook_fps)]

    def _pinned_ref(self, kind: str, mod_name: str, qname: str, path: Path | None) -> list[Any]:
        if path is None:
            return [f"ext_{kind}", f"{mod_name}.{qname}"]
        self.infra_files.add(path)
        self.helper_hashes[str(path)] = (digest := _sha256(path))
        return [f"repo_infra_{kind}", f"{mod_name}.{qname}", digest]

    def fingerprint_class(self, cls: type) -> dict[str, Any]:
        is_dc = is_dataclass(cls)
        pl: dict[str, Any] = {
            "name": _qname(cls),
            "bases": [self.fingerprint(b) for b in cls.__bases__],
            "attrs": {k: self.fingerprint(v, allow_dc_synthetic=(is_dc and k in _DC_DUNDERS))
                      for k, v in cls.__dict__.items() if k not in _CLASS_META_KEYS},
        }
        if type(cls) is not type:
            pl["meta"] = self.fingerprint(type(cls))
        if "__slots__" in cls.__dict__:
            pl["slots"] = self.fingerprint(cls.__dict__["__slots__"])
        if is_dc:
            pl["dc"] = [repr(getattr(cls, "__dataclass_params__", None)), [
                [f.name, repr(f.type),
                 *(["missing"] if x is _DC_MISSING else self.fingerprint(x) for x in (f.default, f.default_factory))]
                for f in dc_fields(cls)]]
        return pl

    def fingerprint(self, val: Any, *, allow_dc_synthetic: bool = False) -> Any:
        if val is Ellipsis or val is pd.NA:
            return ["sentinel", repr(val)]
        if (t_enc := _encode_temporal_scalar(val)) is not None:
            return t_enc
        for types_t, enc in _SCALAR_ENCODERS:
            if isinstance(val, types_t):
                return enc(val)
        if isinstance(val, (float, np.floating)):
            fv = float(val)
            return ["float", "nan" if math.isnan(fv) else ("+inf" if fv > 0 else "-inf") if math.isinf(fv) else fv]
        if isinstance(val, enum.Enum):
            return ["enum", _qname(val), val.name, self.fingerprint(val.value)]
        mod_t = getattr(type(val), "__module__", "")
        if (val is typing.Any or isinstance(val, (types.GenericAlias, types.UnionType, typing.TypeVar))
                or mod_t in ("typing", "__future__")):
            return ["meta_type", mod_t, repr(val)]
        if (oid := id(val)) in self._active:
            return ["__cycle__", type(val).__qualname__, self._active[oid]]
        self._active[oid] = len(self._active)
        try:
            return self._fp_compound(val, allow_dc_synthetic=allow_dc_synthetic)
        finally:
            self._active.pop(oid, None)

    def _fp_compound(self, val: Any, *, allow_dc_synthetic: bool = False) -> Any:
        fp = self.fingerprint
        if isinstance(val, np.ndarray):
            raw = (np.ascontiguousarray(val).view(np.uint8).tobytes() if val.dtype != object
                   else _json_dumps([fp(x) for x in val.flat]).encode("utf-8"))
            return ["ndarray", str(val.dtype), list(val.shape), _sha256(raw)]
        if isinstance(val, (pd.DataFrame, pd.Series, pd.Index)):
            from utils.data_revision import frame_digest
            return ["pd", type(val).__name__, frame_digest(val if isinstance(val, pd.DataFrame) else val.to_frame())]
        if is_dataclass(val) and not isinstance(val, type):
            fnames = {f.name for f in dc_fields(val)}
            extra = {k: fp(v) for k, v in (getattr(val, "__dict__", {}) or {}).items() if k not in fnames}
            return ["dataclass", fp(type(val)), [[f.name, fp(getattr(val, f.name))] for f in dc_fields(val)], extra]
        if isinstance(val, (list, tuple, set, frozenset)):
            return [type(val).__name__, [fp(v) for v in val]
                    if isinstance(val, (list, tuple)) else sorted(_sha256(fp(v)) for v in val)]
        if type(val) is slice:
            return ["slice", fp(val.start), fp(val.stop), fp(val.step)]
        if isinstance(val, Mapping):
            return ["mapping", sorted(([fp(k), fp(v)] for k, v in val.items()), key=_sha256)]
        if hasattr(val, "py_func") and isinstance(val.py_func, types.FunctionType):
            return ["numba", _qname(val), fp(val.py_func), fp(getattr(val, "targetoptions", None))]
        for cls_t, enc in (
            ((staticmethod, classmethod), lambda v: [type(v).__name__, fp(v.__func__)]),
            ((property,), lambda v: ["property", fp(v.fget), fp(v.fset), fp(v.fdel)]),
            ((functools.partial,), lambda v: ["partial", fp(v.func), fp(v.args), fp(v.keywords)]),
        ):
            if isinstance(val, cls_t):
                return enc(val)
        if isinstance(val, types.MethodType):
            if isinstance(val.__self__, type):
                return ["bound_classmethod", fp(val.__self__), fp(val.__func__)]
            if val.__self__ is not self.factor:
                raise TypeError(f"Bound method with non-factor __self__: {val}")
            return ["bound_method", fp(val.__func__)]
        if isinstance(val, types.CodeType):
            if val.co_filename and not val.co_filename.startswith("<"):
                ok, lp = _classify_py_path(Path(val.co_filename).resolve())
                if not ok:
                    raise TypeError(f"Missing disk source for code object: {val.co_filename}")
                if lp is not None:
                    self.helper_hashes[str(lp)] = _sha256(lp)
                    if _is_repo_infra_file(lp):
                        self.infra_files.add(lp)
            elif not allow_dc_synthetic:
                raise TypeError(f"Dynamic non-disk code object cannot be cached: {val.co_qualname}")
            return ["code", val.co_code.hex(), list(val.co_names), list(val.co_varnames), list(val.co_freevars),
                    list(val.co_cellvars), val.co_argcount, val.co_posonlyargcount, val.co_kwonlyargcount,
                    val.co_flags, fp(val.co_consts)]
        if isinstance(val, types.FunctionType):
            w, fmod = getattr(val, "__wrapped__", None), getattr(val, "__module__", None)
            if isinstance(fmod, str) and fmod and self._on_local_module is not None:
                self._on_local_module(fmod)
            if (fsrc := _disk_source_path(val)) is not None and _is_repo_infra_file(fsrc):
                return self._pinned_ref("function", fmod or "", val.__qualname__, fsrc)
            cells = [fp(c.cell_contents) if hasattr(c, "cell_contents") else ["__empty__"]
                     for c in (val.__closure__ or ())]
            return ["function", fp(val.__code__, allow_dc_synthetic=allow_dc_synthetic),
                    fp(val.__defaults__), fp(val.__kwdefaults__), cells, fp(w) if w is not None else None]
        if (type(val).__module__ == "functools"
                and isinstance(wrapped := getattr(val, "__wrapped__", None), types.FunctionType)
                and (wsrc := _disk_source_path(wrapped)) is not None and _is_repo_infra_file(wsrc)):
            return self._pinned_ref(
                "callable", getattr(wrapped, "__module__", "") or "", getattr(wrapped, "__qualname__", ""), wsrc)
        if isinstance(val, types.WrapperDescriptorType):
            owner = getattr(val, "__objclass__", None)
            if not isinstance(owner, type):
                raise TypeError(f"Unsupported wrapper descriptor without __objclass__: {val!r}")
            owner_mod = getattr(owner, "__module__", None) or ""
            return [
                "wrapper_descriptor",
                self.fingerprint(owner),
                owner_mod,
                getattr(val, "__qualname__", getattr(val, "__name__", "")),
                getattr(val, "__name__", ""),
            ]
        is_stateless_c = isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, np.ufunc)) and (
            getattr(val, "__self__", None) is None or isinstance(val.__self__, (types.ModuleType, type)))
        if isinstance(val, type) or is_stateless_c:
            ma = getattr(val, "__module__", None) or (
                val.__self__.__name__ if isinstance(getattr(val, "__self__", None), types.ModuleType) else "")
            if isinstance(val, type) and (csrc := _disk_source_path(val)) is not None:
                if _is_repo_infra_file(csrc):
                    return self._pinned_ref("type", ma, val.__qualname__, csrc)
                if (
                    _classify_py_path(csrc) == (True, None)
                    and val.__qualname__ == val.__name__
                    and _STDLIB_ABC_TYPES.get((ma, val.__name__)) is val
                    and getattr(collections.abc if ma == "collections.abc" else abc, val.__name__, None) is val
                ):
                    if (abc.ABCMeta.__instancecheck__, abc.ABCMeta.__subclasscheck__) != _STDLIB_ABCMETA_CHECKS:
                        raise TypeError("Mutated abc.ABCMeta checks cannot be cached")
                    ref = self._pinned_ref("type", ma, val.__qualname__, None)
                    if ma == "abc":
                        return ref
                    return ["stdlib_abc", ref, self._abc_registration_state(val)]
                is_imm_ext_c = bool(getattr(val, "__flags__", 0) & (1 << 8)) and _classify_py_path(csrc)[1] is None
                if not (is_imm_ext_c or _is_bound_external_native_type(val, csrc)):
                    if (local_path := _classify_py_path(csrc)[1]) is not None:
                        self.helper_hashes[str(local_path)] = _sha256(local_path)
                    if ma and self._on_local_module is not None:
                        self._on_local_module(ma)
                    return ["local_type", self.fingerprint_class(val)]
            ok, mp = _resolve_module_file(ma)
            kind = "type" if isinstance(val, type) else "callable"
            if ok and (mp is None or (kind == "callable" and _is_repo_infra_file(mp))):
                return self._pinned_ref(
                    kind, ma, getattr(val, "__qualname__", getattr(val, "__name__", type(val).__qualname__)), mp)
        raise TypeError(f"Unsupported live object in factor/helper namespace: {type(val).__qualname__}")


def _collect_local_helpers_for_modules(
    start_modules: list[str], fp: _LiveFingerprinter,
) -> tuple[dict[str, str], dict[str, Any], dict[str, bool]] | None:
    """Collect local .py helper hashes, verify stale stamps/bindings, and fingerprint module namespaces."""
    helper_hashes, mod_impls, import_loaded, visited = fp.helper_hashes, {}, {}, set()
    infra_seeds: set[Path] = set(fp.infra_files)
    queue: list[str] = list(dict.fromkeys(start_modules))

    def _rec(tname: str, tmod: types.ModuleType | None = None) -> tuple[bool, Path | None]:
        if not tname:
            return True, None
        ok, p = _resolve_module_file(tname, tmod)
        if ok and p is not None:
            helper_hashes[str(p)] = _sha256(p)
            if _is_repo_infra_file(p):
                infra_seeds.add(p)
            else:
                import_loaded[tname] = tname in sys.modules
                if tname in sys.modules and tname not in visited:
                    queue.append(tname)
        return ok, p

    def _on_mod(m: str) -> None:
        if not _rec(m)[0]:
            raise TypeError(f"Unresolvable local module: {m}")

    prev_cb = fp._on_local_module
    fp._on_local_module = _on_mod
    try:
        while queue:
            if not (mod_name := queue.pop(0)) or mod_name in visited:
                continue
            visited.add(mod_name)
            mod = sys.modules.get(mod_name)
            mfile = getattr(mod, "__file__", None) if mod is not None else None
            if not mfile or str(mfile).startswith("<") or not (mpath := Path(mfile).resolve()).is_file():
                return None
            if _is_repo_infra_file(mpath):
                infra_seeds.add(mpath)
                continue
            disk_sha = _sha256(mpath)
            if (load_sha := getattr(mod, "__factor_source_sha256__", None)) is not None and load_sha != disk_sha:
                return None
            helper_hashes[str(mpath)], mvars = disk_sha, vars(mod)
            for val in list(mvars.values()):
                is_m = isinstance(val, types.ModuleType)
                pyf = getattr(val, "py_func", None) if not is_m else None
                src_m = (val.__name__ if is_m else pyf.__module__ if isinstance(pyf, types.FunctionType)
                         else getattr(val, "__module__", None))
                if isinstance(src_m, str) and (is_m or src_m != mod_name) and not _rec(src_m, val if is_m else None)[0]:
                    return None
            mod_impls[mod_name] = {k: fp.fingerprint(v) for k, v in mvars.items()
                                   if k == "__getattr__" or not (k.startswith("__") and k.endswith("__"))}
            try:
                tree = ast.parse(mpath.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError):
                return None
            pkg, is_infra = getattr(mod, "__package__", None) or "", _is_repo_infra_file(mpath)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(not _rec(a.name)[0] for a in node.names):
                    return None
                if not isinstance(node, ast.ImportFrom) or (node.level > 0 and not pkg):
                    continue
                base = node.module or ""
                if node.level > 0:
                    with suppress(ImportError, ValueError):
                        base = importlib.util.resolve_name("." * node.level + base, pkg)
                ok_b, bpath = _rec(base)
                if base and not ok_b:
                    return None
                tmod = sys.modules.get(base) if base else None
                chk = tmod is not None and bpath is not None and not _is_repo_infra_file(bpath)
                for a in (x for x in node.names if x.name != "*"):
                    sub = f"{base}.{a.name}" if base else a.name
                    if (sub in sys.modules or not is_infra) and not _rec(sub)[0]:
                        return None
                    if chk and (bnd := a.asname or a.name) in mvars and (
                        (sym := getattr(tmod, a.name, _MISSING)) is _MISSING or sym is not mvars[bnd]
                    ):
                        return None
        infra_seeds.update(fp.infra_files)
        try:
            helper_hashes.update(_collect_repo_infra_closure(infra_seeds))
        except (OSError, SyntaxError, UnicodeDecodeError):
            return None
        return helper_hashes, mod_impls, import_loaded
    finally:
        fp._on_local_module = prev_cb


def _collect_factor_sources(factor: Any) -> tuple[dict[str, Any], _LiveFingerprinter] | None:
    core = {str(p.relative_to(_REPO_ROOT)): _sha256(p) for p in _CORE_FILES if p.is_file()}
    if len(core) != len(_CORE_FILES):
        return None
    core["utils/factor_core/*"] = _sha256(factor_core_source_hashes(_REPO_ROOT / "utils" / "factor_base.py"))
    core_seeds = [*_CORE_FILES, _REPO_ROOT / "utils" / "factor_base.py",
                  *sorted((_REPO_ROOT / "utils" / "factor_core").glob("*.py"))]
    try:
        core["repo_infra_closure"] = _collect_repo_infra_closure(core_seeds)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    inst_vars, mro_mods = getattr(factor, "__dict__", {}), []
    fp = _LiveFingerprinter(factor, {}, mro_mods.append)
    mro_hashes, mro_impls, scan_mods = [], [], []

    def _add_m(ns: Mapping[str, Any], prefix: str) -> bool:
        for n in _FACTOR_METHOD_ATTRS:
            if callable(o := ns.get(n)):
                if (ms := _disk_source_path(o)) is None:
                    return False
                mro_hashes.append((f"{prefix}.{n}", _sha256(ms)))
                if _is_repo_infra_file(ms):
                    fp.infra_files.add(ms)
        return True

    for cls in (c for c in type(factor).__mro__ if c is not object):
        if (src := _disk_source_path(cls)) is None or not _check_mro_not_orphan(cls, src):
            return None
        mro_hashes.append((_qname(cls), _sha256(src)))
        if not _add_m(vars(cls), f"method:{cls.__qualname__}"):
            return None
        if _is_repo_infra_file(src):
            fp.infra_files.add(src)
        else:
            mro_impls.append(fp.fingerprint_class(cls))
            if cls is not FactorBase and cls.__module__:
                scan_mods.append(cls.__module__)
    if (slot := getattr(factor, "slot", None)) is not None:
        for obj in (slot, getattr(slot, "bar_feed", None), getattr(slot, "universe", None),
                    getattr(slot, "aux_features", None)):
            if obj is not None and (sp := _disk_source_path(type(obj))) is not None and _is_repo_infra_file(sp):
                fp.infra_files.add(sp)
    if not _add_m(inst_vars, "instance_method"):
        return None
    if not (c := _collect_local_helpers_for_modules([*scan_mods, *mro_mods], fp)):
        return None
    live = {"mro_classes": mro_impls, "modules": c[1], "import_loaded": c[2],
            "instance_methods": {k: fp.fingerprint(inst_vars[k])
                                 for k in _FACTOR_METHOD_ATTRS if callable(inst_vars.get(k))}}
    return {"core": core, "mro": mro_hashes, "helpers": c[0], "live_impl": live}, fp


_WARNED_MISSING_CACHE_REVISION: set[str] = set()


def _warn_missing_cache_revision(
    entries: Any, *, adapter: Any = None, factor: Any = None, conn: Any = None,
) -> None:
    if not isinstance(entries, (tuple, list)):
        return
    for entry in entries:
        if not (isinstance(entry, (tuple, list)) and len(entry) == 3):
            continue
        name, path, gen = entry
        if isinstance(gen, str) and gen.strip():
            continue
        db_target: str | None = None
        if isinstance(path, str) and path.strip() and path.strip() != ":memory:":
            db_target = str(Path(path).resolve())
        elif name == "main":
            dp = getattr(adapter, "duckdb_path", None) or getattr(factor, "duckdb_path", None)
            if isinstance(dp, (str, Path)) and str(dp).strip() and str(dp).strip() != ":memory:":
                db_target = str(Path(dp).resolve())
        dedup_key = f"path:{db_target}" if db_target else f"mem:{name}:{id(conn)}"
        if dedup_key in _WARNED_MISSING_CACHE_REVISION:
            continue
        if len(_WARNED_MISSING_CACHE_REVISION) >= 512:
            _WARNED_MISSING_CACHE_REVISION.clear()
        _WARNED_MISSING_CACHE_REVISION.add(dedup_key)
        db_hint = db_target or "<db>"
        logger.warning(
            "Skipping causal_gate_v2 cache: DuckDB catalog %r (%s) is missing meta.cache_revision; "
            "initialize it with `python -m utils.data_revision --database %s`",
            name,
            db_hint,
            db_hint,
        )


def _resolve_reliable_data_revision(factor: Any, slot: Any) -> tuple[Any, Any, Any] | None:
    return slot_execution_mode.resolve_reliable_data_revision(
        factor,
        slot,
        on_missing_revision=lambda raw, *, adapter, conn: _warn_missing_cache_revision(
            raw, adapter=adapter, factor=factor, conn=conn
        ),
    )


def _canonical_json_value(val: Any, *, allow_df: bool = False) -> Any:
    if val is None or isinstance(val, str):
        return val
    if (t_enc := _encode_temporal_scalar(val)) is not None:
        return t_enc
    if isinstance(val, (bool, np.bool_, int, np.integer)):
        return bool(val) if isinstance(val, (bool, np.bool_)) else int(val)
    if isinstance(val, (float, np.floating)):
        if not math.isfinite(fv := float(val)):
            raise TypeError("Non-finite float cannot be stably cached")
        return fv
    if isinstance(val, (list, tuple)):
        return [type(val).__name__, [_canonical_json_value(v, allow_df=allow_df) for v in val]]
    if isinstance(val, Mapping):
        if any(not isinstance(k, str) for k in val):
            raise TypeError("Mapping keys must be strings")
        return {"__dict__": {k: _canonical_json_value(v, allow_df=allow_df) for k, v in val.items()}}
    if allow_df and isinstance(val, pd.DataFrame):
        from utils.data_revision import frame_digest
        return ["dataframe", frame_digest(val)]
    raise TypeError(f"Unserializable custom attribute type: {type(val).__qualname__}")


def _capture_factor_params_and_attrs(factor: Any) -> tuple[Any, dict[str, Any]] | None:
    cls, declared = type(factor), None
    if "_get_cache_inputs" in vars(cls):
        with forbidden_factor_db_read(factor):
            declared = capture_factor_inputs(factor)
        if declared is None:
            return None
    elif getattr(cls, "_get_cache_inputs", None) is not FactorBase._get_cache_inputs:
        with forbidden_factor_db_read(factor):
            raw_in = factor._get_cache_inputs()
        if raw_in is None:
            return None
        declared = normalize_factor_inputs(raw_in)
    allow_df, idict = (declared is not None), getattr(factor, "__dict__", None)
    extra = {k: _canonical_json_value(v, allow_df=allow_df)
             for k, v in (idict.items() if isinstance(idict, Mapping) else ()) if k not in _FRAMEWORK_RUNTIME_ATTRS}
    for base in (b for b in cls.__mro__ if b is not object and "__slots__" in b.__dict__):
        rs = base.__dict__["__slots__"]
        for sn in ((rs,) if isinstance(rs, str) else rs):
            if not isinstance(sn, str):
                raise TypeError(f"Unsupported __slots__ entry on {base.__qualname__}")
            attr = f"_{base.__name__.lstrip('_')}{sn}" if (sn.startswith("__") and not sn.endswith("__")) else sn
            if sn not in ("__dict__", "__weakref__") and attr not in _FRAMEWORK_RUNTIME_ATTRS:
                sv = getattr(factor, attr, _MISSING)
                extra[f"__slot__:{attr}"] = (["__unset_slot__"] if sv is _MISSING
                                             else _canonical_json_value(sv, allow_df=allow_df))
    return declared, extra


def _serialize_filters_and_prep(
    factor: Any, fp: _LiveFingerprinter,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    filters = []
    for c in getattr(factor, "stock_filters", None) or []:
        if type(c) is not StockFilter:
            raise TypeError("stock_filters must contain StockFilter instances")
        in_set = c.operator in {"in", "not_in"} and isinstance(c.value, (set, frozenset))
        filters.append({"field": c.field, "operator": c.operator,
                        "value": sorted(c.value, key=_json_dumps) if in_set else c.value})
    if not (gs := getattr(factor, "_get_prepared_stock_chunk_spec", None)) or not callable(gs):
        return filters, None
    with forbidden_factor_db_read(factor):
        sp = gs()
    if sp is None:
        return filters, None
    if not isinstance(sp, tuple) or len(sp) != 4:
        raise TypeError("Invalid prepared stock chunk spec")
    ps, cs = (_disk_source_path(sp[i]) if callable(sp[i]) else None for i in (0, 1))
    if ps is None or cs is None:
        raise TypeError("Prepared chunk callbacks must have disk source files")
    before_infra = set(fp.infra_files)
    prep_live, calc_live = fp.fingerprint(sp[0]), fp.fingerprint(sp[1])
    prep_seeds = [*(p for p in (ps, cs) if _is_repo_infra_file(p)), *(fp.infra_files - before_infra)]
    prep_closure = _collect_repo_infra_closure(prep_seeds) if prep_seeds else None
    return filters, {"mode": sp[2], "min_total_rows": int(sp[3]), "prep_sha256": _sha256(ps),
                     "calc_sha256": _sha256(cs), "prep_live": prep_live, "calc_live": calc_live,
                     "infra_closure": prep_closure}


def extract_rebalance_pool_spec(factor: Any) -> dict[str, Any] | None:
    """Invoke and validate factor._get_rebalance_pool_spec() under the DB read guard."""
    try:
        with forbidden_factor_db_read(factor):
            has_attr = hasattr(factor, "_get_rebalance_pool_spec")
            if not isinstance(factor, FactorBase) and not has_attr:
                return None
            get_spec = getattr(factor, "_get_rebalance_pool_spec", None)
            if not callable(get_spec):
                raise ValueError("Invalid rebalance pool spec hook")
            spec = get_spec()
            if spec is None:
                return None
            return validate_rebalance_pool_spec(spec)
    except SideChannelDbReadError:
        raise
    except REBALANCE_POOL_SPEC_HOOK_ERRORS as exc:
        raise ValueError(f"Invalid rebalance pool spec: {exc}") from exc


def build_causal_gate_cache_key(
    factor: Any, *, schema_version: str, requested_mode: str, candidate_mode: str, n_truncations: int,
    n_pit_samples: int, seed: int, rtol: float, atol: float, on_failure: str, chunk_size: int | None,
    has_pit_fallback: bool, has_rev: bool, rev_reason: str,
    causal_gate_window_years: float | str | None = None,
    gate_start_date: str | None = None, gate_end_date: str | None = None,
) -> str | None:
    """Build deterministic fail-closed cache key for Causal Gate v2, or return None to skip."""
    try:
        slot = getattr(factor, "slot", None)
        collected, rev_parts, captured = (
            _collect_factor_sources(factor), _resolve_reliable_data_revision(factor, slot),
            _capture_factor_params_and_attrs(factor),
        )
        if collected is None or rev_parts is None or captured is None:
            return None
        (sources, fp), (conn_rev, explicit_rev, slot_fp), (declared_inputs, extra_attrs) = (
            collected, rev_parts, captured
        )
        all_s, pools = getattr(factor, "all_stocks", None), getattr(factor, "stock_pools_by_period", None)
        dyn, sp_pool = bool(getattr(factor, "use_dynamic_pool", False)), getattr(factor, "stock_pool", None)
        adapter = getattr(factor, "_duckdb_adapter", None) or getattr(getattr(slot, "bar_feed", None), "adapter", None)
        d_cfg = (adapter.data_config.as_dict() if adapter is not None
                 else (factor._get_local_data_config().as_dict() if getattr(factor, "db_connection", None) is not None
                       and hasattr(factor, "_get_local_data_config") else None))
        eng = getattr(factor, "INCREMENTAL_ENGINE", None)
        if eng is not None and (not is_dataclass(eng) or isinstance(eng, type)):
            raise TypeError(f"Unsupported INCREMENTAL_ENGINE type: {type(eng).__qualname__}")
        filters, prep_spec = _serialize_filters_and_prep(factor, fp)
        rebal_spec = extract_rebalance_pool_spec(factor)
        _ch = lambda c: None if c is None else (
            c.calendar_hash if hasattr(c, "calendar_hash") else {k: v.calendar_hash for k, v in c.items()}
        )
        slot_cal_hash = _ch(getattr(slot, "calendar", None))
        raw_cal_hash = getattr(factor, "calendar_hash", None)
        norm_cal_hash = (
            None
            if (isinstance(raw_cal_hash, Mapping) and isinstance(slot_cal_hash, str)
                and raw_cal_hash and set(raw_cal_hash.values()) == {slot_cal_hash})
            else raw_cal_hash
        )
        slot_rth = getattr(getattr(slot, "calendar", None), "rth_reference_calendar", None)
        raw_rth = getattr(factor, "rth_reference_calendar", None)
        norm_rth = (
            None
            if (isinstance(raw_rth, Mapping) and isinstance(slot_rth, str)
                and raw_rth and set(raw_rth.values()) == {slot_rth})
            else raw_rth
        )
        all_norm = None if all_s is None else (sorted(all_s) if (dyn or pools is not None) else list(all_s))
        pools_norm = (
            {str(k): (sorted(v) if isinstance(v, (set, frozenset)) else list(v))
             for k, v in sorted(pools.items(), key=lambda kv: str(kv[0]))}
            if isinstance(pools, Mapping) else pools
        )
        causal_scope = slot_execution_mode.build_causal_gate_scope(factor)
        data_contract = {
            **{k: (norm_cal_hash if k == "calendar_hash"
                   else norm_rth if k == "rth_reference_calendar"
                   else getattr(factor, k, None))
               for k in _SCALAR_CONTRACT_ATTRS},
            **{k: v if (v := getattr(factor, k, None)) is not None else getattr(slot, k, None)
               for k in ("slot_id", "slot_config_hash")},
            **{k: str(Path(p).resolve()) if (p := getattr(factor, k, None)) is not None else None
               for k in ("duckdb_path", "parquet_dir")},
            "market_db_identity": slot_market_db_identity(slot) if slot is not None else {},
            "source_revision": conn_rev, "explicit_source_revision": explicit_rev, "slot_data_fingerprint": slot_fp,
            "causal_gate_scope": causal_scope,
            "slot_calendar_hash": slot_cal_hash,
            "factor_calendar_hash": _ch(getattr(factor, "session_calendar", None)),
            "stock_pool_hash": _sha256(list(sp_pool) if sp_pool is not None else None),
            "all_stocks_hash": _sha256(all_norm), "stock_pools_by_period_hash": _sha256(pools_norm),
            "use_dynamic_pool": dyn, "pit_enabled": bool(getattr(factor, "pit_enabled", False)),
            "stock_filters": filters, "factor_contract": effective_factor_contract(factor).as_cache_dict(),
            "warmup_sessions": pit_replay.resolve_warmup_sessions(factor),
            "data_access": d_cfg, "slot_adjustment_policy": getattr(slot, "adjustment_policy", None),
            "uses_factor_adjusted_pricing": slot_execution_mode.uses_factor_adjusted_pricing(factor),
            "supports_pit_replay_fallback": has_pit_fallback, "has_historical_revision": has_rev,
            "historical_revision_reason": rev_reason,
            "bar_grid": bool(getattr(getattr(factor, "_frequency_route", None), "bar_grid", False))}
        is_i2d = intraday_streaming.is_intraday_to_daily_bar_slot(factor)
        from .causal_gate import _gate_windows, _normalize_gate_years

        years = _normalize_gate_years(causal_gate_window_years)
        if gate_start_date is None or gate_end_date is None:
            initial = _gate_windows(factor, years)[0]
            gate_start_date, gate_end_date = initial.start, initial.end
        gate_params = {
            "causal_gate_window_years": years, "gate_start_date": gate_start_date, "gate_end_date": gate_end_date,
            "factor_name": str(getattr(factor, "factor_name", type(factor).__name__)), "factor_class": _qname(factor),
            "requested_mode": requested_mode, "candidate_mode": candidate_mode, "n_truncations": int(n_truncations),
            "n_pit_samples": int(n_pit_samples), "seed": int(seed),
            "cutoff_sampling_strategy": CUTOFF_SAMPLING_STRATEGY,
            "rtol": float(rtol), "atol": float(atol),
            "on_failure": on_failure, "chunk_size": int(chunk_size) if chunk_size is not None else None,
            **{k: getattr(factor, k, None) for k in ("CAUSAL_VECTORIZED", "OUTPUT_FREQUENCY")},
            "MIN_REQUIRED_ROWS": int(getattr(type(factor), "MIN_REQUIRED_ROWS", 0) or 0),
            "STOCK_CHUNK_INDEPENDENT": type(factor).__dict__.get("STOCK_CHUNK_INDEPENDENT", None),
            "INCREMENTAL_ENGINE": {"type": _qname(eng), **asdict(eng)} if eng is not None else None,
            "intraday_two_stage": intraday_streaming.factor_supports_two_stage_intraday(factor) if is_i2d else False,
            "intraday_chunk_sessions": intraday_streaming.resolve_intraday_chunk_sessions(factor) if is_i2d else None,
            "intraday_overlap_sessions": intraday_streaming.resolve_overlap_sessions(factor) if is_i2d else None,
            "prepared_chunk_spec": prep_spec, "rebalance_pool_spec": rebal_spec,
            "declared_inputs": declared_inputs, "instance_attrs": extra_attrs}
        return _sha256({
            "schema_version": schema_version, "sources": sources, "data_contract": data_contract,
            "gate_params": gate_params, "runtime": [list(sys.version_info[:2]), pd.__version__, np.__version__]})
    except (TypeError, ValueError, OverflowError, OSError) as exc:
        logger.debug("Causal gate cache disabled (fail-closed): %s", exc)
        return None


_COMPARISON_KEYS = ("effective_truncation_comparisons", "effective_pit_comparisons")
_RUNTIME_KEYS = ("use_cache", "cache_hit", "resolved_cache_dir", "effective_cache_paths")
_NEW_KEYS = {*_COMPARISON_KEYS, *_RUNTIME_KEYS, "adjustment_policy"}
_OPT_KEYS = frozenset({"probe_comparisons", "gate_warmup_sessions", "gate_calendar"})
_PROBE_ENTRY_KEYS = frozenset({
    "passed", "comparisons", "valid_finite_count", "nan_mismatch_count", "max_abs_diff", "failure_reason",
})


def _valid_probe_comparisons(probes: Any) -> bool:
    if not isinstance(probes, dict):
        return False
    for name, row in probes.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(row, dict) or set(row) != _PROBE_ENTRY_KEYS:
            return False
        if type(row["passed"]) is not bool:
            return False
        for k in ("comparisons", "valid_finite_count", "nan_mismatch_count"):
            if type(row[k]) is not int or row[k] < 0:
                return False
        md = row["max_abs_diff"]
        if md is not None and (type(md) is bool or not isinstance(md, (int, float)) or not math.isfinite(float(md))):
            return False
        fr = row["failure_reason"]
        if fr is not None and not isinstance(fr, str):
            return False
    return True


def _valid_comparisons(rows: Any, cutoffs: list[str]) -> bool:
    if not isinstance(rows, list) or len(rows) != len(cutoffs):
        return False
    for row, cutoff in zip(rows, cutoffs):
        if not isinstance(row, dict) or set(row) != {"cutoff", "completed", "valid_finite_count", "skipped_reason"}:
            return False
        count, reason = row["valid_finite_count"], row["skipped_reason"]
        if row["cutoff"] != cutoff or type(count) is not int or count < 0 or row["completed"] is not (count > 0):
            return False
        if count and reason is not None:
            return False
        if not count and (not isinstance(reason, str) or not reason.strip()):
            return False
    return True


def _validate_cached_scope(
    stored_scope: Any, expected_scope: Mapping[str, str] | None, *, causal_passed: bool | None,
) -> dict[str, str] | None | object:
    """Validate persisted 6-key causal_gate_scope against current expected_scope (fail-closed)."""
    if causal_passed is not True or expected_scope is None:
        return None if stored_scope is None else _MISSING
    if not isinstance(stored_scope, dict) or set(stored_scope.keys()) != set(slot_execution_mode.CAUSAL_GATE_SCOPE_KEYS):
        return _MISSING
    for key in slot_execution_mode.CAUSAL_GATE_SCOPE_KEYS:
        val = stored_scope.get(key)
        if not isinstance(val, str) or not val.strip() or val != expected_scope.get(key):
            return _MISSING
    return dict(stored_scope)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key in causal gate cache: {key!r}")
        obj[key] = val
    return obj


def _window_digest(cache_key: str, evidence: Mapping[str, Any]) -> str:
    return _sha256([cache_key, {key: evidence[key] for key in _WINDOW_FIELDS},
                    evidence.get("gate_warmup_sessions"), evidence.get("gate_calendar")])


def load_causal_gate_cache(
    cache_dir: str | Path, cache_key: str, *, validate_evidence_fn: Callable[[Mapping[str, Any]], None],
    result_cls: type, started: float, require_prepared_chunks: bool = False,
    expected_scope: Mapping[str, str] | None = None,
) -> tuple[Any, list[int] | None, dict[str, str] | None, bool | None] | None:
    """Load and validate cached Causal Gate v2 evidence; return None on any mismatch or corruption."""
    if not (target := Path(cache_dir) / _CACHE_SUBDIR / f"{cache_key}.json").is_file():
        return None
    try:
        pl = json.loads(target.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
        fields = set(result_cls.__dataclass_fields__)
        g = pl.get("gate_result") if isinstance(pl, dict) else None
        if (not isinstance(pl, dict) or set(pl.keys()) != _PAYLOAD_KEYS or pl.get("cache_schema") != _CACHE_SCHEMA
                or pl.get("cache_key") != cache_key or not isinstance(g, dict)
                or (set(g) - _OPT_KEYS) not in (fields - _OPT_KEYS, fields - _OPT_KEYS - _NEW_KEYS)):
            return None
        if "probe_comparisons" in g and not _valid_probe_comparisons(g["probe_comparisons"]):
            return None
        if pl["window_digest"] != _window_digest(cache_key, g):
            return None
        validate_evidence_fn(g)
        if "adjustment_policy" in g:
            if g["adjustment_policy"] is not None and not isinstance(g["adjustment_policy"], str):
                return None
            for key, cutoffs in zip(_COMPARISON_KEYS, ("truncation_cutoffs", "pit_sample_cutoffs")):
                if not _valid_comparisons(g[key], g[cutoffs]):
                    return None
                g[key] = tuple(g[key])
            # Runtime paths and hits belong to this invocation, never to the writer.
            for key in _RUNTIME_KEYS:
                del g[key]
        validated_scope = _validate_cached_scope(
            pl["causal_gate_scope"], expected_scope, causal_passed=g["causal_passed"],
        )
        if validated_scope is _MISSING:
            return None
        unfiltered_union_verified = pl["unfiltered_union_verified"]
        if unfiltered_union_verified is not None and type(unfiltered_union_verified) is not bool:
            return None
        if unfiltered_union_verified is True and (g["causal_passed"] is not True or validated_scope is None):
            return None
        intraday_streaming_verified = pl["intraday_streaming_verified"]
        if intraday_streaming_verified is not None:
            intraday_streaming_verified = intraday_streaming.validate_intraday_streaming_proof(intraday_streaming_verified)
            if intraday_streaming_verified is None or g["causal_passed"] is not True or validated_scope is None:
                return None
        cs, samples, max_diff, reason = (
            pl["verified_prepared_chunk_sizes"], g["mismatched_samples"], g["max_abs_diff"], g["failure_reason"])
        ok_num = lambda v, nn=False: (type(v) is not bool and isinstance(v, (int, float))
                                      and math.isfinite(float(v)) and (not nn or float(v) >= 0))
        if ((cs is not None and (not isinstance(cs, list) or any(type(v) is not int for v in cs)))
                or (g["causal_passed"] is True and require_prepared_chunks and cs is None)
                or any(not isinstance(g[k], bool) for k in _GATE_BOOL_KEYS)
                or any(g[k] is not None and type(g[k]) is not bool
                       for k in ("causal_passed", "price_scale_invariant"))
                or any(not isinstance(g[k], str) for k in _GATE_STR_KEYS)
                or any(not isinstance(v := g[k], list) or any(not isinstance(s, str) for s in v)
                       for k in _GATE_TUPLE_KEYS) or not isinstance(samples, list)
                or any(not isinstance(x, dict) for x in samples) or type(g["seed"]) is not int
                or not ok_num(g["elapsed_sec"], True) or (max_diff is not None and not ok_num(max_diff))
                or (reason is not None and not isinstance(reason, str))):
            return None
        return result_cls(**{
            **g, **{k: tuple(g[k]) for k in _GATE_TUPLE_KEYS}, "mismatched_samples": tuple(samples),
            "max_abs_diff": (float(max_diff) if max_diff is not None else None),
            "elapsed_sec": time.perf_counter() - started}), cs, validated_scope, unfiltered_union_verified, intraday_streaming_verified
    except (OSError, ValueError, TypeError, KeyError, OverflowError, json.JSONDecodeError) as exc:
        logger.debug("Ignoring invalid causal gate cache %s: %s", target, exc)
        return None


def save_causal_gate_cache(
    cache_dir: str | Path, cache_key: str, result: Any, *,
    verified_prepared_chunk_sizes: list[int] | None = None,
    causal_gate_scope: Mapping[str, str] | None = None,
    unfiltered_union_verified: bool | None = None,
    intraday_streaming_verified: Mapping[str, Any] | None = None,
) -> None:
    """Atomically persist validated Causal Gate v2 evidence via fsync + os.replace."""
    subdir, tmp_path = Path(cache_dir) / _CACHE_SUBDIR, None
    target = subdir / f"{cache_key}.json"
    try:
        evidence = result.to_dict()
        serialized = _json_dumps({
            "window_digest": _window_digest(cache_key, evidence),
            "cache_schema": _CACHE_SCHEMA, "cache_key": cache_key,
            "gate_result": evidence, "verified_prepared_chunk_sizes": verified_prepared_chunk_sizes,
            "causal_gate_scope": (dict(causal_gate_scope) if causal_gate_scope is not None else None),
            "unfiltered_union_verified": (bool(unfiltered_union_verified) if unfiltered_union_verified is not None else None),
            "intraday_streaming_verified": (dict(intraday_streaming_verified) if intraday_streaming_verified is not None else None),
        })
        subdir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_key}.", suffix=".tmp", dir=subdir)
        tmp_path = Path(tmp_name)
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except OSError:
            with suppress(OSError):
                os.close(fd)
            raise
        with handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Failed to save causal gate cache %s: %s", target, exc)
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
