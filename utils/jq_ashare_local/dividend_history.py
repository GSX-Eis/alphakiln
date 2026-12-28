"""Dividend disclosures become visible on the day after publication.

Events are partitioned deterministically by explicit ``event_id`` when present,
otherwise by ``(stock_code, report_date, bonus_type_bucket)`` with a causal
per-bucket lifecycle state machine. Implemented or cancelled events enter a
closed state and cannot be overwritten by later undated proposals.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import duckdb
import pandas as pd

from .panel import table_columns


@dataclass(frozen=True)
class DividendHistoryResult:
    frame: pd.DataFrame
    source_table: str
    history_coverage: str


@dataclass
class _EventSlot:
    slot_id: int
    state: str  # "open" | "closed"
    ex_date: Any
    board_pub: Any
    shareholders_pub: Any
    impl_pub: Any
    last_pub_date: Any
    cancel_pub: Any = None
    pending_raw_ex: Any = None
    ambiguous_closed_at: Any = None

    def update(
        self, vis_board: Any, vis_sh: Any, vis_impl: Any, eff: Any,
        *, vis_ex: Any = None, vis_cancel: Any = None, close: bool = False,
    ) -> None:
        if vis_ex is not None:
            self.ex_date = vis_ex
            self.pending_raw_ex = None
        if vis_board is not None and self.board_pub is None:
            self.board_pub = vis_board
        if vis_sh is not None and self.shareholders_pub is None:
            self.shareholders_pub = vis_sh
        if vis_impl is not None and self.impl_pub is None:
            self.impl_pub = vis_impl
        if vis_cancel is not None and self.cancel_pub is None:
            self.cancel_pub = vis_cancel
        if close:
            self.state = "closed"
        self.last_pub_date = eff


_STAGE_FIELDS = {
    "board_plan_pub_date": ("board_plan_bonusnote",),
    "shareholders_plan_pub_date": ("shareholders_plan_bonusnote",),
    "implementation_pub_date": ("implementation_bonusnote", "a_registration_date", "a_bonus_date"),
    "bonus_cancel_pub_date": (),
}

_INTERNAL_COLS = frozenset({
    "_snapshot_row", "_raw_ex", "_event_bucket", "_explicit_event_id",
    "_vis_board", "_vis_sh",
    "_is_cancelled", "_is_last_pub", "_tie_source_record_id", "_tie_version_key",
    "_stage_id", "_combined_stage",
})


def _clean(value: Any) -> Any:
    return None if pd.isna(value) else value


def _tie_key(row: dict[str, Any]) -> tuple[int, int, int, Any, str]:
    src = _clean(row["_tie_source_record_id"])
    ver = _clean(row["_tie_version_key"])
    return (
        int(bool(row["_is_cancelled"])),
        int(bool(row["_is_last_pub"])),
        int(src is not None),
        src if src is not None else -1,
        "" if ver is None else str(ver),
    )


def _anchors_compatible(slot: _EventSlot, vis_board: Any, vis_sh: Any) -> bool:
    return (
        (vis_board is None or slot.board_pub is None or slot.board_pub == vis_board)
        and (vis_sh is None or slot.shareholders_pub is None or slot.shareholders_pub == vis_sh)
    )


def _ex_compatible(slot: _EventSlot, raw_ex: Any) -> bool:
    slot_ex = slot.ex_date if slot.ex_date is not None else slot.pending_raw_ex
    return raw_ex is None or slot_ex is None or slot_ex == raw_ex


def _match_open_anchor(
    open_undated: list[_EventSlot], vis_board: Any, vis_sh: Any,
) -> tuple[_EventSlot | None, bool, list[_EventSlot]]:
    """Match an open undated slot strictly by shared board/shareholders anchor."""
    if not open_undated or (vis_board is None and vis_sh is None):
        return None, False, []
    checks = []
    if vis_board is not None and vis_sh is not None:
        checks.append([
            s for s in open_undated
            if s.board_pub == vis_board and s.shareholders_pub == vis_sh
        ])
    checks.append([
        s for s in open_undated
        if _anchors_compatible(s, vis_board, vis_sh) and (
            (vis_board is not None and s.board_pub == vis_board)
            or (vis_sh is not None and s.shareholders_pub == vis_sh)
        )
    ])
    for group in checks:
        if len(group) == 1:
            return group[0], False, []
        if len(group) > 1:
            return None, True, group
    return None, False, []


def _match_closed_ex(
    slots: list[_EventSlot], vis_ex: Any, vis_board: Any, vis_sh: Any, vis_impl: Any, vis_cancel: Any,
) -> tuple[_EventSlot | None, bool]:
    """Match a closed slot by visible ex-date only when anchors are compatible."""
    if vis_ex is None:
        return None, False
    candidates = [
        s for s in slots
        if s.state == "closed" and s.ex_date == vis_ex and _anchors_compatible(s, vis_board, vis_sh)
    ]
    if len(candidates) <= 1:
        return (candidates[0] if candidates else None), False
    exact = [
        s for s in candidates
        if (vis_board is not None and s.board_pub == vis_board)
        or (vis_sh is not None and s.shareholders_pub == vis_sh)
        or (vis_impl is not None and s.impl_pub == vis_impl)
        or (vis_cancel is not None and s.cancel_pub == vis_cancel)
    ]
    if len(exact) == 1:
        return exact[0], False
    return None, True


def _match_closed_identity(
    slots: list[_EventSlot], vis_ex: Any, vis_board: Any, vis_sh: Any, vis_impl: Any, vis_cancel: Any,
) -> _EventSlot | None:
    """Match a closed slot by explicit identity without conflicting ex-dates."""
    candidates = [
        s for s in slots
        if s.state == "closed"
        and (vis_ex is None or s.ex_date is None)
        and _anchors_compatible(s, vis_board, vis_sh)
        and (vis_cancel is None or s.cancel_pub is None or s.cancel_pub == vis_cancel)
        and (
            (vis_board is not None and s.board_pub == vis_board)
            or (vis_sh is not None and s.shareholders_pub == vis_sh)
            or (vis_impl is not None and s.impl_pub == vis_impl)
            or (vis_cancel is not None and s.cancel_pub == vis_cancel)
        )
    ]
    return candidates[0] if len(candidates) == 1 else None


def _emit_slot_rows(
    winners_by_slot: dict[tuple[int, Any], dict[str, Any]],
    closed_at: dict[int, Any] | None = None,
) -> list[tuple[int, Any, dict[str, Any]]]:
    by_slot: dict[int, list[dict[str, Any]]] = {}
    for (slot_id, _), row in winners_by_slot.items():
        by_slot.setdefault(slot_id, []).append(row)
    out: list[tuple[int, Any, dict[str, Any]]] = []
    for slot_id in sorted(by_slot):
        slot_rows = sorted(by_slot[slot_id], key=lambda r: r["effective_pub_date"])
        term = closed_at.get(slot_id) if closed_at else None
        for idx, row in enumerate(slot_rows):
            nxt = slot_rows[idx + 1]["effective_pub_date"] if idx + 1 < len(slot_rows) else (term if term is not None else pd.NaT)
            out.append((slot_id, nxt, row))
    return out


def _assign_bucket_slots(rows: list[dict[str, Any]], source: str) -> tuple[list[tuple[int, Any, dict[str, Any]]], bool]:
    """Run causal event-slot assignment and per-slot deduplication inside one Layer-1 bucket."""
    if source == "dividend_events":
        winners: dict[tuple[int, Any], dict[str, Any]] = {}
        for row in rows:
            key = (int(row["_snapshot_row"]), row["effective_pub_date"])
            if key not in winners or _tie_key(row) > _tie_key(winners[key]):
                winners[key] = row
        return _emit_slot_rows(winners), False

    rows.sort(key=lambda r: (
        r["effective_pub_date"],
        0 if _clean(r["a_ex_dividend_date"]) is not None else 1,
        0 if (_clean(r["implementation_pub_date"]) is not None
              or _clean(r["bonus_cancel_pub_date"]) is not None) else 1,
        0 if not r["_combined_stage"] else 1,
        0 if (r["_combined_stage"] and _clean(r["_raw_ex"]) is not None) else 1,
        -(int(_clean(r["board_plan_pub_date"]) is not None)
          + int(_clean(r["shareholders_plan_pub_date"]) is not None)),
        int(r["_stage_id"]),
        str(_clean(r["_tie_version_key"]) or ""),
    ))

    slots: list[_EventSlot] = []
    winners_by_slot: dict[tuple[int, Any], dict[str, Any]] = {}
    ambiguous = False

    def _new_slot(
        state: str, ex_date: Any, board_pub: Any, sh_pub: Any, impl_pub: Any, eff: Any,
        *, cancel_pub: Any = None, pending_raw_ex: Any = None,
    ) -> _EventSlot:
        slot = _EventSlot(
            len(slots), state, ex_date, board_pub, sh_pub, impl_pub, eff,
            cancel_pub=cancel_pub, pending_raw_ex=pending_raw_ex,
        )
        slots.append(slot)
        return slot

    for row in rows:
        eff = row["effective_pub_date"]
        vis_ex, raw_ex = _clean(row["a_ex_dividend_date"]), _clean(row["_raw_ex"])
        vis_board, vis_sh = _clean(row["board_plan_pub_date"]), _clean(row["shareholders_plan_pub_date"])
        vis_impl, vis_cancel = _clean(row["implementation_pub_date"]), _clean(row["bonus_cancel_pub_date"])
        closes_event = (vis_ex is not None) or (vis_impl is not None) or (vis_cancel is not None)

        target: _EventSlot | None = None
        is_ambig = False
        ambig_cands: list[_EventSlot] = []
        open_slots = [s for s in slots if s.state == "open"]

        if closes_event:
            # 1. Open slot sharing an explicit visible board/shareholders anchor.
            open_anchor_cands = [s for s in open_slots if _ex_compatible(s, vis_ex)]
            target, is_ambig, ambig_cands = _match_open_anchor(open_anchor_cands, vis_board, vis_sh)
            # 2. Open combined-stage slot whose deferred raw_ex is now visibly disclosed.
            if target is None and not is_ambig and vis_ex is not None:
                open_ex = [
                    s for s in open_slots
                    if s.pending_raw_ex == vis_ex and _anchors_compatible(s, vis_board, vis_sh)
                ]
                if len(open_ex) == 1:
                    target = open_ex[0]
                elif len(open_ex) > 1:
                    is_ambig, ambig_cands = True, open_ex
            # 3. Closed slot with exact visible ex-dividend date and compatible anchors.
            if target is None and not is_ambig:
                target, is_ambig = _match_closed_ex(slots, vis_ex, vis_board, vis_sh, vis_impl, vis_cancel)
            # 4. Closed slot sharing explicit identity (supplemental ex-date or anchor cancellation).
            if target is None and not is_ambig:
                target = _match_closed_identity(slots, vis_ex, vis_board, vis_sh, vis_impl, vis_cancel)
            # 5. Unique open undated slot in bucket; >1 compatible open slots is ambiguous.
            open_undated = [s for s in open_slots if s.ex_date is None and s.pending_raw_ex is None]
            if target is None and not is_ambig and open_undated:
                if len(open_undated) == 1:
                    if _anchors_compatible(open_undated[0], vis_board, vis_sh):
                        target = open_undated[0]
                elif any(_anchors_compatible(s, vis_board, vis_sh) for s in open_undated):
                    is_ambig, ambig_cands = True, open_undated

            if target is not None:
                target.update(vis_board, vis_sh, vis_impl, eff, vis_ex=vis_ex, vis_cancel=vis_cancel, close=True)
            else:
                if is_ambig:
                    ambiguous = True
                    # Close ambiguous open proposals at this cutoff without mis-linking or double-counting.
                    for cand in ambig_cands:
                        cand.state = "closed"
                        cand.ambiguous_closed_at = eff
                target = _new_slot(
                    "closed", vis_ex, vis_board, vis_sh, vis_impl, eff,
                    cancel_pub=vis_cancel, pending_raw_ex=None if vis_ex is not None else raw_ex,
                )
        else:
            # Proposal stage (board or shareholders, vis_ex=None): match only by visible anchors.
            same_day = [
                s for s in slots
                if s.last_pub_date == eff
                and _anchors_compatible(s, vis_board, vis_sh)
                and _ex_compatible(s, raw_ex)
                and (
                    (vis_board is not None and s.board_pub == vis_board)
                    or (vis_sh is not None and s.shareholders_pub == vis_sh)
                )
            ]
            if len(same_day) == 1:
                target = same_day[0]
            else:
                open_compat = [s for s in open_slots if _ex_compatible(s, raw_ex)]
                target, is_ambig, ambig_cands = _match_open_anchor(open_compat, vis_board, vis_sh)
                if target is None and not is_ambig and vis_sh is not None and vis_board is None:
                    board_only = [s for s in open_slots if s.shareholders_pub is None]
                    if len(board_only) == 1:
                        target = board_only[0]
                    elif len(board_only) > 1:
                        is_ambig, ambig_cands = True, board_only
            if target is not None:
                target.update(vis_board, vis_sh, None, eff)
            else:
                if is_ambig:
                    ambiguous = True
                    for cand in ambig_cands:
                        cand.state = "closed"
                        cand.ambiguous_closed_at = eff
                target = _new_slot("open", None, vis_board, vis_sh, None, eff, pending_raw_ex=raw_ex)

        key = (target.slot_id, eff)
        if key not in winners_by_slot or _tie_key(row) > _tie_key(winners_by_slot[key]):
            winners_by_slot[key] = row

    closed_at = {s.slot_id: s.ambiguous_closed_at for s in slots if s.ambiguous_closed_at is not None}
    return _emit_slot_rows(winners_by_slot, closed_at), ambiguous


def dividend_timeline(
    connection: duckdb.DuckDBPyConnection, end_date: date, stocks: list[str] | None = None,
) -> DividendHistoryResult:
    """Read changes with publication bounds (effective_pub_date, next_pub_date]."""
    source = "dividend_events_history"
    try:
        columns = table_columns(connection, source)
    except duckdb.CatalogException:
        source = "dividend_events"
        columns = table_columns(connection, source)
        coverage = "snapshot_fallback"
    else:
        try:
            gap = connection.execute("SELECT legacy_history_gap FROM meta.dividend_plan_migration").fetchone()
        except duckdb.CatalogException:
            gap = None
        coverage = "recorded_versions" if gap and not gap[0] else "legacy_history_gap"

    # Legacy snapshots may omit optional clocks or even the event key.
    defaults = {name: "DATE" for name in _STAGE_FIELDS}
    defaults.update(source_record_id="BIGINT", version_key="VARCHAR", report_date="DATE",
                    a_ex_dividend_date="DATE", dividend_ratio="DOUBLE", transfer_ratio="DOUBLE")
    extra = "".join(f", NULL::{dtype} AS {name}" for name, dtype in defaults.items() if name not in columns)
    clocks = ", ".join(_STAGE_FIELDS)
    bucket_expr = (
        "coalesce(nullif(trim(CAST(bonus_type AS VARCHAR)), ''), '__UNSPECIFIED__')"
        if "bonus_type" in columns else "'__UNSPECIFIED__'"
    )
    explicit_id_expr = (
        "nullif(trim(CAST(event_id AS VARCHAR)), '')"
        if "event_id" in columns else "NULL::VARCHAR"
    )
    mask = []
    for clock, fields in _STAGE_FIELDS.items():
        for field in (clock, *fields):
            if field == clock or field in columns:
                mask.append(f"IF({clock} <= effective_pub_date, {field}, NULL) AS {field}")
    for field in ("source_record_id", "version_key", "plan_progress"):
        if field in columns:
            mask.append(f"IF(last_pub = effective_pub_date, {field}, NULL) AS {field}")
    mask.append("visible_ex AS a_ex_dividend_date")

    # A cancellation carrying only a zeroed payout is not evidence of a prior payment.
    zeroed = ""
    if "bonus_amount_rmb" in columns:
        zeroed = """AND NOT coalesce(bonus_cancel_pub_date > effective_pub_date
                                    AND bonus_amount_rmb = 0 AND board_plan_pub_date IS NULL
                                    AND shareholders_plan_pub_date IS NULL, false)"""

    params: list[Any] = [end_date]
    where = ""
    if stocks is not None:
        where = "WHERE stock_code IN (SELECT unnest(?))"
        params.insert(0, stocks)
    # Resolve repeated clocks per bucket and visible proposal anchors before causal slot matching.
    # Prefer a standalone disclosure, then the earliest version of each later stage.
    freeze = "" if source == "dividend_events" else """
        QUALIFY (last_pub = effective_pub_date OR NOT bool_or(
            last_pub = effective_pub_date AND a_ex_dividend_date IS NULL
        ) OVER (PARTITION BY stock_code, report_date, _event_bucket, _explicit_event_id,
                             _vis_board, _vis_sh, _stage_id, effective_pub_date))
        AND row_number() OVER (
            PARTITION BY stock_code, report_date, _event_bucket, _explicit_event_id,
                         a_ex_dividend_date, _vis_board, _vis_sh, _stage_id, effective_pub_date
            ORDER BY (last_pub = effective_pub_date) DESC,
                     IF(shareholders_plan_pub_date > effective_pub_date,
                        shareholders_plan_pub_date, NULL) ASC NULLS FIRST,
                     IF(implementation_pub_date > effective_pub_date,
                        implementation_pub_date, NULL) ASC NULLS FIRST,
                     bonus_cancel_pub_date ASC NULLS FIRST,
                     source_record_id DESC NULLS LAST, version_key DESC
        ) = 1
    """
    staged = connection.execute(f"""
        WITH raw AS (
            SELECT *{extra},
                   row_number() OVER () AS _snapshot_row,
                   {bucket_expr} AS _event_bucket,
                   {explicit_id_expr} AS _explicit_event_id
            FROM {source} {where}
        ), stages AS (
            SELECT *, greatest({clocks}) AS last_pub, unnest([{clocks}]) AS effective_pub_date,
                   generate_subscripts([{clocks}], 1) AS _stage_id
            FROM raw
        ), visible AS (
            SELECT *,
                   IF(implementation_pub_date > effective_pub_date, NULL, a_ex_dividend_date) AS visible_ex,
                   a_ex_dividend_date AS _raw_ex,
                   IF(board_plan_pub_date <= effective_pub_date, board_plan_pub_date, NULL) AS _vis_board,
                   IF(shareholders_plan_pub_date <= effective_pub_date, shareholders_plan_pub_date, NULL) AS _vis_sh,
                   coalesce(bonus_cancel_pub_date <= effective_pub_date, false) AS _is_cancelled,
                   (last_pub = effective_pub_date) AS _is_last_pub,
                   source_record_id AS _tie_source_record_id,
                   version_key AS _tie_version_key,
                   (last_pub > effective_pub_date) AS _combined_stage
            FROM stages
            WHERE effective_pub_date < ?::DATE {zeroed}
            {freeze}
        )
        SELECT * EXCLUDE (visible_ex, last_pub)
               REPLACE ({", ".join(mask)})
        FROM visible
    """, params).fetchdf()

    public_cols = [c for c in staged.columns if c not in _INTERNAL_COLS]
    if staged.empty:
        empty = staged[public_cols].copy()
        empty["next_pub_date"] = pd.Series(dtype="datetime64[ns]")
        return DividendHistoryResult(empty, source, coverage)

    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in staged.to_dict("records"):
        explicit_id = _clean(record["_explicit_event_id"])
        if source == "dividend_events":
            bkey: tuple[Any, ...] = ("snapshot", int(record["_snapshot_row"]))
        elif explicit_id is not None:
            bkey = ("event_id", _clean(record["stock_code"]), explicit_id)
        else:
            bkey = (
                "bucket",
                _clean(record["stock_code"]),
                _clean(record["report_date"]),
                record["_event_bucket"],
            )
        buckets.setdefault(bkey, []).append(record)

    combined_any = False
    ambiguous_any = False
    assembled: list[dict[str, Any]] = []
    for bkey, group_rows in buckets.items():
        if bkey[0] == "event_id":
            # Explicit event_id partitions deterministically without lifecycle guessing.
            winners: dict[Any, dict[str, Any]] = {}
            for row in group_rows:
                eff = row["effective_pub_date"]
                prev = winners.get(eff)
                if prev is None or _tie_key(row) > _tie_key(prev):
                    winners[eff] = row
            ordered = [winners[eff] for eff in sorted(winners)]
            for idx, row in enumerate(ordered):
                nxt = ordered[idx + 1]["effective_pub_date"] if idx + 1 < len(ordered) else pd.NaT
                combined_any = combined_any or bool(row["_combined_stage"])
                assembled.append({
                    **{c: row[c] for c in public_cols},
                    "next_pub_date": nxt,
                    "_sort_bucket": str(bkey),
                    "_slot_order": 0,
                })
            continue
        assigned, is_ambig = _assign_bucket_slots(group_rows, source)
        ambiguous_any = ambiguous_any or is_ambig
        for slot_id, nxt, row in assigned:
            combined_any = combined_any or bool(row["_combined_stage"])
            assembled.append({
                **{c: row[c] for c in public_cols},
                "next_pub_date": nxt,
                "_sort_bucket": str(bkey),
                "_slot_order": slot_id,
            })

    frame = pd.DataFrame(assembled)
    for col in public_cols:
        if col in staged.columns:
            try:
                frame[col] = frame[col].astype(staged[col].dtype)
            except (TypeError, ValueError):
                pass
    frame["next_pub_date"] = pd.to_datetime(frame["next_pub_date"])
    frame = frame.sort_values(
        ["stock_code", "report_date", "a_ex_dividend_date", "effective_pub_date", "_sort_bucket", "_slot_order"],
        kind="mergesort",
        na_position="last",
    ).drop(columns=["_sort_bucket", "_slot_order"]).reset_index(drop=True)

    if ambiguous_any:
        coverage = "ambiguous_event_link"
    elif combined_any and coverage == "recorded_versions":
        coverage = "combined_stage_gap"
    return DividendHistoryResult(frame, source, coverage)


def read_dividend_events_asof(
    connection: duckdb.DuckDBPyConnection, asof_date: date,
) -> DividendHistoryResult:
    """Return one visible state per event on signal day D (publication date < D)."""
    result = dividend_timeline(connection, asof_date)
    frame = result.frame
    visible = frame.loc[frame.next_pub_date.isna()].drop(columns="next_pub_date").reset_index(drop=True)
    return DividendHistoryResult(visible, result.source_table, result.history_coverage)
