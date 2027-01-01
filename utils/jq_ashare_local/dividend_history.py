"""Dividend disclosures become visible on the day after publication.

Events are partitioned deterministically by explicit ``event_id`` when present,
otherwise by ``(stock_code, report_date)`` with a causal per-bucket lifecycle
state machine and bidirectional ``NULL <-> named`` ``bonus_type`` slot matching.
Implemented or cancelled events enter a closed state and cannot be overwritten
by later undated proposals.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import groupby
import re
from typing import Any
import unicodedata

import duckdb
import pandas as pd

from utils.data_store import open_readonly_duckdb

from .panel import table_columns

_SPACE_RE = re.compile(r"\s+")
_LEADING_YEAR_PATTERN = r"^[0-9]{4} *(?:年 +(.+)|年([^度报 ].*)|([^ 年].*|年[度报].*))$"
_LEADING_YEAR_RE = re.compile(_LEADING_YEAR_PATTERN)
_BONUS_TYPE_BUCKETS: tuple[tuple[str, str], ...] = (
    (r"^(?:年度|年报|全年)(?:分红|权益分派|利润分配|分配|派息|现金分红|现金派息|分红派息|红利分配)?$", "年度分红"),
    (r"^(?:中期|半年度|中报|半年报)(?:分红|权益分派|利润分配|分配|派息|现金分红|现金派息|分红派息|红利分配)?$", "中期分红"),
    (r"^(?:一季度|第一季度|一季报|1季度|Q1)(?:分红|权益分派|利润分配|分配|派息|现金分红)?$", "一季度分红"),
    (r"^(?:三季度|第三季度|三季报|3季度|Q3)(?:分红|权益分派|利润分配|分配|派息|现金分红)?$", "三季度分红"),
    (r"^(?:特别)(?:分红|权益分派|利润分配|分配|派息|现金分红|现金派息|分红派息)?$", "特别分红"),
    (r"^(?:分红|现金分红|派息|现金派息|权益分派|利润分配|分红派息|现金分配|红利分配)$", ""),
)
_COMPILED_BONUS_TYPE_BUCKETS = tuple((re.compile(pat), canon) for pat, canon in _BONUS_TYPE_BUCKETS)


def canonical_bonus_type(value: Any) -> str | None:
    """Normalize read-side bonus_type (full Unicode NFKC/space, leading year, controlled period buckets)."""
    if value is None or pd.isna(value):
        return None
    text = _SPACE_RE.sub(" ", unicodedata.normalize("NFKC", str(value))).strip()
    if not text:
        return None
    match = _LEADING_YEAR_RE.match(text)
    if match:
        text = match.group(1) or match.group(2) or match.group(3)
    for pat, canon in _COMPILED_BONUS_TYPE_BUCKETS:
        if pat.match(text):
            return canon or None
    return text or None


def _bonus_types_compatible(slot_type: str | None, row_type: str | None) -> bool:
    return slot_type is None or row_type is None or slot_type == row_type


def _compat_exists_sql(cond: str, part_cols: str) -> str:
    return (
        f"bool_or({cond} AND _canon_bonus_type IS NULL) OVER (PARTITION BY {part_cols})\n"
        f"                OR (_canon_bonus_type IS NULL AND bool_or({cond}) OVER (PARTITION BY {part_cols}))\n"
        f"                OR (_canon_bonus_type IS NOT NULL AND bool_or({cond}) OVER (PARTITION BY {part_cols}, _canon_bonus_type))"
    )


@dataclass(frozen=True)
class DividendHistoryResult:
    frame: pd.DataFrame
    source_table: str
    history_coverage: str
    resolved_bonus_types: pd.Series | None = None


@dataclass
class _EventSlot:
    slot_id: int
    state: str  # "open" | "closed"
    ex_date: Any
    board_pub: Any
    shareholders_pub: Any
    impl_pub: Any
    last_pub_date: Any
    bonus_type: str | None = None
    orig_bonus_type: str | None = None
    cancel_pub: Any = None
    ambiguous_closed_at: Any = None

    def update(
        self, vis_board: Any, vis_sh: Any, vis_impl: Any, eff: Any,
        *, vis_ex: Any = None, vis_cancel: Any = None,
        vis_bonus_type: str | None = None, close: bool = False,
    ) -> None:
        if vis_ex is not None:
            self.ex_date = vis_ex
        if vis_board is not None and self.board_pub is None:
            self.board_pub = vis_board
        if vis_sh is not None and self.shareholders_pub is None:
            self.shareholders_pub = vis_sh
        if vis_impl is not None and self.impl_pub is None:
            self.impl_pub = vis_impl
        if vis_cancel is not None and self.cancel_pub is None:
            self.cancel_pub = vis_cancel
        if vis_bonus_type is not None and self.bonus_type is None:
            self.bonus_type = vis_bonus_type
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
    "_snapshot_row", "_event_bucket", "_explicit_event_id",
    "_vis_board", "_vis_sh",
    "_is_cancelled", "_has_future_cancel", "_is_zeroed_cancel", "_is_last_pub",
    "_future_sh_pub", "_future_impl_pub", "_future_cancel_pub",
    "_tie_source_record_id", "_tie_version_key",
    "_stage_id", "_combined_stage",
})


def _clean(value: Any) -> Any:
    return None if pd.isna(value) else value


def _absent_or_earliest_key(value: Any) -> tuple[int, int]:
    cleaned = _clean(value)
    if cleaned is None:
        return (1, 0)
    return (0, -pd.Timestamp(cleaned).toordinal())


def _tie_key(row: dict[str, Any]) -> tuple[Any, ...]:
    src = _clean(row["_tie_source_record_id"])
    ver = _clean(row["_tie_version_key"])
    return (
        int(bool(row["_is_cancelled"])),
        int(not bool(row["_has_future_cancel"])),
        int(bool(row["_is_last_pub"])),
        _absent_or_earliest_key(row["_future_sh_pub"]),
        _absent_or_earliest_key(row["_future_impl_pub"]),
        int(not bool(row["_is_zeroed_cancel"])),
        int(not bool(row["_combined_stage"])),
        _absent_or_earliest_key(row["_future_cancel_pub"]),
        int(row["_stage_id"]),
        int(src is not None),
        src if src is not None else -1,
        "" if ver is None else str(ver),
    )


def _anchors_compatible(slot: _EventSlot, vis_board: Any, vis_sh: Any) -> bool:
    return (
        (vis_board is None or slot.board_pub is None or slot.board_pub == vis_board)
        and (vis_sh is None or slot.shareholders_pub is None or slot.shareholders_pub == vis_sh)
    )


def _match_open_anchor(
    open_undated: list[_EventSlot], vis_board: Any, vis_sh: Any, row_type: str | None,
) -> tuple[_EventSlot | None, bool, list[_EventSlot]]:
    """Match an open undated slot strictly by shared board/shareholders anchor and compatible bonus_type."""
    compat_open = [s for s in open_undated if _bonus_types_compatible(s.bonus_type, row_type)]
    if not compat_open or (vis_board is None and vis_sh is None):
        return None, False, []
    checks = []
    if vis_board is not None and vis_sh is not None:
        checks.append([
            s for s in compat_open
            if s.board_pub == vis_board and s.shareholders_pub == vis_sh
        ])
    checks.append([
        s for s in compat_open
        if _anchors_compatible(s, vis_board, vis_sh) and (
            (vis_board is not None and s.board_pub == vis_board)
            or (vis_sh is not None and s.shareholders_pub == vis_sh)
        )
    ])
    for group in checks:
        if len(group) == 1:
            return group[0], False, []
        if len(group) > 1:
            if row_type is not None:
                exact = [s for s in group if s.bonus_type == row_type]
                if len(exact) == 1:
                    return exact[0], False, []
            return None, True, group
    return None, False, []


def _match_closed_ex(
    slots: list[_EventSlot], vis_ex: Any, vis_board: Any, vis_sh: Any, vis_impl: Any, vis_cancel: Any,
    row_type: str | None,
) -> tuple[_EventSlot | None, bool]:
    """Match a live closed slot by visible ex-date only when anchors and bonus_type are compatible."""
    if vis_ex is None:
        return None, False
    candidates = [
        s for s in slots
        if s.state == "closed"
        and s.ambiguous_closed_at is None
        and s.ex_date == vis_ex
        and _bonus_types_compatible(s.bonus_type, row_type)
        and _anchors_compatible(s, vis_board, vis_sh)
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
    row_type: str | None,
) -> tuple[_EventSlot | None, bool]:
    """Match a live closed slot by explicit identity without conflicting ex-dates or bonus_type."""
    candidates = [
        s for s in slots
        if s.state == "closed"
        and s.ambiguous_closed_at is None
        and _bonus_types_compatible(s.bonus_type, row_type)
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
    if len(candidates) == 1:
        cand = candidates[0]
        if (
            cand.ex_date is not None
            and vis_ex is None
            and vis_cancel is not None
            and cand.bonus_type is None
            and row_type is not None
        ):
            return None, True
        return cand, False
    return None, len(candidates) > 1


def _hijacked_null_slot_exists(
    slots: list[_EventSlot], vis_board: Any, vis_sh: Any, row_type: str | None,
) -> bool:
    """Detect cross-day hijacking where an originally NULL slot was claimed by a different named type."""
    if row_type is None or (vis_board is None and vis_sh is None):
        return False
    return any(
        s.orig_bonus_type is None
        and s.bonus_type is not None
        and s.bonus_type != row_type
        and (
            (vis_board is not None and s.board_pub == vis_board)
            or (vis_sh is not None and s.shareholders_pub == vis_sh)
        )
        for s in slots
    )


def _resolve_closing_slot(
    slots: list[_EventSlot], open_slots: list[_EventSlot],
    vis_ex: Any, vis_board: Any, vis_sh: Any, vis_impl: Any, vis_cancel: Any,
    row_type: str | None,
) -> tuple[_EventSlot | None, bool, list[_EventSlot]]:
    """Resolve a closing row prioritizing strong closed-event identity over open-slot wildcard matching."""
    closed_ex, ex_ambig = _match_closed_ex(
        slots, vis_ex, vis_board, vis_sh, vis_impl, vis_cancel, row_type,
    )
    if ex_ambig:
        return None, True, []
    if closed_ex is not None and (
        vis_cancel is not None
        or (vis_board is not None and closed_ex.board_pub == vis_board)
        or (vis_sh is not None and closed_ex.shareholders_pub == vis_sh)
        or (vis_impl is not None and closed_ex.impl_pub == vis_impl)
    ):
        return closed_ex, False, []

    closed_id, id_ambig = _match_closed_identity(
        slots, vis_ex, vis_board, vis_sh, vis_impl, vis_cancel, row_type,
    )
    if (
        closed_id is not None
        and vis_impl is not None
        and closed_id.impl_pub == vis_impl
        and not (vis_cancel is not None and vis_ex is None and row_type is None)
    ):
        return closed_id, False, []

    open_target, open_ambig, open_cands = _match_open_anchor(open_slots, vis_board, vis_sh, row_type)
    if open_target is not None and row_type is not None and open_target.bonus_type == row_type:
        return open_target, False, []

    if vis_cancel is not None:
        if id_ambig:
            return None, True, []
        if closed_id is not None and row_type is not None and closed_id.bonus_type == row_type:
            return closed_id, False, []
        if closed_id is not None and (open_target is not None or open_ambig):
            return None, True, []

    if open_target is not None or open_ambig:
        return open_target, open_ambig, open_cands
    if closed_ex is not None:
        return closed_ex, False, []
    if closed_id is not None or id_ambig:
        return closed_id, id_ambig, []
    if open_slots:
        type_open = [s for s in open_slots if _bonus_types_compatible(s.bonus_type, row_type)]
        if len(type_open) == 1:
            if _anchors_compatible(type_open[0], vis_board, vis_sh):
                return type_open[0], False, []
        elif len(type_open) > 1 and any(_anchors_compatible(s, vis_board, vis_sh) for s in type_open):
            exact = [s for s in type_open if s.bonus_type == row_type] if row_type is not None else []
            if len(exact) == 1 and _anchors_compatible(exact[0], vis_board, vis_sh):
                return exact[0], False, []
            return None, True, type_open
    return None, False, []


def _claimed_open_slot(
    slots: list[_EventSlot], open_slots: list[_EventSlot], row: dict[str, Any], row_type: str, eff: Any,
) -> _EventSlot | None:
    """Return the unique open slot a named row would claim, without mutating slots."""
    vis_ex = _clean(row["a_ex_dividend_date"])
    vis_board, vis_sh = _clean(row["board_plan_pub_date"]), _clean(row["shareholders_plan_pub_date"])
    vis_impl, vis_cancel = _clean(row["implementation_pub_date"]), _clean(row["bonus_cancel_pub_date"])
    closes_event = (vis_ex is not None) or (vis_impl is not None) or (vis_cancel is not None)

    if closes_event:
        target, _, _ = _resolve_closing_slot(
            slots, open_slots, vis_ex, vis_board, vis_sh, vis_impl, vis_cancel, row_type,
        )
        return target if target is not None and target.state == "open" else None

    prior_open = [s for s in open_slots if s.last_pub_date < eff]
    target, is_ambig, _ = _match_open_anchor(prior_open, vis_board, vis_sh, row_type)
    if target is not None or is_ambig:
        return target
    if vis_sh is not None and vis_board is None:
        board_only = [
            s for s in open_slots
            if s.shareholders_pub is None
            and _bonus_types_compatible(s.bonus_type, row_type)
            and (s.last_pub_date < eff or s.bonus_type == row_type)
        ]
        if len(board_only) == 1:
            return board_only[0]
    return None


def _close_contested_open_slots(
    slots: list[_EventSlot], open_slots: list[_EventSlot], pending_rows: list[dict[str, Any]], eff: Any,
) -> bool:
    """Reject same-day sort-order stealing when distinct named bonus_types compete for one NULL open slot."""
    if not open_slots or len(pending_rows) < 2:
        return False
    claims: dict[int, set[str]] = {}
    for row in pending_rows:
        row_type = canonical_bonus_type(row.get("bonus_type"))
        if row_type is None:
            continue
        claimed = _claimed_open_slot(slots, open_slots, row, row_type, eff)
        if claimed is not None:
            claims.setdefault(claimed.slot_id, set()).add(row_type)
    contested = False
    for slot in open_slots:
        if len(claims.get(slot.slot_id, ())) > 1:
            slot.state = "closed"
            slot.ambiguous_closed_at = eff
            contested = True
    return contested


def _emit_slot_rows(
    winners_by_slot: dict[tuple[int, Any], dict[str, Any]],
    closed_at: dict[int, Any] | None = None,
) -> list[tuple[int, Any, str | None, dict[str, Any]]]:
    by_slot: dict[int, list[dict[str, Any]]] = {}
    for (slot_id, _), row in winners_by_slot.items():
        by_slot.setdefault(slot_id, []).append(row)
    out: list[tuple[int, Any, str | None, dict[str, Any]]] = []
    for slot_id in sorted(by_slot):
        slot_rows = sorted(by_slot[slot_id], key=lambda r: r["effective_pub_date"])
        term = closed_at.get(slot_id) if closed_at else None
        known_type: str | None = None
        for idx, row in enumerate(slot_rows):
            row_type = canonical_bonus_type(row.get("bonus_type"))
            if row_type is not None:
                known_type = row_type
            nxt = slot_rows[idx + 1]["effective_pub_date"] if idx + 1 < len(slot_rows) else (term if term is not None else pd.NaT)
            out.append((slot_id, nxt, known_type, row))
    return out


def _covered_by_uncancelled(row: dict[str, Any], other: dict[str, Any]) -> bool:
    """Return True when an uncancelled same-day row covers a future-cancel projection via shared anchors."""
    row_ex, other_ex = _clean(row["a_ex_dividend_date"]), _clean(other["a_ex_dividend_date"])
    if row_ex != other_ex:
        return False
    if not _bonus_types_compatible(
        canonical_bonus_type(other.get("bonus_type")),
        canonical_bonus_type(row.get("bonus_type")),
    ):
        return False
    row_b, other_b = _clean(row["board_plan_pub_date"]), _clean(other["board_plan_pub_date"])
    row_s, other_s = _clean(row["shareholders_plan_pub_date"]), _clean(other["shareholders_plan_pub_date"])
    row_i, other_i = _clean(row["implementation_pub_date"]), _clean(other["implementation_pub_date"])
    if not (
        (row_b is None or other_b is None or row_b == other_b)
        and (row_s is None or other_s is None or row_s == other_s)
        and (row_i is None or other_i is None or row_i == other_i)
    ):
        return False
    return (
        (row_ex is not None and row_ex == other_ex)
        or (row_b is not None and row_b == other_b)
        or (row_s is not None and row_s == other_s)
        or (row_i is not None and row_i == other_i)
    )


def _assign_bucket_slots(
    rows: list[dict[str, Any]], source: str,
) -> tuple[list[tuple[int, Any, str | None, dict[str, Any]]], bool]:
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
        int(r["_stage_id"]),
        0 if _clean(r["a_ex_dividend_date"]) is not None else 1,
        0 if not r["_has_future_cancel"] else 1,
        0 if not r["_combined_stage"] else 1,
        -(int(_clean(r["board_plan_pub_date"]) is not None)
          + int(_clean(r["shareholders_plan_pub_date"]) is not None)),
        str(_clean(r["_tie_version_key"]) or ""),
    ))

    slots: list[_EventSlot] = []
    winners_by_slot: dict[tuple[int, Any], dict[str, Any]] = {}
    ambiguous = False

    def _new_slot(
        state: str, ex_date: Any, board_pub: Any, sh_pub: Any, impl_pub: Any, eff: Any,
        *, bonus_type: str | None = None, cancel_pub: Any = None,
    ) -> _EventSlot:
        slot = _EventSlot(
            len(slots), state, ex_date, board_pub, sh_pub, impl_pub, eff,
            bonus_type=bonus_type, orig_bonus_type=bonus_type, cancel_pub=cancel_pub,
        )
        slots.append(slot)
        return slot

    for eff, day_iter in groupby(rows, key=lambda r: r["effective_pub_date"]):
        day_rows = list(day_iter)
        uncancelled = [r for r in day_rows if not r["_has_future_cancel"]]
        if uncancelled:
            day_rows = [
                r for r in day_rows
                if not r["_has_future_cancel"]
                or not any(_covered_by_uncancelled(r, u) for u in uncancelled)
            ]
        if _close_contested_open_slots(slots, [s for s in slots if s.state == "open"], day_rows, eff):
            ambiguous = True

        for idx, row in enumerate(day_rows):
            vis_ex = _clean(row["a_ex_dividend_date"])
            vis_board, vis_sh = _clean(row["board_plan_pub_date"]), _clean(row["shareholders_plan_pub_date"])
            vis_impl, vis_cancel = _clean(row["implementation_pub_date"]), _clean(row["bonus_cancel_pub_date"])
            row_type = canonical_bonus_type(row.get("bonus_type"))
            closes_event = (vis_ex is not None) or (vis_impl is not None) or (vis_cancel is not None)

            target: _EventSlot | None = None
            is_ambig = False
            ambig_cands: list[_EventSlot] = []
            open_slots = [s for s in slots if s.state == "open"]

            if closes_event:
                target, is_ambig, ambig_cands = _resolve_closing_slot(
                    slots, open_slots, vis_ex, vis_board, vis_sh, vis_impl, vis_cancel, row_type,
                )

                if target is not None:
                    key = (target.slot_id, eff)
                    wins = key not in winners_by_slot or _tie_key(row) > _tie_key(winners_by_slot[key])
                    target.update(
                        vis_board, vis_sh, vis_impl, eff,
                        vis_ex=vis_ex, vis_cancel=vis_cancel,
                        vis_bonus_type=row_type if wins else None, close=True,
                    )
                else:
                    if is_ambig or _hijacked_null_slot_exists(slots, vis_board, vis_sh, row_type):
                        ambiguous = True
                        # Close ambiguous open proposals at this cutoff without mis-linking or double-counting.
                        for cand in ambig_cands:
                            cand.state = "closed"
                            cand.ambiguous_closed_at = eff
                    target = _new_slot(
                        "closed", vis_ex, vis_board, vis_sh, vis_impl, eff,
                        bonus_type=row_type, cancel_pub=vis_cancel,
                    )
            else:
                # Proposal stage (board or shareholders, vis_ex=None): match only by visible anchors.
                # Standalone same-day NULL + named proposals stay separate (11-A); combined-stage projections
                # without a standalone anchor still collapse compatibly so later stages preserve I1.
                same_day = [
                    s for s in slots
                    if s.last_pub_date == eff
                    and s.ambiguous_closed_at is None
                    and (
                        s.bonus_type == row_type
                        or (
                            bool(row["_combined_stage"])
                            and (s.slot_id, eff) in winners_by_slot
                            and bool(winners_by_slot[(s.slot_id, eff)]["_combined_stage"])
                            and _bonus_types_compatible(s.bonus_type, row_type)
                        )
                    )
                    and _anchors_compatible(s, vis_board, vis_sh)
                    and (
                        (vis_board is not None and s.board_pub == vis_board)
                        or (vis_sh is not None and s.shareholders_pub == vis_sh)
                    )
                ]
                if len(same_day) == 1:
                    target = same_day[0]
                else:
                    prior_open = [s for s in open_slots if s.last_pub_date < eff]
                    target, is_ambig, ambig_cands = _match_open_anchor(prior_open, vis_board, vis_sh, row_type)
                    if target is None and not is_ambig and vis_sh is not None and vis_board is None:
                        board_only = [
                            s for s in open_slots
                            if s.shareholders_pub is None
                            and _bonus_types_compatible(s.bonus_type, row_type)
                            and (s.last_pub_date < eff or s.bonus_type == row_type)
                        ]
                        if len(board_only) == 1:
                            target = board_only[0]
                        elif len(board_only) > 1:
                            is_ambig, ambig_cands = True, board_only
                created_open = False
                if target is not None:
                    key = (target.slot_id, eff)
                    prev_win = winners_by_slot.get(key)
                    wins = prev_win is None or _tie_key(row) > _tie_key(prev_win)
                    if (
                        wins
                        and prev_win is not None
                        and bool(row["_combined_stage"])
                        and bool(prev_win["_combined_stage"])
                        and target.state == "open"
                        and sum(1 for sid, _ in winners_by_slot if sid == target.slot_id) == 1
                    ):
                        target.bonus_type = row_type
                        target.orig_bonus_type = row_type
                    target.update(
                        vis_board, vis_sh, None, eff,
                        vis_bonus_type=row_type if wins else None,
                    )
                else:
                    if is_ambig or _hijacked_null_slot_exists(slots, vis_board, vis_sh, row_type):
                        ambiguous = True
                        for cand in ambig_cands:
                            cand.state = "closed"
                            cand.ambiguous_closed_at = eff
                    target = _new_slot("open", None, vis_board, vis_sh, None, eff, bonus_type=row_type)
                    created_open = True
                if created_open and row_type is None and idx + 1 < len(day_rows):
                    if _close_contested_open_slots(slots, [target], day_rows[idx + 1:], eff):
                        ambiguous = True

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
    has_bonus_type = "bonus_type" in columns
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
    zeroed_cancel = ""
    zeroed_cancel_expr = "false"
    if "bonus_amount_rmb" in columns:
        zeroed = """AND NOT coalesce(bonus_cancel_pub_date > effective_pub_date
                                    AND bonus_amount_rmb = 0 AND board_plan_pub_date IS NULL
                                    AND shareholders_plan_pub_date IS NULL, false)"""
        ratio_zero = " AND coalesce(bonus_ratio_rmb, 0) = 0" if "bonus_ratio_rmb" in columns else ""
        zeroed_cancel_expr = (
            "coalesce(bonus_cancel_pub_date > effective_pub_date"
            f" AND bonus_amount_rmb = 0{ratio_zero}"
            " AND coalesce(dividend_ratio, 0) = 0"
            " AND coalesce(transfer_ratio, 0) = 0, false)"
        )
        zeroed_cancel = f"{zeroed_cancel_expr} ASC,\n                     "

    present_clocks = [c for c in _STAGE_FIELDS if c in columns]
    filters: list[str] = []
    snapshot_params: list[Any] = []
    if stocks is not None:
        filters.append("stock_code IN (SELECT unnest(?))")
        snapshot_params.append(stocks)
    if present_clocks:
        clock_expr = (
            f"least({', '.join(present_clocks)})"
            if len(present_clocks) > 1
            else present_clocks[0]
        )
        filters.append(f"{clock_expr} < ?::DATE")
        snapshot_params.append(end_date)
    else:
        filters.append("false")
    snapshot_where = f"WHERE {' AND '.join(filters)}"
    # Capture one atomic MVCC snapshot from caller connection (safe for read_only and active transactions).
    raw_arrow = connection.execute(
        f"SELECT *{extra} FROM {source} {snapshot_where}",
        snapshot_params,
    ).to_arrow_table()
    # Resolve repeated clocks per bucket and visible proposal anchors before causal slot matching.
    # Enforce acyclic 4-tier priority C0 (standalone uncancelled) > C1 (combined uncancelled)
    # > C2 (standalone future-cancel) > C3 (combined future-cancel) across QUALIFY, ORDER BY, and _tie_key.
    future_cancel = "coalesce(bonus_cancel_pub_date > effective_pub_date, false)"
    stage_part = "stock_code, report_date, _explicit_event_id, _vis_board, _vis_sh, _stage_id, effective_pub_date"
    cancel_part = "stock_code, report_date, _explicit_event_id, visible_ex, _vis_board, _vis_sh, _stage_id, effective_pub_date"
    freeze = "" if source == "dividend_events" else f"""
        QUALIFY NOT (
            (
                visible_ex IS NULL
                AND _stage_last_pub > effective_pub_date
                AND (
                    (
                        NOT {future_cancel}
                        AND (
                            {_compat_exists_sql("last_pub = effective_pub_date", stage_part)}
                        )
                    )
                    OR (
                        {future_cancel}
                        AND (
                            {_compat_exists_sql("_stage_last_pub = effective_pub_date", stage_part)}
                        )
                    )
                    OR (
                        _canon_bonus_type IS NULL
                        AND coalesce(
                            min(IF(NOT {future_cancel}, _canon_bonus_type, NULL)) OVER (PARTITION BY {stage_part})
                            <> max(IF(NOT {future_cancel}, _canon_bonus_type, NULL)) OVER (PARTITION BY {stage_part}),
                            false
                        )
                    )
                )
            )
            OR (
                {future_cancel}
                AND (
                    {_compat_exists_sql(f"NOT {future_cancel}", cancel_part)}
                )
            )
        )
        AND row_number() OVER (
            PARTITION BY stock_code, report_date, _event_bucket, _explicit_event_id,
                         visible_ex, _vis_board, _vis_sh, _stage_id, effective_pub_date
            ORDER BY {future_cancel} ASC,
                     (_stage_last_pub = effective_pub_date) DESC,
                     IF(shareholders_plan_pub_date > effective_pub_date,
                        shareholders_plan_pub_date, NULL) ASC NULLS FIRST,
                     IF(implementation_pub_date > effective_pub_date,
                        implementation_pub_date, NULL) ASC NULLS FIRST,
                     IF(bonus_cancel_pub_date <= effective_pub_date,
                        bonus_cancel_pub_date, NULL) DESC NULLS LAST,
                     {zeroed_cancel}(last_pub = effective_pub_date) DESC,
                     IF(bonus_cancel_pub_date > effective_pub_date,
                        bonus_cancel_pub_date, NULL) ASC NULLS FIRST,
                     source_record_id DESC NULLS LAST,
                     version_key DESC
        ) = 1
    """
    with open_readonly_duckdb(":memory:") as local:
        local.register("_raw_snapshot", raw_arrow)
        if has_bonus_type:
            distinct_rows = local.execute(
                "SELECT DISTINCT CAST(bonus_type AS VARCHAR) FROM _raw_snapshot"
            ).fetchall()
            distinct_raw = list(dict.fromkeys(r[0] for r in distinct_rows if r[0] is not None))
            canon_vals = [canonical_bonus_type(v) for v in distinct_raw]
            local_params: list[Any] = [distinct_raw, canon_vals, end_date]
            raw_cte = f"""
        WITH _canon_map AS (
            SELECT unnest(?::VARCHAR[]) AS _raw_bt,
                   unnest(?::VARCHAR[]) AS _canon_bt
        ), raw AS (
            SELECT _raw_snapshot.*,
                   row_number() OVER () AS _snapshot_row,
                   _canon_map._canon_bt AS _canon_bonus_type,
                   {explicit_id_expr} AS _explicit_event_id
            FROM _raw_snapshot
            LEFT JOIN _canon_map
                   ON CAST(_raw_snapshot.bonus_type AS VARCHAR) = _canon_map._raw_bt
        )"""
        else:
            local_params = [end_date]
            raw_cte = f"""
        WITH raw AS (
            SELECT _raw_snapshot.*,
                   row_number() OVER () AS _snapshot_row,
                   NULL::VARCHAR AS _canon_bonus_type,
                   {explicit_id_expr} AS _explicit_event_id
            FROM _raw_snapshot
        )"""
        staged = local.execute(f"""{raw_cte}, stages AS (
            SELECT *,
                   coalesce(_canon_bonus_type, '__UNSPECIFIED__') AS _event_bucket,
                   greatest({clocks}) AS last_pub, unnest([{clocks}]) AS effective_pub_date,
                   generate_subscripts([{clocks}], 1) AS _stage_id
            FROM raw
        ), visible AS (
            SELECT *,
                   greatest(
                       board_plan_pub_date, shareholders_plan_pub_date, implementation_pub_date,
                       IF(bonus_cancel_pub_date <= effective_pub_date, bonus_cancel_pub_date, NULL)
                   ) AS _stage_last_pub,
                   IF(coalesce(implementation_pub_date > effective_pub_date, false)
                      OR coalesce(shareholders_plan_pub_date > effective_pub_date, false),
                      NULL, a_ex_dividend_date) AS visible_ex,
                   IF(board_plan_pub_date <= effective_pub_date, board_plan_pub_date, NULL) AS _vis_board,
                   IF(shareholders_plan_pub_date <= effective_pub_date, shareholders_plan_pub_date, NULL) AS _vis_sh,
                   coalesce(bonus_cancel_pub_date <= effective_pub_date, false) AS _is_cancelled,
                   {future_cancel} AS _has_future_cancel,
                   {zeroed_cancel_expr} AS _is_zeroed_cancel,
                   (_stage_last_pub = effective_pub_date) AS _is_last_pub,
                   IF(shareholders_plan_pub_date > effective_pub_date,
                      shareholders_plan_pub_date, NULL) AS _future_sh_pub,
                   IF(implementation_pub_date > effective_pub_date,
                      implementation_pub_date, NULL) AS _future_impl_pub,
                   IF(bonus_cancel_pub_date > effective_pub_date,
                      bonus_cancel_pub_date, NULL) AS _future_cancel_pub,
                   source_record_id AS _tie_source_record_id,
                   version_key AS _tie_version_key,
                   (last_pub > effective_pub_date) AS _combined_stage
            FROM stages
            WHERE effective_pub_date < ?::DATE {zeroed}
            {freeze}
        )
        SELECT * EXCLUDE (visible_ex, last_pub, _stage_last_pub, _canon_bonus_type)
               REPLACE ({", ".join(mask)})
        FROM visible
    """, local_params).fetchdf()

    public_cols = [c for c in staged.columns if c not in _INTERNAL_COLS]
    if staged.empty:
        empty = staged[public_cols].copy()
        empty["next_pub_date"] = pd.Series(dtype="datetime64[ns]")
        return DividendHistoryResult(empty, source, coverage, resolved_bonus_types=pd.Series(dtype=object))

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
            known_type: str | None = None
            for idx, row in enumerate(ordered):
                row_type = canonical_bonus_type(row.get("bonus_type"))
                if row_type is not None:
                    known_type = row_type
                nxt = ordered[idx + 1]["effective_pub_date"] if idx + 1 < len(ordered) else pd.NaT
                combined_any = combined_any or bool(row["_combined_stage"])
                assembled.append({
                    **{c: row[c] for c in public_cols},
                    "next_pub_date": nxt,
                    "_resolved_bonus_type": known_type,
                    "_sort_bucket": str(bkey),
                    "_slot_order": 0,
                })
            continue
        assigned, is_ambig = _assign_bucket_slots(group_rows, source)
        ambiguous_any = ambiguous_any or is_ambig
        for slot_id, nxt, resolved_type, row in assigned:
            combined_any = combined_any or bool(row["_combined_stage"])
            assembled.append({
                **{c: row[c] for c in public_cols},
                "next_pub_date": nxt,
                "_resolved_bonus_type": resolved_type,
                "_sort_bucket": str(bkey),
                "_slot_order": slot_id,
            })

    frame = pd.DataFrame(assembled)
    for col in public_cols:
        if col in staged.columns:
            target_dtype = staged[col].dtype
            if (
                isinstance(target_dtype, pd.api.extensions.ExtensionDtype)
                and hasattr(target_dtype, "numpy_dtype")
                and not frame[col].isna().any()
            ):
                target_dtype = target_dtype.numpy_dtype
            try:
                frame[col] = frame[col].astype(target_dtype)
            except (TypeError, ValueError):
                pass
    frame["next_pub_date"] = pd.to_datetime(frame["next_pub_date"])
    frame = frame.sort_values(
        ["stock_code", "report_date", "a_ex_dividend_date", "effective_pub_date", "_sort_bucket", "_slot_order"],
        kind="mergesort",
        na_position="last",
    ).drop(columns=["_sort_bucket", "_slot_order"]).reset_index(drop=True)
    resolved_bonus_types = frame.pop("_resolved_bonus_type")

    if ambiguous_any:
        coverage = "ambiguous_event_link"
    elif combined_any and coverage == "recorded_versions":
        coverage = "combined_stage_gap"
    return DividendHistoryResult(frame, source, coverage, resolved_bonus_types=resolved_bonus_types)


def read_dividend_events_asof(
    connection: duckdb.DuckDBPyConnection, asof_date: date,
) -> DividendHistoryResult:
    """Return one visible state per event on signal day D (publication date < D)."""
    result = dividend_timeline(connection, asof_date)
    frame = result.frame
    mask = frame.next_pub_date.isna()
    visible = frame.loc[mask].drop(columns="next_pub_date").reset_index(drop=True)
    resolved = (
        result.resolved_bonus_types.loc[mask].reset_index(drop=True)
        if result.resolved_bonus_types is not None else None
    )
    return DividendHistoryResult(visible, result.source_table, result.history_coverage, resolved_bonus_types=resolved)
