"""Two-axis resumable cursor — the idempotency machinery, lifted from Fieldy.

A source's local cursor holds two independent axes:
- `imported_ids` — an eager, over-approximate SET that drives dedup. Advanced
  after every successful write; safe to re-record.
- `last_seen` — a lazy timestamp WATERMARK that narrows the next pull's window.
  Advanced only across a contiguous prefix of *resolved* items (the `frontier`),
  so an unresolved item (deferred, failed, capped) is always re-pulled and never
  silently dropped.

Writes are atomic (temp file + `os.replace`) because the cursor is rewritten
after every successful write during a backfill — a truncated cursor would lose
the id-set and cause mass re-import. This module is source-agnostic; each source
just passes its own cursor path.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from typing import TypeVar

_T = TypeVar("_T")

_EPOCH = datetime(1970, 1, 1)
_SECOND = timedelta(seconds=1)
# The UTC instants a datetime can name: from 0001-01-01T00:00:00Z up to, but
# not including, 10000-01-01T00:00:00Z.
_FIRST_SECOND = (datetime.min - _EPOCH) // _SECOND
_END_SECOND = (datetime.max - _EPOCH) // _SECOND + 1
_FRACTION = re.compile(r"[.,](\d+)")
# A fraction is allowed only right after the seconds of the time of day: the
# seconds follow the date-time separator, never an offset's + or -.
_SECONDS_FIELD = re.compile(r"[^+\-\d](?:\d{2}:\d{2}:\d{2}|\d{6})$")


def load_cursor(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"last_seen": None, "imported_ids": []}


def save_cursor(path: Path, last_seen: str | None, imported_ids: Iterable[str]) -> None:
    """Atomically persist the cursor (temp file + os.replace).

    Rewritten after every successful write during a backfill, so a kill
    mid-write must never truncate it — a corrupt cursor would lose the whole
    imported-id set and cause mass re-import.
    """
    payload = json.dumps(
        {"last_seen": last_seen, "imported_ids": sorted(set(imported_ids))},
        indent=2,
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def parse_instant(value: str) -> Fraction:
    """Parse an ISO-8601 timestamp to an exact UTC instant; raise ValueError.

    The instant is the number of seconds since 1970-01-01T00:00:00Z as a
    Fraction, so every fractional digit counts: ``.123456100Z`` and
    ``.123456900Z`` are two instants, and ``.5Z`` and ``.500Z`` are one.
    ``datetime`` keeps only six digits, which made distinct stamps equal and
    hid pending items (SAN-63 round 3 H1).

    Accepts a trailing ``Z``, an offset, fractional seconds or a bare date. A
    value without an offset is read as UTC. These raise: impossible dates
    (February 30), a fraction anywhere but on the seconds, and an instant
    outside 0001-01-01T00:00:00Z to 9999-12-31T23:59:59.9...Z in UTC (round 3
    L1). Bounds and watermarks are compared by instant, never as strings:
    ``"...00.900Z"`` sorts before ``"...00Z"`` as text but is the later
    instant, and ``+01:00`` and ``Z`` spellings of one instant differ as text
    (SAN-63 re-review H1).
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"not an ISO-8601 timestamp: {value!r}")
    text = value.strip()
    if text[-1] in "Zz":
        text = text[:-1] + "+00:00"
    digits = ""
    found = list(_FRACTION.finditer(text))
    if found:
        head = text[: found[0].start()]
        if len(found) > 1 or not _SECONDS_FIELD.search(head):
            raise ValueError(f"a fraction must follow the seconds: {value!r}")
        digits = found[0].group(1)
        text = head + text[found[0].end():]
    stamp = datetime.fromisoformat(text)
    offset = stamp.utcoffset() or timedelta(0)
    if stamp.microsecond or offset % _SECOND:
        raise ValueError(f"unsupported fractional form: {value!r}")
    whole = (stamp.replace(tzinfo=None) - _EPOCH) // _SECOND - offset // _SECOND
    instant = Fraction(whole)
    if digits:
        instant += Fraction(int(digits), 10 ** len(digits))
    if not _FIRST_SECOND <= instant < _END_SECOND:
        raise ValueError(f"outside the UTC range of timestamps: {value!r}")
    return instant


def first_invalid_bound(
    bounds: Iterable[tuple[str, object]],
) -> tuple[str, object] | None:
    """The first (name, value) pair whose value is set but is not a valid instant.

    Commands check every bound a run uses before any request or write: an
    explicit --since (an empty one too) and the saved watermark that sets the
    run's floor (SAN-63 round 3 M3).
    """
    for where, value in bounds:
        if value is None:
            continue
        try:
            parse_instant(value)  # type: ignore[arg-type]
        except ValueError:
            return where, value
    return None


def instant_key(value: str) -> tuple:
    """Sort/group key: the instant when ``value`` parses, else the raw text after
    every parsed value (the old string order for sources without ISO stamps)."""
    try:
        return (0, parse_instant(value))
    except ValueError:
        return (1, value)


def is_after(stamp: str, since: str | None) -> bool:
    """True when ``stamp`` is strictly after ``since`` (None: no lower bound).

    Compared by instant when both parse, else as strings, as sources did before.
    """
    if since is None:
        return True
    try:
        return parse_instant(stamp) > parse_instant(since)
    except ValueError:
        return stamp > since


def resume_floor(prior_last_seen: str | None, since: str | None) -> str | None:
    """The latest watermark a run may save before it proves a complete group.

    It is the earlier of the saved watermark and this run's start, where None
    (no lower bound) is earliest. An ordinary run starts at the saved
    watermark, so its floor is that watermark, unchanged. A backfill
    (``since=None``) or an earlier ``--since`` widens the window: saving the
    old, later watermark there would hide every pending item between the start
    and that watermark from all ordinary retries (SAN-63 H1). With a floor of
    None, the next ordinary run pulls from the start again and skips the
    imported ids, so each pending item is written once.

    The two are compared by instant, not as strings. When both name the same
    instant the saved spelling is kept. Values that are not ISO-8601 instants
    keep the old string order; the commands reject such a --since or saved
    watermark before they run.
    """
    if prior_last_seen is None or since is None:
        return None
    if prior_last_seen == since:
        return prior_last_seen
    try:
        earlier = parse_instant(prior_last_seen) <= parse_instant(since)
    except ValueError:
        return min(prior_last_seen, since)
    return prior_last_seen if earlier else since


def frontier(
    items: Sequence[_T],
    resolved: set[str],
    *,
    key: Callable[[_T], str],
    ts: Callable[[_T], str],
) -> str | None:
    """Safe resume watermark: the latest timestamp with every item at or before
    it resolved.

    Walk items in time order, one timestamp GROUP at a time, and advance only
    past a group whose items are all RESOLVED (written this run, already
    imported, or intentionally pruned). Stop at the first group with an
    unresolved item so the next run's `since` pulls it again. Items are
    ordered and grouped by instant (`instant_key`), so two spellings of one
    instant form one group. Sources filter
    with `timestamp > since`, so advancing to a timestamp that still has an
    unresolved item (for example a tie where only the first item was written)
    would silently drop that item forever.
    """
    mark: str | None = None
    ordered = sorted(items, key=lambda it: instant_key(ts(it)))
    for _, group in groupby(ordered, key=lambda it: instant_key(ts(it))):
        members = list(group)
        if all(key(it) in resolved for it in members):
            mark = ts(members[0])
        else:
            break
    return mark
