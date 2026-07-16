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
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TypeVar

_T = TypeVar("_T")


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


def frontier(
    items: Sequence[_T],
    resolved: set[str],
    *,
    key: Callable[[_T], str],
    ts: Callable[[_T], str],
) -> str | None:
    """Safe resume watermark: the latest timestamp with every item at or before
    it resolved.

    Walk items in time order and advance only past RESOLVED ones (written this
    run, already imported, or intentionally pruned). Stop at the first
    unresolved item so the next run's `since` pulls it again — advancing past an
    unresolved item would silently drop it forever.
    """
    mark: str | None = None
    for it in sorted(items, key=ts):
        if key(it) in resolved:
            mark = ts(it)
        else:
            break
    return mark
