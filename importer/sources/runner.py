"""The generic ingestion runner — pull → enrich → plan → execute, resumably.

Generalized from `fieldy.run`: works over any `Source` yielding `SourceItem`s,
routing them through the shared `planner.execute_plan` + `MemClient` (so the
Mem-write gate, tag set, and search-before-write dedup apply unchanged). The two
conduits are the same call: backfill passes `since=None`, live passes the saved
`last_seen` watermark.

Resumability (the reason this is careful): a source's data endpoints can fail
mid-pull, so a long backfill must not lose everything on one error. The pull
keeps whatever items arrived before a `SourceError`; an item whose body-enrich
fails is EXCLUDED from this run (deferred, retried next run); `on_item_done`
fires per successful write so the caller can persist the cursor incrementally;
and `results["safe_last_seen"]` is the frontier watermark — the latest timestamp
with every item at or before it resolved.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from ..planner import ImportPlan, PlannedNote, execute_plan
from .base import InvalidTimestampError, Source, SourceError, SourceItem
from .cursor import frontier

log = logging.getLogger("importer.sources.runner")


def _build_plan(
    source: Source, items: list[SourceItem], known: set[str]
) -> tuple[ImportPlan, dict[int, str]]:
    """Project items into a plan, skipping already-imported and low-quality ones.

    Returns the plan plus a map from each `PlannedNote`'s object id to its source
    item id, so the runner can attribute successful writes back to items without
    depending on any source-specific frontmatter key.
    """
    is_low = getattr(source, "is_low_quality", None)
    plan = ImportPlan()
    id_by_note: dict[int, str] = {}
    for item in items:
        if item.id in known:
            continue
        if is_low is not None and is_low(item):
            plan.pruned_thin.append(item.id)
            continue
        pn = PlannedNote(note=source.to_note(item), subtree_path=source.name)
        plan.planned.append(pn)
        id_by_note[id(pn)] = item.id
    return plan, id_by_note


def run_source(
    source: Source,
    mem: Any,
    *,
    since: str | None = None,
    known_ids: set[str] | None = None,
    limit: int = 0,
    enrich: bool = True,
    on_item_done: Callable[[PlannedNote], None] | None = None,
) -> tuple[ImportPlan, dict[str, Any]]:
    """Pull items from a source, plan them, and execute via a MemClient.

    Optional source hooks (resolved by `getattr`): `enrich(item)` fills a
    deferred body in place; `needs_enrich(item)` gates it (default: body blank);
    `is_low_quality(item)` filters noise (default: never).
    """
    known = known_ids or set()

    # 1. Pull — keep whatever arrived before an error; the rest resumes next run.
    items: list[SourceItem] = []
    pull_error: str | None = None
    invalid_timestamp: str | None = None
    try:
        for it in source.iter_items(since=since):
            items.append(it)
    except InvalidTimestampError as exc:
        # A row that cannot be placed in time may come before any pulled row,
        # so writing those rows or advancing past them could skip it. The
        # whole pull fails: nothing is planned or written (SAN-63 round 3 M1).
        pull_error = invalid_timestamp = str(exc) or type(exc).__name__
        log.error("pull from %s stopped: %s; nothing from this pull is written",
                  source.name, exc)
    except SourceError as exc:
        pull_error = str(exc) or type(exc).__name__
        log.warning("pull from %s interrupted after %d items (%s); continuing "
                    "with what we have — the rest resumes next run",
                    source.name, len(items), exc)
    pulled = len(items)
    if invalid_timestamp is not None:
        items = []

    # 2. Enrich — fill deferred bodies; an enrich failure defers that item (it is
    #    NOT marked imported, so the next run retries it) but stays in `items` so
    #    the frontier below sees it as unresolved.
    enrich_fn = getattr(source, "enrich", None)
    needs_enrich = getattr(source, "needs_enrich", lambda it: not it.body.strip())
    deferred: set[str] = set()
    if enrich and enrich_fn is not None:
        for it in items:
            if needs_enrich(it):
                try:
                    enrich_fn(it)
                except SourceError as exc:
                    deferred.add(it.id)
                    log.warning("enrich failed for %s item %s (%s); deferring to "
                                "the next run", source.name, it.id, exc)
    plannable = [it for it in items if it.id not in deferred]

    # 3. Plan + cap.
    plan, id_by_note = _build_plan(source, plannable, known)
    if limit and len(plan.planned) > limit:
        plan.planned = plan.planned[:limit]

    # 4. Execute — track which item ids were actually written (for the frontier).
    succeeded: set[str] = set()

    def _record(pn: PlannedNote) -> None:
        sid = id_by_note.get(id(pn))
        if sid is not None:
            succeeded.add(sid)
        if on_item_done is not None:
            on_item_done(pn)

    results: dict[str, Any] = dict(execute_plan(plan, mem, on_note_done=_record))
    results["deferred"] = len(deferred)
    # Callers use these to tell a refused first request (nothing pulled) from
    # an empty window: the first must not move the cursor.
    results["pulled"] = pulled
    results["pull_error"] = pull_error
    results["invalid_timestamp"] = invalid_timestamp

    # 5. Safe resume watermark. Resolved = written this run, already imported, or
    #    intentionally pruned. Advancing past an unresolved item would drop it.
    resolved = succeeded | known | set(plan.pruned_thin)
    results["safe_last_seen"] = frontier(
        items, resolved, key=lambda it: it.id, ts=lambda it: it.timestamp
    )
    return plan, results
