"""Multi-source ingestion framework.

Generalizes the Fieldy connector's proven machinery — a normalized item record,
a two-axis resumable cursor (eager id-set + lazy timestamp frontier), and a
dry-run-by-default runner over the shared planner + MemClient — so ANY source
(Fieldy, Google Drive, file drops, chat-history exports) ingests through one
core. Each source runs two conduits: a one-time **backfill** (`since=None`) and
an opt-in **live** re-check (`since=<cursor watermark>`), both the same
`iter_items(since)` call.

- `base`     — `SourceItem` (normalized record) + `Source` protocol.
- `cursor`   — `load_cursor` / `save_cursor` / `frontier` (resumability).
- `runner`   — `run_source`: pull → enrich → plan → execute, with the safe
               frontier watermark.
- `registry` — `sources.json` config: per-source mode (backfill-only | live) +
               cadence, written by the interactive `add` command.
"""

from .base import Source, SourceError, SourceItem
from .cursor import frontier, load_cursor, save_cursor
from .runner import run_source

__all__ = [
    "Source",
    "SourceError",
    "SourceItem",
    "frontier",
    "load_cursor",
    "run_source",
    "save_cursor",
]
