"""`python -m importer.sources` — manage + run source connectors.

Subcommands:
  add     register a source; ASKS whether it needs live updates + cadence
          (interactive), or takes flags for scripted setup.
  list    show configured sources and their conduit mode.
  remove  drop a source from the registry.
  run     run a source's ingest (dry-run by default), backfill or live.

The `add` question — "does this source need live updates, and how often?" — is
the per-source decision the two-conduit model turns on: `backfill-only` sources
load once; `live` sources also get a recurring re-check at their cadence
(executed by the scheduled agent-session runbook).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ..mem_client import DryRunMemClient, MemClient
from .base import Source
from .cursor import first_invalid_bound, load_cursor, resume_floor, save_cursor
from .registry import (
    CADENCES,
    DEFAULT_REGISTRY,
    RegistryError,
    RegistrySource,
    load_registry,
    remove_source,
    upsert_source,
)
from .runner import run_source

log = logging.getLogger("importer.sources")


def build_source(entry: RegistrySource) -> Source:
    """Instantiate the connector for a registry entry (lazy per-type import)."""
    if entry.type == "fieldy":
        from ..fieldy import FakeFieldyClient, FieldySource, LiveFieldyClient
        try:
            client = LiveFieldyClient()
        except RuntimeError as exc:
            log.warning("%s Using empty client (no items).", exc)
            client = FakeFieldyClient([])
        return FieldySource(
            client,
            collection=entry.collection or "Reference/Fieldy",
            skip_brief=bool(entry.params.get("skip_brief", False)),
            min_chars=int(entry.params.get("min_chars", 0)),
        )
    if entry.type == "gdrive":
        from .gdrive import GDriveSource
        staging = entry.params.get("staging")
        if not staging:
            raise NotImplementedError(
                f"{entry.id}: gdrive source needs params.staging (the directory "
                "the agent session writes manifest.json into).")
        return GDriveSource(
            staging=Path(staging),
            collection=entry.collection or "Reference/Drive",
            min_chars=int(entry.params.get("min_chars", 0)),
        )
    raise NotImplementedError(
        f"No connector wired for source type {entry.type!r} yet "
        f"(have: fieldy, gdrive).")


def _ask(prompt: str, default: str = "") -> str:
    raw = input(f"{prompt} ").strip()
    return raw or default


def _prompt_add() -> RegistrySource:
    """Interactive registration — asks the live-updates question."""
    sid = _ask("Source id (e.g. gdrive-work):")
    stype = _ask("Source type [fieldy|gdrive|file_drop]:")
    collection = _ask("Target Mem collection (blank = default):") or None
    live = _ask("Does this source need LIVE updates (recurring re-check)? [y/N]:",
                "n").lower().startswith("y")
    cadence = "manual"
    if live:
        cadence = _ask(f"Cadence {CADENCES[1:]} [daily]:", "daily")
    return RegistrySource(
        id=sid, type=stype, mode="live" if live else "backfill-only",
        cadence=cadence, collection=collection)


def _cmd_add(args: argparse.Namespace) -> int:
    if args.id and args.type:
        live = args.live
        src = RegistrySource(
            id=args.id, type=args.type,
            mode="live" if live else "backfill-only",
            cadence=(args.cadence or "daily") if live else "manual",
            collection=args.collection)
    else:
        src = _prompt_add()
    try:
        upsert_source(src, args.registry)
    except RegistryError as exc:
        log.error("%s", exc)
        return 2
    print(f"Registered {src.id} ({src.type}) — {src.mode}"
          + (f" · {src.cadence}" if src.mode == "live" else ""))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    sources = load_registry(args.registry)
    if not sources:
        print(f"No sources registered in {args.registry}.")
        return 0
    print(f"{'ID':<18} {'TYPE':<10} {'MODE':<13} CADENCE")
    for s in sources:
        print(f"{s.id:<18} {s.type:<10} {s.mode:<13} "
              f"{s.cadence if s.mode == 'live' else '—'}")
    return 0


def _cmd_remove(args: argparse.Namespace) -> int:
    if remove_source(args.id, args.registry):
        print(f"Removed {args.id}.")
        return 0
    print(f"No source {args.id!r} in {args.registry}.")
    return 1


def _cmd_run(args: argparse.Namespace) -> int:
    entry = next((s for s in load_registry(args.registry) if s.id == args.id), None)
    if entry is None:
        log.error("No source %r registered. Add it with `add` first.", args.id)
        return 2
    try:
        source = build_source(entry)
    except NotImplementedError as exc:
        log.error("%s", exc)
        return 2

    cursor = load_cursor(entry.cursor_path)
    saved = cursor.get("last_seen")
    # Backfill ignores the watermark (full history); live resumes from it.
    # Only an omitted --since falls back to the saved watermark: an empty one
    # is an invalid bound (SAN-63 round 3 M3).
    since = None if args.backfill else (args.since if args.since is not None else saved)
    known_ids = set(cursor.get("imported_ids", []))
    # Reject any bound this run uses that is not a real ISO-8601 instant
    # before anything runs: an explicit --since, and the saved watermark that
    # sets a live run's floor. A backfill does not use the saved watermark,
    # so it can still repair a bad one. A bad bound is never sent or saved.
    bounds: list[tuple[str, object]] = [("--since", args.since)]
    if not args.backfill:
        bounds.append((f"the saved cursor {entry.cursor_path}", saved))
    bad = first_invalid_bound(bounds)
    if bad is not None:
        log.error("%s is not a valid ISO-8601 timestamp (%r); nothing was run "
                  "and the cursor is unchanged.", *bad)
        return 2

    recorder = None
    if args.emit_plan:
        from ..mem_ops import OpRecordingMemClient
        recorder = OpRecordingMemClient()
        mem: MemClient = recorder
    elif args.dry_run:
        mem = DryRunMemClient()
    else:
        try:
            from ..mem_client import LiveMemClient
            mem = LiveMemClient()  # type: ignore[assignment]
        except (NotImplementedError, RuntimeError) as exc:
            log.error("%s", exc)
            return 3

    imported = set(known_ids)
    prior_last_seen = cursor.get("last_seen")
    # Until this run proves a complete timestamp group, the saved watermark may
    # not move past this run's start (see `resume_floor`).
    floor = resume_floor(prior_last_seen, since)

    def _persist(pn: object) -> None:
        note = getattr(pn, "note", None)
        if note is not None:
            fm = note.frontmatter
            fid = fm.get("source_id") or fm.get("fieldy_id")
            if fid:
                imported.add(str(fid))
        entry.cursor_path.parent.mkdir(parents=True, exist_ok=True)
        save_cursor(entry.cursor_path, floor, imported)

    # --emit-plan records ops for the agent session to execute later, so (like
    # dry-run) it must NOT advance the cursor here — the agent advances it after
    # it confirms the Mem writes.
    persist = not args.dry_run and not args.emit_plan
    on_done = _persist if persist else None
    plan, results = run_source(
        source, mem, since=since, known_ids=known_ids, limit=args.limit,
        enrich=args.enrich, on_item_done=on_done)

    # A row with an invalid time fails the whole pull: nothing was written,
    # so the cursor bytes stay as they were (SAN-63 round 3 M1).
    if results.get("invalid_timestamp"):
        log.error("%s: %s; nothing was written and the cursor is unchanged. "
                  "Fix the source row and run again.", entry.id,
                  results["invalid_timestamp"])
        return 4

    # The source refused the first request: nothing was pulled, so this run
    # proves nothing about the window. Keep the cursor as it was and fail.
    if results.get("pull_error") is not None and not results.get("pulled"):
        log.error("%s rejected the first request (%s); the cursor is unchanged. "
                  "Fix the bound and run again.", entry.id, results["pull_error"])
        return 4

    if persist:
        safe = results.get("safe_last_seen")
        new_last_seen = safe if safe is not None else floor
        entry.cursor_path.parent.mkdir(parents=True, exist_ok=True)
        save_cursor(entry.cursor_path, new_last_seen, imported)

    if recorder is not None:
        from ..mem_ops import emit_ops
        emit_ops(args.emit_plan, recorder.ops)
        print(f"Wrote {len(recorder.ops)} Mem ops -> {args.emit_plan} "
              "(replay via the agent session's Mem MCP; nothing written yet).")

    mode = "BACKFILL" if args.backfill else "LIVE"
    head = f"=== {entry.id} · {mode} · "
    if args.emit_plan:
        banner = "EMIT PLAN — ops recorded ==="
    elif args.dry_run:
        banner = "DRY RUN — no writes ==="
    else:
        banner = "COMMIT ==="
    print(head + banner)
    print(f"Planned: {plan.planned_count} -> {entry.collection or '(default)'}")
    if plan.pruned_count:
        print(f"Filtered (quality): {plan.pruned_count}")
    print(f"Result: created={results['created']} updated={results['updated']}"
          f" failed={results.get('failed', 0)}"
          f" deferred={results.get('deferred', 0)} (retry next run)")
    if args.emit_plan:
        print("Replay the ops plan from the agent session (Mem MCP: search by "
              "source_id, then create+file-to-collection or supersede).")
    elif args.dry_run:
        print("Nothing was written. Re-run with --commit (needs MEM_API_KEY), "
              "or --emit-plan <file> to record ops for the agent session.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.sources",
        description="Manage + run multi-source ingestion connectors.")
    p.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY,
                   help=f"Registry file (default: {DEFAULT_REGISTRY})")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    add = sub.add_parser("add", help="register a source (asks the live question)")
    add.add_argument("--id")
    add.add_argument("--type")
    add.add_argument("--collection")
    add.add_argument("--live", action="store_true",
                     help="mark as a live source (recurring re-check)")
    add.add_argument("--cadence", choices=CADENCES,
                     help="live cadence (default daily when --live)")
    add.set_defaults(func=_cmd_add)

    lst = sub.add_parser("list", help="show configured sources")
    lst.set_defaults(func=_cmd_list)

    rm = sub.add_parser("remove", help="drop a source")
    rm.add_argument("id")
    rm.set_defaults(func=_cmd_remove)

    run = sub.add_parser("run", help="run a source's ingest (dry-run by default)")
    run.add_argument("id")
    run.add_argument("--backfill", action="store_true",
                     help="one-time full history (ignore the cursor watermark)")
    run.add_argument("--since", default=None, help="override the resume watermark")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--no-transcripts", dest="enrich", action="store_false",
                     default=True)
    run.add_argument("--emit-plan", type=Path, default=None,
                     help="record a replayable Mem ops plan to this file (for "
                          "the agent session's Mem MCP) instead of writing")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=True)
    mode.add_argument("--commit", dest="dry_run", action="store_false")
    run.set_defaults(func=_cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s")
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
