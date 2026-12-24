"""Fieldy AI -> Mem ingestion (pull-based, via the existing importer pipeline).

Fieldy exposes three surfaces (see Developer Settings): a Public REST API
(long-lived key), an MCP endpoint, and a 30-second transcription webhook. This
module implements the PULL path: fetch conversations from the Public API,
normalize them, turn each into an importer Note, and route them through the
same dry-run-by-default planner + MemClient the vault importer uses — so the
Mem-write gate, tag set, and search-before-write dedup all apply unchanged.

The unknown (Fieldy's raw JSON shape, endpoints, auth, pagination) is isolated
to ONE place: `LiveFieldyClient`, which maps raw responses to the normalized
`FieldyConversation`. It is intentionally unimplemented until the API docs are
confirmed (mirrors `LiveMemClient`). Everything else is testable today against
`FakeFieldyClient`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .mem_client import DryRunMemClient, MemClient
from .notes import Note
from .ontology import Classification, classify
from .planner import ImportPlan, PlannedNote
from .sources.base import InvalidTimestampError, SourceError, SourceItem
from .sources.cursor import (
    first_invalid_bound,
    instant_key,
    is_after,
    load_cursor,
    parse_instant,
    resume_floor,
    save_cursor,
)
from .sources.runner import run_source
from .tags import slugify

log = logging.getLogger("importer.fieldy")

API_BASE = "https://api.fieldy.ai/api/public/v2"
DEFAULT_COLLECTION = "Reference/Fieldy"
# Cursor is local state (last-seen + imported ids) — never committed.
DEFAULT_CURSOR = Path(".fieldy-cursor.json")


@dataclass
class FieldyConversation:
    """Normalized Fieldy conversation — the stable contract the rest builds on.

    The Live client maps Fieldy's raw JSON into this; nothing downstream depends
    on Fieldy's actual field names, so the API schema can change without
    touching the transform, tagging, planning, or tests.
    """

    id: str
    title: str
    started_at: str               # ISO-8601
    transcript: str
    summary: str | None = None
    participants: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    url: str | None = None
    conv_type: str = "FULL"        # Fieldy's FULL | BRIEF
    ended_at: str = ""             # ISO-8601; bounds the /transcriptions fetch


@runtime_checkable
class FieldyClient(Protocol):
    def iter_conversations(
        self, since: str | None = None
    ) -> Iterator[FieldyConversation]: ...


def _check_started_at(cid: str, started_at: str) -> None:
    """Raise InvalidTimestampError unless `started_at` is a valid instant.

    A conversation's start time orders the resume frontier, so one that cannot
    be placed fails the whole pull (SAN-63 round 3 M1).
    """
    try:
        parse_instant(started_at)
    except ValueError as exc:
        raise InvalidTimestampError(
            f"Fieldy conversation {cid!r} has an invalid start time "
            f"{started_at!r} ({exc})") from exc


@dataclass
class FakeFieldyClient:
    """In-memory client for tests and dry-run demos — no network."""

    conversations: list[FieldyConversation] = field(default_factory=list)

    def iter_conversations(
        self, since: str | None = None
    ) -> Iterator[FieldyConversation]:
        for conv in self.conversations:
            _check_started_at(conv.id, conv.started_at)
        for conv in sorted(self.conversations, key=lambda c: instant_key(c.started_at)):
            if is_after(conv.started_at, since):
                yield conv


class FieldyAPIError(SourceError):
    """A recoverable Fieldy Public API response (the runner defers + retries)."""


class LiveFieldyClient:
    """Fieldy Public API client (REST v2).

    Maps Fieldy's raw conversation JSON onto the normalized
    `FieldyConversation` — the only schema-dependent piece. Auth is a long-lived
    key (`Authorization: Bearer <key>`) read from FIELDY_API_KEY; it is never
    hardcoded or committed. Uses only stdlib urllib (no new dependency). Respects
    the documented 30-requests/60-seconds limit by backing off on HTTP 429.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base: str = API_BASE,
        page_size: int = 50,
        min_interval: float = 2.1,
    ) -> None:
        self.api_key = api_key or os.environ.get("FIELDY_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "FIELDY_API_KEY is not set. Export the Fieldy Public API key "
                "(never commit it) before a live run."
            )
        self.base = base.rstrip("/")
        self.page_size = page_size
        # Stay under the documented 30 req / 60 s limit: >=2.0s between requests.
        self.min_interval = min_interval
        self._last_req = 0.0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_req)
        if wait > 0:
            time.sleep(wait)
        self._last_req = time.monotonic()

    def _get(self, path: str, params: dict[str, object]) -> dict:
        self._throttle()
        url = f"{self.base}{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            },
        )
        attempts = 8
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last = attempt == attempts - 1
                # 429 = rate limited (30/60s): wait out the cooldown.
                if exc.code == 429 and not last:
                    log.warning("Fieldy rate limit; backing off 60s")
                    time.sleep(61)
                    continue
                # 401 on a data endpoint is observed to be TRANSIENT for
                # freshly-issued keys (identity works, data access propagates /
                # flickers under bursts). Treat as retryable with backoff.
                if exc.code == 401 and not last:
                    log.warning("Fieldy 401 on %s (attempt %d/%d) — data endpoint "
                                "flickers in multi-minute windows; backing off 30s",
                                path, attempt + 1, attempts)
                    time.sleep(30)
                    continue
                body = exc.read().decode("utf-8", "replace")[:200]
                raise FieldyAPIError(f"GET {path} -> {exc.code}: {body}") from exc
        raise FieldyAPIError(f"GET {path}: retries exhausted")

    @staticmethod
    def _to_conversation(raw: dict) -> FieldyConversation:
        return FieldyConversation(
            id=raw["id"],
            title=(raw.get("title") or "").strip(),
            started_at=raw.get("startTime", ""),
            transcript=(raw.get("content") or "").strip(),
            summary=raw.get("summary"),
            participants=list(raw.get("speakers") or []),
            topics=list(raw.get("keywords") or []),
            url=None,
            conv_type=raw.get("type") or "FULL",
            ended_at=raw.get("endTime") or "",
        )

    def transcript_text(
        self, start: str, end: str | None = None, max_lines: int = 5000
    ) -> str:
        """Full transcript for a time window, as `speaker: text` lines.

        Fieldy stores the actual spoken text in /transcriptions (the conversation
        object's `content` is empty), so a note's body must come from here.
        Paginated + throttled like everything else; capped at `max_lines`.
        """
        if not start:
            return ""
        lines: list[str] = []
        cursor: str | None = None
        while True:
            params: dict[str, object] = {
                "startTime": start, "pageSize": 50, "order": "asc",
            }
            if end:
                params["endTime"] = end
            if cursor:
                params["cursor"] = cursor
            data = self._get("/transcriptions", params)
            for it in data.get("items", []):
                speaker = (it.get("speaker") or "?").strip()
                text = (it.get("text") or "").strip()
                if text:
                    lines.append(f"{speaker}: {text}")
                    if len(lines) >= max_lines:
                        return "\n".join(lines)
            cursor = data.get("nextCursor")
            if not cursor:
                break
        return "\n".join(lines)

    def iter_conversations(
        self, since: str | None = None
    ) -> Iterator[FieldyConversation]:
        start = since or "2000-01-01T00:00:00Z"
        end = datetime.now(UTC).isoformat()
        cursor: str | None = None
        while True:
            params: dict[str, object] = {
                "startTime": start,
                "endTime": end,
                "mode": "starts-in-range",
                "pageSize": self.page_size,
            }
            if cursor:
                params["cursor"] = cursor
            data = self._get("/conversations", params)
            for raw in data.get("items", []):
                conv = self._to_conversation(raw)
                _check_started_at(conv.id, conv.started_at)
                yield conv
            cursor = data.get("nextCursor")
            if not cursor:
                break

    def whoami(self) -> str:
        """Return the authenticated account email (cheap auth check)."""
        return self._get("/user/me", {}).get("email", "")


def fieldy_classification(conv: FieldyConversation) -> Classification:
    """Run a conversation through the ontology classifier (type, lifecycle…)."""
    return classify(
        conv.title,
        conv.transcript,
        {"summary": conv.summary} if conv.summary else None,
        source="fieldy",
        participants=conv.participants,
    )


def fieldy_tags(conv: FieldyConversation) -> list[str]:
    """Mem tag set for a Fieldy conversation (full set at creation time).

    Delegates the type/lifecycle/status/source facets to the shared ontology
    classifier — so a multi-party call becomes `#type/meeting`, everything is
    `#para/resource`, etc. — then layers Fieldy keyword topics as `#domain/*`.
    """
    c = fieldy_classification(conv)
    tags = list(c.tags)
    for topic in conv.topics:
        t = f"domain/{slugify(topic)}"
        if t not in tags:
            tags.append(t)
    return tags


def build_body(conv: FieldyConversation) -> str:
    """Render a conversation into a Mem note body (summary first, then transcript)."""
    who = ", ".join(conv.participants) if conv.participants else "—"
    lines = [f"> Fieldy conversation · {conv.started_at} · {who}", ""]
    if conv.summary:
        lines += ["## Summary", conv.summary.strip(), ""]
    lines += ["## Transcript", conv.transcript.strip()]
    if conv.url:
        lines += ["", f"[Open in Fieldy]({conv.url})"]
    return "\n".join(lines)


def conversation_to_note(
    conv: FieldyConversation, collection: str = DEFAULT_COLLECTION
) -> Note:
    """Transform a normalized conversation into an importer Note."""
    title = conv.title.strip() or f"Fieldy conversation {conv.started_at}"
    rel = f"fieldy/{conv.id}.md"
    node_type = fieldy_classification(conv).node_type
    return Note(
        source_path=Path(rel),
        rel_path=rel,
        title=title,
        body=build_body(conv),
        frontmatter={"source": "fieldy", "fieldy_id": conv.id,
                     "started_at": conv.started_at, "node_type": node_type.value},
        tags=fieldy_tags(conv),
        target_collection=collection,
        disposition="migrate",
        flags=["source:fieldy"],
    )


def plan_conversations(
    convs: Iterable[FieldyConversation],
    collection: str = DEFAULT_COLLECTION,
    known_ids: set[str] | None = None,
    min_chars: int = 0,
    skip_brief: bool = False,
) -> ImportPlan:
    """Build an ImportPlan, with dedup and an optional quality filter.

    Fieldy records continuously (~1k conversations/month), so most are trivial.
    `skip_brief` drops Fieldy's BRIEF-type conversations; `min_chars` drops any
    whose transcript is shorter than the threshold. Filtered ids are recorded in
    `plan.pruned_thin` for the report (already-imported ids are silently skipped).
    """
    known = known_ids or set()
    plan = ImportPlan()
    for conv in convs:
        if conv.id in known:
            continue
        if skip_brief and conv.conv_type == "BRIEF":
            plan.pruned_thin.append(conv.id)
            continue
        if min_chars and len(conv.transcript.strip()) < min_chars:
            plan.pruned_thin.append(conv.id)
            continue
        note = conversation_to_note(conv, collection)
        plan.planned.append(PlannedNote(note=note, subtree_path="fieldy"))
    return plan


def _conv_to_item(conv: FieldyConversation) -> SourceItem:
    """Map a Fieldy conversation onto the framework's normalized SourceItem."""
    return SourceItem(
        id=conv.id,
        title=conv.title,
        timestamp=conv.started_at,
        body=conv.transcript,
        summary=conv.summary,
        participants=list(conv.participants),
        topics=list(conv.topics),
        url=conv.url,
        kind=conv.conv_type,
        extra={"ended_at": conv.ended_at},
    )


def _item_to_conv(item: SourceItem) -> FieldyConversation:
    """Inverse of `_conv_to_item` — reconstruct a conversation from an item.

    Lossless round-trip, so the (possibly enriched) item projects back through
    the existing `conversation_to_note` / `fieldy_tags` / `build_body`.
    """
    return FieldyConversation(
        id=item.id,
        title=item.title,
        started_at=item.timestamp,
        transcript=item.body,
        summary=item.summary,
        participants=list(item.participants),
        topics=list(item.topics),
        url=item.url,
        conv_type=item.kind or "FULL",
        ended_at=str(item.extra.get("ended_at", "")),
    )


@dataclass
class FieldySource:
    """Adapts a `FieldyClient` to the generic `Source` protocol.

    Fieldy's quality knobs (`skip_brief`, `min_chars`) live here as the source's
    own config; enrichment pulls the real transcript (Fieldy's conversation
    `content` is always empty) only for non-BRIEF conversations, to bound the
    /transcriptions calls.
    """

    client: FieldyClient
    collection: str = DEFAULT_COLLECTION
    skip_brief: bool = False
    min_chars: int = 0
    name: str = "fieldy"

    def iter_items(self, since: str | None = None) -> Iterator[SourceItem]:
        for conv in self.client.iter_conversations(since=since):
            yield _conv_to_item(conv)

    def to_note(self, item: SourceItem) -> Note:
        return conversation_to_note(_item_to_conv(item), self.collection)

    def needs_enrich(self, item: SourceItem) -> bool:
        return item.kind != "BRIEF" and not item.body.strip()

    def enrich(self, item: SourceItem) -> None:
        fetch = getattr(self.client, "transcript_text", None)
        if fetch is None:
            return
        item.body = fetch(item.timestamp, item.extra.get("ended_at") or None)

    def is_low_quality(self, item: SourceItem) -> bool:
        if self.skip_brief and item.kind == "BRIEF":
            return True
        return bool(self.min_chars and len(item.body.strip()) < self.min_chars)


def run(
    client: FieldyClient,
    mem: MemClient,
    collection: str = DEFAULT_COLLECTION,
    since: str | None = None,
    known_ids: set[str] | None = None,
    limit: int = 0,
    min_chars: int = 0,
    skip_brief: bool = False,
    enrich: bool = True,
    on_note_done: Callable[[PlannedNote], None] | None = None,
) -> tuple[ImportPlan, dict[str, Any]]:
    """Pull conversations, plan them (with quality filter), execute via MemClient.

    `enrich` fills each kept conversation's transcript from /transcriptions
    (Fieldy's conversation `content` is always empty). Only non-BRIEF
    conversations are enriched, to bound transcript API calls.

    Thin wrapper over `sources.runner.run_source`: builds a `FieldySource`
    (carrying Fieldy's `skip_brief` / `min_chars` quality knobs) and delegates
    the pull → enrich → plan → execute → frontier machinery. Partial-pull
    tolerance, transcript-defer, resumable `on_note_done`, and the safe
    `safe_last_seen` watermark all live in the shared runner now (see its
    docstring).
    """
    source = FieldySource(
        client, collection=collection, skip_brief=skip_brief, min_chars=min_chars
    )
    return run_source(
        source, mem, since=since, known_ids=known_ids, limit=limit,
        enrich=enrich, on_item_done=on_note_done,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.fieldy",
        description="Pull Fieldy AI conversations into Mem (dry-run by default).",
    )
    p.add_argument("--collection", default=DEFAULT_COLLECTION,
                   help=f"Target Mem collection (default: {DEFAULT_COLLECTION})")
    p.add_argument("--since", default=None,
                   help="Only conversations after this ISO timestamp "
                        "(default: the saved cursor)")
    p.add_argument("--cursor", type=Path, default=DEFAULT_CURSOR,
                   help="Path to the local incremental cursor file")
    p.add_argument("--limit", type=int, default=0, help="Cap conversations (0 = all)")
    p.add_argument("--min-chars", type=int, default=0,
                   help="Quality filter: skip conversations whose transcript is "
                        "shorter than N chars (0 = keep all)")
    p.add_argument("--skip-brief", action="store_true",
                   help="Quality filter: skip Fieldy BRIEF-type conversations")
    p.add_argument("--no-transcripts", dest="enrich", action="store_false",
                   default=True,
                   help="Don't fetch /transcriptions text (bodies = summary only)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=True,
                      help="Log intended Mem writes only (DEFAULT)")
    mode.add_argument("--commit", dest="dry_run", action="store_false",
                      help="Perform real writes (blocked: Live clients not wired)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    cursor = load_cursor(args.cursor)
    saved = cursor.get("last_seen")
    # Only an omitted --since falls back to the saved cursor: an empty one is
    # an invalid bound (SAN-63 round 3 M3).
    since = args.since if args.since is not None else saved
    known_ids = set(cursor.get("imported_ids", []))
    # Reject any bound this run uses that is not a real ISO-8601 instant
    # before anything runs: the --since and the saved cursor, which also sets
    # this run's floor. A bad bound is never sent or saved, and the cursor
    # bytes stay as they were.
    bad = first_invalid_bound([("--since", args.since),
                               (f"the saved cursor {args.cursor}", saved)])
    if bad is not None:
        log.error("%s is not a valid ISO-8601 timestamp (%r); nothing was run "
                  "and the cursor is unchanged.", *bad)
        return 2

    # Mem side: dry-run records intents; --commit is still gated by LiveMemClient.
    if args.dry_run:
        mem: MemClient = DryRunMemClient()
    else:
        try:
            from .mem_client import LiveMemClient
            mem = LiveMemClient()  # type: ignore[assignment]
        except (NotImplementedError, RuntimeError) as exc:
            log.error("%s", exc)
            return 3

    # Fieldy side: pull live when a key is present (even in dry-run — reads only),
    # otherwise fall back to an empty client so the command still runs.
    try:
        client: FieldyClient = LiveFieldyClient()
    except RuntimeError as exc:  # no API key: there is nothing to pull
        log.warning("%s Using empty client (no conversations).", exc)
        client = FakeFieldyClient([])
    else:
        # A refused identity check is a refused pull, not "no conversations":
        # stop before any request or write, so the cursor bytes stay as they
        # were (SAN-63 round 3 M2).
        try:
            who = client.whoami()
        except RuntimeError as exc:
            log.error("Fieldy refused the identity check (%s); nothing was "
                      "pulled and the cursor is unchanged.", exc)
            return 4
        log.info("Fieldy: authenticated as %s", who)

    # Resumability: persist imported ids after EVERY successful Mem write, so
    # an aborted backfill (Fieldy 401 window, ^C, container death) resumes
    # where it stopped. `last_seen` is NOT advanced here — mid-run we cannot
    # know whether earlier conversations are still unresolved; only the
    # frontier computed by run() may move it (advancing past a deferred/failed
    # conversation would drop it forever). Dedup is id-based, so re-pulling
    # the overlap is safe. Dry-run persists nothing.
    imported = set(known_ids)
    prior_last_seen = cursor.get("last_seen")
    # An earlier --since widens the window: never save a watermark past this
    # run's start until a complete group is proven (see `resume_floor`).
    floor = resume_floor(prior_last_seen, since)

    def _persist(pn: PlannedNote) -> None:
        fid = pn.note.frontmatter.get("fieldy_id")
        if fid:
            imported.add(str(fid))
        save_cursor(args.cursor, floor, imported)

    on_done = None if args.dry_run else _persist
    try:
        plan, results = run(
            client, mem, args.collection, since, known_ids, args.limit,
            min_chars=args.min_chars, skip_brief=args.skip_brief, enrich=args.enrich,
            on_note_done=on_done,
        )
    except KeyboardInterrupt:
        log.warning("interrupted — cursor already reflects completed writes; "
                    "re-run the same command to resume")
        return 130
    except FieldyAPIError as exc:
        log.error("Fieldy API error: %s", exc)
        return 4

    # A row with an invalid time fails the whole pull: nothing was written,
    # so the cursor bytes stay as they were (SAN-63 round 3 M1).
    if results.get("invalid_timestamp"):
        log.error("%s; nothing was written and the cursor is unchanged. Fix "
                  "the source row and run again.", results["invalid_timestamp"])
        return 4

    # The source refused the first request: nothing was pulled, so this run
    # proves nothing about the window. Keep the cursor as it was and fail.
    if results.get("pull_error") is not None and not results.get("pulled"):
        log.error("Fieldy rejected the first request (%s); the cursor is "
                  "unchanged. Fix the bound and run again.", results["pull_error"])
        return 4

    if not args.dry_run:
        # Frontier may be None (no complete group yet) — keep the floor.
        safe = results.get("safe_last_seen")
        new_last_seen = safe if safe is not None else floor
        save_cursor(args.cursor, new_last_seen, imported)

    print("=== Fieldy -> Mem • DRY RUN — no writes ===" if args.dry_run
          else "=== Fieldy -> Mem • COMMIT ===")
    print(f"Planned conversations: {plan.planned_count} -> {args.collection}")
    if plan.pruned_count:
        print(f"Filtered out (quality): {plan.pruned_count}")
    print(f"Result: created={results['created']} updated={results['updated']}"
          f" failed={results.get('failed', 0)}"
          f" deferred={results.get('deferred', 0)} (retry next run)")
    if args.verbose:
        for pn in plan.planned:
            print(f"  - {pn.note.title}  [{', '.join(pn.note.tags)}]")
    if args.dry_run:
        print("Nothing was written. Re-run with --commit (needs MEM_API_KEY + "
              "egress to api.mem.ai) to write to Mem.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
