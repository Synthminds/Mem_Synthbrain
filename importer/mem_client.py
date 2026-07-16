"""Mem.ai client interface and implementations.

The importer talks to Mem only through a `MemClient`. Three implementations:
  * `DryRunMemClient` — records intended ops, no I/O (the default everywhere).
  * `LiveMemClient` — writes to the Mem v0 REST API (`api.mem.ai/v0`): real
    `POST /mems` creates and `POST /mems/:id/append` appends. It is LIVE — a
    `--commit` run with `MEM_API_KEY` set and egress allowlisted WILL mutate
    Mem. Its ceiling is the v0 API itself: create + append only, no page
    supersede, no search, no collection assignment.
  * `mem_ops.OpRecordingMemClient` — records a structured, replayable ops plan
    for the scheduled agent session to execute through the Mem MCP, where the
    richer verbs (search / supersede / collection assignment) that v0 REST lacks
    ARE available.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

log = logging.getLogger("importer.mem")


@dataclass
class MemResult:
    """Structured result of a Mem operation (mirrors the rules' 'no bare strings')."""

    ok: bool
    note_id: str | None = None
    collection_id: str | None = None
    detail: str = ""


@runtime_checkable
class MemClient(Protocol):
    def search_notes(self, query: str) -> list[dict[str, Any]]: ...
    def create_note(
        self, title: str, body: str, collection: str | None, tags: list[str]
    ) -> MemResult: ...
    def update_note(
        self, note_id: str, body: str, tags: list[str]
    ) -> MemResult: ...


@dataclass
class DryRunMemClient:
    """Records intended operations without performing any I/O.

    Honours the 'read before write' rule: search_notes always returns empty
    (we cannot know real Mem state in a dry run), which the runner treats as
    'would create'. Every intended create/update is captured for reporting.
    """

    created: list[dict[str, Any]] = field(default_factory=list)
    updated: list[dict[str, Any]] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)

    def search_notes(self, query: str) -> list[dict[str, Any]]:
        self.searches.append(query)
        return []

    def create_note(
        self, title: str, body: str, collection: str | None, tags: list[str]
    ) -> MemResult:
        self.created.append(
            {"title": title, "collection": collection, "tags": tags, "chars": len(body)}
        )
        return MemResult(ok=True, note_id="dry-run", collection_id=collection or "")

    def update_note(self, note_id: str, body: str, tags: list[str]) -> MemResult:
        self.updated.append({"note_id": note_id, "tags": tags, "chars": len(body)})
        return MemResult(ok=True, note_id=note_id)


class LiveMemClient:
    """Writes to the Mem.ai REST API (api.mem.ai/v2).

    Contract: ``POST /v2/notes`` with header ``Authorization: Bearer <key>``
    and JSON ``{"content": "...", "collection_titles": [...]}``; the first
    line of content becomes the title and inline ``#hashtags`` become tags.
    v2 accepts ``collection_titles`` (case-insensitive exact match against
    existing collections) directly at creation time, so notes land filed —
    no separate filing pass needed, unlike the retired v0 API.

    v0 (``POST /v0/mems``, ``ApiAccessToken`` auth) was retired by Mem
    (HTTP 410 as of 2026-07) — this class targets v2 only.

    Requirements for a live run:
      * ``MEM_API_KEY`` set (generate in Mem -> Flows -> API).
      * Network egress to ``api.mem.ai`` allowlisted in the environment.

    Dedup is handled upstream by the cursor file, so ``search_notes`` is a
    no-op. ``update_note`` targets the old v0 append shape and is unverified
    against v2 — harmless today since ``search_notes`` always returns ``[]``,
    so ``execute_plan``'s update branch never calls it; fix before relying on
    live search/update.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base: str = "https://api.mem.ai/v2",
        min_interval: float = 0.5,
    ) -> None:
        self.api_key = api_key or os.environ.get("MEM_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "MEM_API_KEY is not set. Generate a key in Mem (Flows -> API) "
                "and export it (never commit it) before a --commit run."
            )
        self.base = base.rstrip("/")
        self.min_interval = min_interval
        self._last_req = 0.0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_req)
        if wait > 0:
            time.sleep(wait)
        self._last_req = time.monotonic()

    @staticmethod
    def _content(title: str, body: str, tags: list[str]) -> str:
        tagline = "Tags: " + " ".join("#" + t for t in tags) if tags else ""
        return "\n\n".join(p for p in (title, tagline, body) if p)

    def search_notes(self, query: str) -> list[dict[str, Any]]:
        # Dedup is enforced upstream via the cursor (imported Fieldy ids), so a
        # remote search is unnecessary here.
        return []

    def create_note(
        self, title: str, body: str, collection: str | None, tags: list[str]
    ) -> MemResult:
        body_payload: dict[str, Any] = {"content": self._content(title, body, tags)}
        if collection:
            body_payload["collection_titles"] = [collection]
        payload = json.dumps(body_payload).encode()
        req = urllib.request.Request(
            f"{self.base}/notes",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        self._throttle()
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            log.error("Mem create failed (%s): %s", exc.code, detail)
            return MemResult(ok=False, detail=f"{exc.code}: {detail}")
        note_id = str(data.get("id") or "")
        collection_ids = data.get("collection_ids") or []
        return MemResult(
            ok=bool(note_id), note_id=note_id,
            collection_id=",".join(collection_ids) if collection_ids else "",
            detail="created",
        )

    def update_note(
        self, note_id: str, body: str, tags: list[str]
    ) -> MemResult:
        # The v0 append shape (POST /v0/mems/:id/append) no longer exists (v0
        # is retired). The v2 update contract isn't verified yet, and this
        # method is unreachable from execute_plan today (search_notes always
        # returns [], so the update branch never fires) — fail loud instead
        # of silently POSTing to a guessed-wrong v2 URL.
        raise NotImplementedError(
            "LiveMemClient.update_note targets the retired v0 API; the v2 "
            "update contract needs to be verified against docs.mem.ai before "
            "this is safe to call."
        )
