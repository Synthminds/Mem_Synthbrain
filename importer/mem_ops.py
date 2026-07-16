"""Executable Mem operation plans — the bridge from the connector to the agent.

The standalone connector can't reach the Mem MCP (that lives in the scheduled
agent session), and REST create (`POST /v2/notes`) has no page-supersede verb —
it can file a new note into a collection via `collection_titles`, but it can't
update an existing one. So instead of writing, the connector can RECORD a
structured plan of intended Mem operations that the agent session then replays
through the Mem MCP tools (`create_note` / `update_note` / `trash_note` /
`add_note_to_collection`), where that richer verb exists.

Each op is an **upsert keyed on `source_id`**: the agent searches Mem for an
existing note carrying that id and either creates a new note (filing it into the
target collection) or supersedes the old one — so a re-imported / changed source
item updates its note instead of duplicating. `OpRecordingMemClient` implements
the optional `write_note(note)` fast-path that `planner.execute_plan` prefers, so
it sees the full `Note` (frontmatter `source_id`, target collection) that the
decomposed `create_note(...)` signature drops.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .mem_client import MemResult
from .notes import Note

OPS_VERSION = 1
# Embedded in a created note's body so a later run can find it by full-text
# search and supersede it. The agent-session runbook reads/writes this marker.
ID_MARKER = "synthbrain:source_id"


@dataclass
class MemOp:
    """One intended Mem operation for the agent session to execute via MCP."""

    kind: str                       # currently: "upsert"
    source_id: str | None           # stable id — how the agent matches for supersede
    title: str
    body: str
    tags: list[str] = field(default_factory=list)
    collection: str | None = None

    def marker(self) -> str:
        """A body line that stamps the source id for later supersede lookup."""
        return f"<!-- {ID_MARKER}={self.source_id} -->" if self.source_id else ""


def _source_id(note: Note) -> str | None:
    fm = note.frontmatter
    sid = fm.get("source_id") or fm.get("fieldy_id")
    return str(sid) if sid else None


@dataclass
class OpRecordingMemClient:
    """A `MemClient` that records an executable ops plan instead of writing.

    Distinct from `DryRunMemClient` (which discards intent): this persists the
    ops so the agent session can replay them through Mem MCP with real
    supersede + collection assignment. Implements `write_note` (the rich
    fast-path) plus the base `MemClient` methods for compatibility.
    """

    ops: list[MemOp] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)

    # Rich path — preferred by execute_plan; sees the whole Note.
    def write_note(self, note: Note) -> MemResult:
        self.ops.append(MemOp(
            kind="upsert",
            source_id=_source_id(note),
            title=note.title,
            body=note.body,
            tags=list(note.tags),
            collection=note.target_collection,
        ))
        return MemResult(ok=True, note_id="op-recorded", detail="upsert")

    # Base MemClient surface (kept so it's a drop-in wherever MemClient is used).
    def search_notes(self, query: str) -> list[dict]:
        self.searches.append(query)
        return []

    def create_note(
        self, title: str, body: str, collection: str | None, tags: list[str]
    ) -> MemResult:
        self.ops.append(MemOp("upsert", None, title, body, list(tags), collection))
        return MemResult(ok=True, note_id="op-recorded", detail="upsert")

    def update_note(self, note_id: str, body: str, tags: list[str]) -> MemResult:
        self.ops.append(MemOp("upsert", note_id, "", body, list(tags), None))
        return MemResult(ok=True, note_id=note_id, detail="upsert")


def emit_ops(path: Path, ops: list[MemOp]) -> Path:
    """Persist an ops plan (atomic) for the agent session to replay."""
    payload = {"version": OPS_VERSION, "ops": [asdict(op) for op in ops]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_ops(path: Path) -> list[MemOp]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [MemOp(**raw) for raw in data.get("ops", [])]


def replay_ops(
    ops: list[MemOp],
    mem: Any,
    ledger_path: Path,
    *,
    limit: int = 0,
) -> dict[str, int]:
    """Replay an ops plan through a MemClient, resumably.

    The ledger (source_id → note_id) makes replay idempotent: ops whose
    source_id is already in the ledger are skipped, and the ledger is rewritten
    atomically after EVERY successful write, so an aborted replay resumes where
    it stopped. Ops without a source_id are keyed by title (best effort).

    Works with any MemClient; with the REST `LiveMemClient` this is the real
    "pipe everything into Mem" run (create-only — the MCP replay path adds
    supersede). The id marker is appended to each body so MCP-side supersede
    can find these notes later.
    """
    ledger: dict[str, str] = {}
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

    def _save() -> None:
        tmp = ledger_path.with_suffix(ledger_path.suffix + ".tmp")
        tmp.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
        tmp.replace(ledger_path)

    done = skipped = failed = 0
    for op in ops:
        key = op.source_id or f"title:{op.title}"
        if key in ledger:
            skipped += 1
            continue
        body = op.body if not op.marker() else f"{op.body}\n\n{op.marker()}"
        res = mem.create_note(op.title, body, op.collection, op.tags)
        if res.ok:
            ledger[key] = res.note_id or ""
            _save()
            done += 1
        else:
            failed += 1
        if limit and done >= limit:
            break
    return {"replayed": done, "skipped": skipped, "failed": failed}
