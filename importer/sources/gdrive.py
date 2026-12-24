"""Google Drive connector — the flagship live source.

Split of concerns, per the approved plan: **acquisition** (list + download +
text-extract Drive files) is done by the scheduled agent session using the
Google Drive MCP, which writes a `manifest.json` into a staging directory;
**ingestion** (this module) is pure, deterministic, testable Python that reads
that manifest and projects each file into a classified importer `Note`. No
network, no MCP, no new dependency here — so the connector runs and tests
offline, and the flaky/authenticated part lives where the MCP already is.

Staging manifest shape (`<staging>/manifest.json`):
    {"files": [
        {"id": "1AbC…", "name": "Q3 Plan.gdoc", "mime_type": "…",
         "modified_time": "2026-07-02T14:30:00Z", "text": "<extracted text>",
         "web_url": "https://docs.google.com/…"}
    ]}

Conduits: **backfill** stages every in-scope file (`since=None`); **live**
stages only files changed since the cursor watermark. Dedup is cursor-based on
Drive `fileId` — a NEW file is created; a CHANGED file (known id, newer
`modified_time`) is pulled but skipped here and left for Phase C's supersede
(the watermark still advances past it, since a known id counts as resolved).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..notes import Note
from ..ontology import classify
from .base import InvalidTimestampError, SourceItem
from .cursor import instant_key, is_after, parse_instant

DEFAULT_COLLECTION = "Reference/Drive"
MANIFEST_NAME = "manifest.json"


@dataclass
class GDriveSource:
    """Adapts a staged Google Drive export to the generic `Source` protocol."""

    staging: Path
    collection: str = DEFAULT_COLLECTION
    min_chars: int = 0
    name: str = "gdrive"

    def _manifest(self) -> list[dict]:
        path = self.staging / MANIFEST_NAME
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        files = data.get("files", []) if isinstance(data, dict) else []
        # Keep every identified row, whatever its time, so the check in
        # iter_items sees a missing or empty time too (SAN-63 round 4 H2).
        return [f for f in files if isinstance(f, dict) and f.get("id")]

    def iter_items(self, since: str | None = None) -> Iterator[SourceItem]:
        files = self._manifest()
        # Check every row's time before any row is filtered, ordered or
        # written. A row whose time cannot be placed might come before any
        # other, so the whole pull fails and the cursor stays as it was
        # (SAN-63 round 3 M1). A missing, empty, null, false or zero time is
        # invalid too (round 4 H2).
        for f in files:
            stamp = f.get("modified_time")
            try:
                parse_instant(stamp)  # type: ignore[arg-type]
            except ValueError as exc:
                raise InvalidTimestampError(
                    f"Drive file {f['id']!r} has an invalid modified_time "
                    f"{stamp!r} ({exc})") from exc
        for f in sorted(files, key=lambda x: instant_key(x["modified_time"])):
            if is_after(f["modified_time"], since):
                yield SourceItem(
                    id=str(f["id"]),
                    title=(f.get("name") or str(f["id"])).strip(),
                    timestamp=str(f["modified_time"]),
                    body=(f.get("text") or "").strip(),
                    url=f.get("web_url"),
                    kind=f.get("mime_type", ""),
                    extra={"path": f.get("path")},
                )

    def _body(self, item: SourceItem) -> str:
        who = item.kind or "file"
        head = [f"> Google Drive · {who} · {item.timestamp}", ""]
        if item.url:
            head += [f"[Open in Drive]({item.url})", ""]
        return "\n".join(head) + item.body

    def to_note(self, item: SourceItem) -> Note:
        cls = classify(item.title, item.body, source="gdrive",
                       target_collection=self.collection, disposition="migrate")
        rel = f"gdrive/{item.id}.md"
        return Note(
            source_path=Path(rel),
            rel_path=rel,
            title=item.title or f"Drive file {item.id}",
            body=self._body(item),
            frontmatter={
                "source": "gdrive",
                "source_id": item.id,
                "modified_time": item.timestamp,
                "mime_type": item.kind,
                "node_type": cls.node_type.value,
            },
            tags=list(cls.tags),
            target_collection=self.collection,
            disposition="migrate",
            flags=["source:gdrive"],
        )

    def is_low_quality(self, item: SourceItem) -> bool:
        # An empty extraction (binary with no text yet) is noise; so is a body
        # under the optional floor.
        if not item.body.strip():
            return True
        return bool(self.min_chars and len(item.body.strip()) < self.min_chars)


def write_manifest(staging: Path, files: list[dict]) -> Path:
    """Helper for the agent-session acquisition step: persist the staging manifest.

    The agent uses the Google Drive MCP to gather `files` (each with id, name,
    mime_type, modified_time, extracted text, web_url) and calls this to hand off
    to the deterministic connector. Kept here so the shape stays in one place.
    """
    staging.mkdir(parents=True, exist_ok=True)
    path = staging / MANIFEST_NAME
    payload = {"files": files}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
