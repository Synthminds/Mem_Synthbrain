"""Per-source configuration — the `sources.json` registry.

Records, for each connected source, the two things the two-conduit model needs:
its **mode** (`backfill-only` — one-time historical load; or `live` — plus a
recurring re-check) and, for live sources, its **cadence**. This is the durable
answer to the "does this source need live updates, and how often?" question the
interactive `add` command asks. Secrets never live here — only the source's
non-secret shape; API keys stay in env (per the secrets rule).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REGISTRY_VERSION = 1
DEFAULT_REGISTRY = Path("sources.json")
CURSOR_DIR = Path(".synthbrain-cursors")

MODES = ("backfill-only", "live")
CADENCES = ("manual", "hourly", "daily", "weekly")


class RegistryError(ValueError):
    """Malformed registry file or invalid source entry."""


@dataclass
class RegistrySource:
    id: str
    type: str                       # connector kind: fieldy | gdrive | file_drop | …
    mode: str = "backfill-only"     # backfill-only | live
    cadence: str = "manual"         # manual | hourly | daily | weekly (live only)
    collection: str | None = None   # target Mem collection
    params: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.id:
            raise RegistryError("source id is required")
        if self.mode not in MODES:
            raise RegistryError(f"{self.id}: mode must be one of {MODES}")
        if self.cadence not in CADENCES:
            raise RegistryError(f"{self.id}: cadence must be one of {CADENCES}")
        # A backfill-only source is one-time by definition; a live source needs a
        # real recurring cadence.
        if self.mode == "live" and self.cadence == "manual":
            raise RegistryError(
                f"{self.id}: a 'live' source needs a cadence "
                f"(hourly|daily|weekly), not 'manual'")

    @property
    def cursor_path(self) -> Path:
        return CURSOR_DIR / f"{self.id}.json"


def load_registry(path: Path = DEFAULT_REGISTRY) -> list[RegistrySource]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "sources" not in data:
        raise RegistryError(f"{path}: expected an object with a 'sources' array")
    out: list[RegistrySource] = []
    for raw in data["sources"]:
        src = RegistrySource(
            id=raw["id"],
            type=raw["type"],
            mode=raw.get("mode", "backfill-only"),
            cadence=raw.get("cadence", "manual"),
            collection=raw.get("collection"),
            params=raw.get("params", {}),
        )
        src.validate()
        out.append(src)
    return out


def save_registry(sources: list[RegistrySource], path: Path = DEFAULT_REGISTRY) -> None:
    for s in sources:
        s.validate()
    payload = {"version": REGISTRY_VERSION,
               "sources": [asdict(s) for s in sources]}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def upsert_source(
    source: RegistrySource, path: Path = DEFAULT_REGISTRY
) -> list[RegistrySource]:
    """Add `source`, or replace the existing entry with the same id (idempotent)."""
    source.validate()
    sources = [s for s in load_registry(path) if s.id != source.id]
    sources.append(source)
    sources.sort(key=lambda s: s.id)
    save_registry(sources, path)
    return sources


def remove_source(source_id: str, path: Path = DEFAULT_REGISTRY) -> bool:
    sources = load_registry(path)
    kept = [s for s in sources if s.id != source_id]
    if len(kept) == len(sources):
        return False
    save_registry(kept, path)
    return True
