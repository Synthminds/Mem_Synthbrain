"""Load and validate the Phase 1 triage manifest (phase1-triage.json).

The manifest is the source of truth for which vault subtrees migrate and where.
The importer never hardcodes dispositions — it reads them from here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# Dispositions the importer understands. Keep in sync with the manifest's
# top-level "dispositions" documentation block.
VALID_DISPOSITIONS = frozenset(
    {"migrate", "migrate-selective", "archive-only", "drop", "infrastructure"}
)

# Dispositions that result in a planned Mem write (subject to selective review).
IMPORTING_DISPOSITIONS = frozenset({"migrate", "migrate-selective"})


class ManifestError(ValueError):
    """Raised when the manifest is structurally invalid."""


@dataclass(frozen=True)
class Subtree:
    path: str
    md: int
    disposition: str
    target: str | None = None
    pilot: bool = False
    flags: list[str] = field(default_factory=list)

    @property
    def imports(self) -> bool:
        """True if this subtree contributes planned Mem writes."""
        return self.disposition in IMPORTING_DISPOSITIONS

    @property
    def selective(self) -> bool:
        return self.disposition == "migrate-selective"


@dataclass(frozen=True)
class Manifest:
    version: str
    status: str
    subtrees: list[Subtree]

    def importing(self) -> list[Subtree]:
        return [s for s in self.subtrees if s.imports]

    def pilot(self) -> Subtree | None:
        for s in self.subtrees:
            if s.pilot:
                return s
        return None

    def by_path(self, path: str) -> Subtree | None:
        for s in self.subtrees:
            if s.path == path:
                return s
        return None


def load_manifest(path: str | Path) -> Manifest:
    """Parse and validate the manifest JSON. Raises ManifestError on problems."""
    p = Path(path)
    if not p.is_file():
        raise ManifestError(f"Manifest not found: {p}")

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # surface a clear, actionable error
        raise ManifestError(f"Manifest is not valid JSON: {exc}") from exc

    if not isinstance(raw, dict) or "subtrees" not in raw:
        raise ManifestError("Manifest must be an object with a 'subtrees' array.")

    subtrees: list[Subtree] = []
    for i, entry in enumerate(raw["subtrees"]):
        if "path" not in entry or "disposition" not in entry:
            raise ManifestError(f"subtrees[{i}] missing 'path' or 'disposition'.")
        disp = entry["disposition"]
        if disp not in VALID_DISPOSITIONS:
            raise ManifestError(
                f"subtrees[{i}] ('{entry['path']}') has unknown disposition "
                f"'{disp}'. Valid: {sorted(VALID_DISPOSITIONS)}"
            )
        # An importing subtree must declare a target collection.
        target = entry.get("target")
        if disp in IMPORTING_DISPOSITIONS and not target:
            raise ManifestError(
                f"subtrees[{i}] ('{entry['path']}') is '{disp}' but has no target."
            )
        subtrees.append(
            Subtree(
                path=entry["path"],
                md=int(entry.get("md", 0)),
                disposition=disp,
                target=target,
                pilot=bool(entry.get("pilot", False)),
                flags=list(entry.get("flags", [])),
            )
        )

    return Manifest(
        version=str(raw.get("manifest_version", "0")),
        status=str(raw.get("status", "unknown")),
        subtrees=subtrees,
    )
