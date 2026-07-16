"""Discover vault notes and build Note models from them."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .frontmatter import parse_frontmatter
from .manifest import Subtree
from .tags import build_tags


@dataclass
class Note:
    source_path: Path
    rel_path: str
    title: str
    body: str
    frontmatter: dict[str, Any]
    tags: list[str]
    target_collection: str | None
    disposition: str
    flags: list[str] = field(default_factory=list)


def _clean_title(path: Path) -> str:
    """Note title from filename, fixing the `.md.md` double-extension quirk."""
    name = path.name
    while name.endswith(".md"):
        name = name[: -len(".md")]
    return name.strip()


def discover_notes(root: Path, subtree: Subtree) -> Iterator[Path]:
    """Yield markdown files under a subtree, skipping attachment folders.

    `_attachments/` and `attachments/` directories hold binaries that are
    handled by the attachment pass, not as notes. Hidden dirs are skipped.
    """
    base = root / subtree.path
    if not base.exists():
        return
    for p in sorted(base.rglob("*.md")):
        parts = {seg.lower() for seg in p.relative_to(base).parts}
        if "_attachments" in parts or "attachments" in parts:
            continue
        if any(seg.startswith(".") for seg in p.relative_to(base).parts):
            continue
        yield p


def build_note(path: Path, subtree: Subtree, root: Path) -> Note:
    """Read a markdown file and assemble its Note model with the Mem tag set."""
    text = path.read_text(encoding="utf-8", errors="replace")
    meta, body = parse_frontmatter(text)
    title = str(meta.get("title") or _clean_title(path))
    tags = build_tags(subtree.disposition, subtree.target, meta)
    return Note(
        source_path=path,
        rel_path=str(path.relative_to(root)),
        title=title,
        body=body,
        frontmatter=meta,
        tags=tags,
        target_collection=subtree.target,
        disposition=subtree.disposition,
        flags=list(subtree.flags),
    )
