"""Map a vault note to the Mem.ai tag set.

Per CLAUDE.md, every Mem note gets the full tag set at creation time:
  #status/* #type/* #domain/* #project/* #priority/*

Tags are derived from (a) the subtree's disposition + target collection and
(b) any tags already present in the note's front-matter. These are pure
functions so the mapping is easy to unit-test against hand-verified values.
"""

from __future__ import annotations

import re
from typing import Any

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    """Lowercase, hyphenate, strip non-alphanumerics. Emoji/spaces -> hyphens."""
    return _SLUG_RE.sub("-", value.strip().lower()).strip("-")


def _status_tag(disposition: str) -> str:
    return "status/archived" if disposition == "archive-only" else "status/active"


def _type_tag(target: str | None) -> str:
    if target and target.startswith("Projects/"):
        return "type/project"
    if target and target.startswith("Reference/"):
        return "type/reference"
    return "type/idea"


def _project_tag(target: str | None) -> str | None:
    if target and target.startswith("Projects/"):
        name = target.split("/", 1)[1]
        return f"project/{slugify(name)}"
    return None


def _domain_tag(target: str | None) -> str | None:
    """Best-effort domain from the target area's leaf segment."""
    if not target:
        return None
    leaf = target.split("/")[-1]
    return f"domain/{slugify(leaf)}"


def _frontmatter_tags(meta: dict[str, Any]) -> list[str]:
    """Pull and normalise any tags already on the note.

    Accepts `tags` as a list or a comma/space-separated string. Strips a
    leading '#'. Returns slugged tag bodies, preserving an existing namespace
    (e.g. 'status/active' stays as-is).
    """
    raw = meta.get("tags")
    if raw is None:
        return []
    if isinstance(raw, str):
        items = re.split(r"[,\s]+", raw)
    elif isinstance(raw, (list, tuple)):
        items = [str(x) for x in raw]
    else:
        return []

    out: list[str] = []
    for item in items:
        t = str(item).strip().lstrip("#")
        if not t:
            continue
        # Preserve namespaced tags; slug each path segment.
        out.append("/".join(slugify(seg) for seg in t.split("/")))
    return out


def build_tags(
    disposition: str,
    target: str | None,
    meta: dict[str, Any] | None = None,
    default_priority: str = "priority/medium",
) -> list[str]:
    """Return the de-duplicated, ordered Mem tag set for a note."""
    meta = meta or {}
    tags: list[str] = [_status_tag(disposition), _type_tag(target)]

    domain = _domain_tag(target)
    if domain:
        tags.append(domain)
    project = _project_tag(target)
    if project:
        tags.append(project)
    tags.append(default_priority)

    # Merge any pre-existing front-matter tags, without clobbering the
    # canonical namespaces we just set.
    existing_namespaces = {t.split("/", 1)[0] for t in tags}
    for ft in _frontmatter_tags(meta):
        ns = ft.split("/", 1)[0]
        # Only add a front-matter tag if it introduces a new namespace or a
        # new value we don't already have.
        if ft not in tags and (ns not in existing_namespaces or "/" not in ft):
            tags.append(ft)

    # De-dupe preserving order.
    seen: set[str] = set()
    deduped: list[str] = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped
