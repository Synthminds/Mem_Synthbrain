"""Tier-1 entity & relationship extraction — the graph edges of the brain.

Turns a note's own signals into typed `Edge`s against other nodes (people,
organizations, referenced notes). These become Mem mentions and feed the
knowledge graph and the auto-MOC generator. Deterministic + stdlib only; the
embedding/LLM tiers (see `second-brain-architecture.md`) layer on top later.

Signals used (cheapest, highest-precision first):
- `[[wiki-link]]` / `[[link|alias]]`  → REFERENCES a note
- front-matter `people` / `attendees` / `authors` / `org`  → PERSON / ORG
- Fieldy `participants`                → ATTENDED_BY (meeting) / MENTIONS
- `@handle` mentions                   → PERSON (lower confidence)
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .ontology import NodeType, RelationType
from .tags import slugify

_WIKILINK = re.compile(r"\[\[([^\]|]+?)(?:\|[^\]]+)?\]\]")
_HANDLE = re.compile(r"(?<![\w/])@([A-Za-z][\w.\-]{1,30})")
_UNNAMED = {"unknown", "?", "speaker", "me", "you"}


@dataclass(frozen=True)
class Entity:
    """A resolved node the current note points at."""

    name: str
    node_type: NodeType
    slug: str


@dataclass(frozen=True)
class Edge:
    """A typed, directed link from the current note to a target node."""

    relation: RelationType
    target: str            # display name / title of the target node
    target_type: NodeType
    confidence: float
    method: str            # provenance: wikilink | frontmatter | participant | handle


def _person(name: str) -> Entity:
    return Entity(name.strip(), NodeType.PERSON, slugify(name))


def _as_names(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [s.strip() for s in re.split(r"[,;]", raw) if s.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return []


def extract_edges(
    body: str,
    frontmatter: Mapping[str, Any] | None = None,
    *,
    node_type: NodeType | None = None,
    participants: Sequence[str] | None = None,
) -> list[Edge]:
    """Extract typed edges from a note. De-duped by (relation, target slug)."""
    meta = frontmatter or {}
    edges: list[Edge] = []

    # 1. wiki-links → REFERENCES another note (highest precision)
    for m in _WIKILINK.finditer(body):
        title = m.group(1).strip()
        if title:
            edges.append(Edge(RelationType.REFERENCES, title, NodeType.NOTE,
                              1.0, "wikilink"))

    # 2. front-matter people/attendees/authors/org (explicit, high precision)
    for name in _as_names(meta.get("authors") or meta.get("author")):
        edges.append(Edge(RelationType.AUTHORED_BY, name, NodeType.PERSON,
                          1.0, "frontmatter"))
    for name in _as_names(meta.get("attendees") or meta.get("people")):
        edges.append(Edge(RelationType.ATTENDED_BY, name, NodeType.PERSON,
                          1.0, "frontmatter"))
    for name in _as_names(meta.get("org") or meta.get("organization")
                          or meta.get("company")):
        edges.append(Edge(RelationType.MENTIONS, name, NodeType.ORGANIZATION,
                          1.0, "frontmatter"))

    # 3. Fieldy participants → attendees of a meeting, else mentioned people
    rel = (RelationType.ATTENDED_BY if node_type is NodeType.MEETING
           else RelationType.MENTIONS)
    for name in participants or []:
        if name and name.strip().lower() not in _UNNAMED:
            edges.append(Edge(rel, name.strip(), NodeType.PERSON, 0.8,
                              "participant"))

    # 4. @handles in the body (lower confidence — could be email/social)
    for m in _HANDLE.finditer(body):
        edges.append(Edge(RelationType.MENTIONS, m.group(1), NodeType.PERSON,
                          0.5, "handle"))

    # De-dupe by (relation, target slug); keep the highest-confidence instance.
    best: dict[tuple[str, str], Edge] = {}
    for e in edges:
        key = (e.relation.value, slugify(e.target))
        if key not in best or e.confidence > best[key].confidence:
            best[key] = e

    # A generic MENTIONS edge is redundant if a more specific relation
    # (AUTHORED_BY / ATTENDED_BY / …) already links the same target. Keyed by
    # (type, slug), so a PERSON "Apple" never suppresses an ORG "Apple".
    specific = {(e.target_type.value, slugify(e.target)) for e in best.values()
                if e.relation is not RelationType.MENTIONS}
    kept = [e for e in best.values()
            if not (e.relation is RelationType.MENTIONS
                    and (e.target_type.value, slugify(e.target)) in specific)]
    return sorted(kept, key=lambda e: (-e.confidence, e.relation.value, e.target))


def entities_from_edges(edges: Sequence[Edge]) -> list[Entity]:
    """Distinct target entities (excludes note-to-note references).

    Identity is (type, slug), not slug alone — a PERSON and an ORGANIZATION
    that happen to share a name are two entities, not one. Empty slugs (e.g. a
    pure-emoji name) can't be reliably identified, so they're skipped.
    """
    seen: dict[tuple[str, str], Entity] = {}
    for e in edges:
        if e.target_type in {NodeType.PERSON, NodeType.ORGANIZATION}:
            slug = slugify(e.target)
            if not slug:
                continue
            seen.setdefault((e.target_type.value, slug),
                            Entity(e.target, e.target_type, slug))
    return sorted(seen.values(), key=lambda x: (x.node_type.value, x.slug))
