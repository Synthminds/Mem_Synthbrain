"""SynthBrain ontology — the typed knowledge layer.

Turns raw notes and conversations into *typed, richly-faceted* knowledge-graph
nodes instead of loose files in folders. This is the backbone that lets the
second brain answer "show me every MEETING with PERSON X about PROJECT Y",
not just full-text search.

Design synthesizes established second-brain systems (see
`🛰️ Mission Control/Research/second-brain-architecture.md`):

- **PARA** (Tiago Forte) — Projects / Areas / Resources / Archives as a
  *lifecycle* facet, orthogonal to what a node IS.
- **Zettelkasten** (Ahrens / Luhmann) — atomic, typed notes; link-first.
- **LYT / Maps of Content** (Nick Milo) — hub notes (`MOC`) as emergent
  structure rather than deep folder trees.
- **Tana supertags / Capacities objects / Anytype types** — first-class NODE
  TYPES that carry expected fields, so a "node" has a known shape.
- **schema.org / property graphs** — Person / Organization / Event / Place …
  entity modeling and a controlled RELATIONSHIP vocabulary.

Everything here is pure + stdlib: no network, no Mem side effects, trivially
unit-testable. Classification is **Tier 1** (deterministic heuristics); the
embedding and LLM tiers plug in behind the same `classify()` seam without
changing callers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .tags import slugify


class NodeType(StrEnum):
    """What a node fundamentally IS (its `type/*` facet).

    Kept deliberately small and composable — a supertag-style vocabulary, not
    a folder hierarchy. New types are cheap to add; prefer reusing these.
    """

    NOTE = "note"                  # atomic / evergreen idea (the zettel default)
    CONVERSATION = "conversation"  # a captured spoken conversation (Fieldy)
    MEETING = "meeting"            # a multi-party, agenda-bearing conversation
    DAILY = "daily"                # daily log / journal entry
    PERSON = "person"
    ORGANIZATION = "organization"
    PROJECT = "project"            # an outcome with a deadline
    AREA = "area"                  # an ongoing responsibility
    RESOURCE = "resource"          # reference material / topic of interest
    CONCEPT = "concept"            # an evergreen topic/definition node
    TASK = "task"                  # an actionable item
    SOURCE = "source"             # external artefact: article, book, clip
    EVENT = "event"
    PLACE = "place"
    MOC = "moc"                    # Map of Content / index / hub note


class Lifecycle(StrEnum):
    """PARA lifecycle bucket (the `para/*` facet) — orthogonal to NodeType."""

    PROJECT = "project"
    AREA = "area"
    RESOURCE = "resource"
    ARCHIVE = "archive"


class RelationType(StrEnum):
    """Edge vocabulary for the knowledge graph (active voice, subject→object)."""

    MENTIONS = "mentions"          # note → entity referenced in it
    ABOUT = "about"                # note → concept/topic it concerns
    PART_OF = "part_of"            # note → project/area/MOC it belongs to
    AUTHORED_BY = "authored_by"    # note → person who created it
    ATTENDED_BY = "attended_by"    # meeting → person present
    FOLLOWS_UP = "follows_up"      # note → prior note it continues
    DERIVED_FROM = "derived_from"  # note → source it summarizes
    REFERENCES = "references"      # note → note/source it cites
    RELATES_TO = "relates_to"      # symmetric similarity (e.g. TF-IDF arc)
    SAME_AS = "same_as"            # entity dedup / alias link


# Controlled facet namespaces — every Mem tag should live under one of these.
# (Documented here so the vocabulary has a single source of truth.)
FACETS: dict[str, str] = {
    "type": "NodeType — what the node is",
    "para": "PARA lifecycle bucket",
    "status": "active | archived | done | someday",
    "domain": "subject area (free-ish, slugged)",
    "project": "owning project slug",
    "priority": "low | medium | high",
    "source": "origin system: fieldy | vault | drive | …",
    "kind": "atom kind: decision | action | question",
}

# --- Tier-1 classification signals ------------------------------------------

_MEETING_CUES = re.compile(
    r"\b(agenda|attendees|minutes|action items?|next steps|standup|"
    r"sync|kickoff|retro(spective)?|1[:\-]?1)\b",
    re.IGNORECASE,
)
_TASK_CHECKBOX = re.compile(r"^\s*[-*]\s*\[[ xX]\]", re.MULTILINE)
_DATE_TITLE = re.compile(r"^\s*\d{4}[-/]\d{2}[-/]\d{2}\b")

# Front-matter `type`/`subtype` aliases → canonical NodeType.
_TYPE_ALIASES: dict[str, NodeType] = {
    "note": NodeType.NOTE, "permanent": NodeType.NOTE, "evergreen": NodeType.NOTE,
    "conversation": NodeType.CONVERSATION, "transcript": NodeType.CONVERSATION,
    "meeting": NodeType.MEETING, "call": NodeType.MEETING,
    "daily": NodeType.DAILY, "journal": NodeType.DAILY, "log": NodeType.DAILY,
    "person": NodeType.PERSON, "contact": NodeType.PERSON,
    "organization": NodeType.ORGANIZATION, "company": NodeType.ORGANIZATION,
    "project": NodeType.PROJECT, "area": NodeType.AREA,
    "resource": NodeType.RESOURCE, "reference": NodeType.RESOURCE,
    "concept": NodeType.CONCEPT, "topic": NodeType.CONCEPT,
    "task": NodeType.TASK, "todo": NodeType.TASK,
    "source": NodeType.SOURCE, "article": NodeType.SOURCE, "book": NodeType.SOURCE,
    "clip": NodeType.SOURCE, "highlight": NodeType.SOURCE,
    "event": NodeType.EVENT, "place": NodeType.PLACE,
    "moc": NodeType.MOC, "index": NodeType.MOC, "map": NodeType.MOC,
}


@dataclass(frozen=True)
class Classification:
    """The typed verdict for one note — node type, lifecycle, and full tags."""

    node_type: NodeType
    lifecycle: Lifecycle | None
    domain: str | None
    tags: list[str]
    confidence: float
    rationale: list[str] = field(default_factory=list)


def _distinct_speakers(participants: Sequence[str] | None) -> int:
    if not participants:
        return 0
    named = {p.strip().lower() for p in participants
             if p and p.strip().lower() not in {"unknown", "?", "speaker"}}
    return len(named)


def _node_type(
    title: str, body: str, meta: Mapping[str, Any], *,
    source: str | None, participants: Sequence[str] | None,
    rationale: list[str],
) -> tuple[NodeType, float]:
    # 1. explicit front-matter wins (highest confidence)
    for key in ("type", "subtype", "node_type"):
        raw = meta.get(key)
        if isinstance(raw, str) and slugify(raw) in _TYPE_ALIASES:
            rationale.append(f"frontmatter {key}={raw!r}")
            return _TYPE_ALIASES[slugify(raw)], 1.0
    # 2. captured conversations
    if source and slugify(source) == "fieldy":
        if _distinct_speakers(participants) >= 2 or _MEETING_CUES.search(title):
            rationale.append("fieldy + meeting cues → meeting")
            return NodeType.MEETING, 0.75
        rationale.append("source=fieldy → conversation")
        return NodeType.CONVERSATION, 0.85
    # 3. content heuristics
    if _DATE_TITLE.match(title):
        rationale.append("date-shaped title → daily")
        return NodeType.DAILY, 0.7
    if _MEETING_CUES.search(title) or _MEETING_CUES.search(body[:500]):
        rationale.append("meeting cues in title/lede")
        return NodeType.MEETING, 0.6
    if len(_TASK_CHECKBOX.findall(body)) >= 3:
        rationale.append("≥3 checkboxes → task list")
        return NodeType.TASK, 0.6
    rationale.append("default → note")
    return NodeType.NOTE, 0.4


def _lifecycle(
    meta: Mapping[str, Any], target_collection: str | None,
    disposition: str | None, node_type: NodeType, rationale: list[str],
) -> Lifecycle | None:
    raw = meta.get("para") or meta.get("lifecycle")
    if isinstance(raw, str) and slugify(raw) in {e.value for e in Lifecycle}:
        return Lifecycle(slugify(raw))
    if disposition == "archive-only":
        rationale.append("disposition=archive-only → archive")
        return Lifecycle.ARCHIVE
    if target_collection:
        head = target_collection.split("/", 1)[0].lower()
        for lc in Lifecycle:
            if head.startswith(lc.value[:4]):
                return lc
        if head.startswith("project"):
            return Lifecycle.PROJECT
        if head.startswith("reference"):
            return Lifecycle.RESOURCE
    # Captured logs and sources are Resources by default.
    if node_type in {NodeType.CONVERSATION, NodeType.MEETING, NodeType.DAILY,
                     NodeType.SOURCE, NodeType.RESOURCE, NodeType.CONCEPT}:
        return Lifecycle.RESOURCE
    if node_type in {NodeType.PROJECT, NodeType.TASK}:
        return Lifecycle.PROJECT
    if node_type == NodeType.AREA:
        return Lifecycle.AREA
    return None


def _domain(meta: Mapping[str, Any], target_collection: str | None) -> str | None:
    raw = meta.get("domain")
    if isinstance(raw, str) and raw.strip():
        return slugify(raw)
    if target_collection and "/" in target_collection:
        return slugify(target_collection.split("/")[-1])
    return None


def classify(
    title: str,
    body: str,
    frontmatter: Mapping[str, Any] | None = None,
    *,
    source: str | None = None,
    target_collection: str | None = None,
    disposition: str | None = None,
    participants: Sequence[str] | None = None,
    status: str = "active",
    priority: str = "medium",
) -> Classification:
    """Assign a NodeType, PARA lifecycle, domain, and the full faceted tag set.

    Deterministic Tier-1 heuristics over the note's own signals — no I/O. The
    `confidence` reflects the strongest signal used, so a later embedding/LLM
    tier can choose to only override low-confidence verdicts.
    """
    meta = frontmatter or {}
    rationale: list[str] = []
    node_type, confidence = _node_type(
        title, body, meta, source=source, participants=participants,
        rationale=rationale,
    )
    lifecycle = _lifecycle(meta, target_collection, disposition, node_type,
                           rationale)
    domain = _domain(meta, target_collection)

    # Guard every facet against an empty slug (mirrors the `domain` guard) so a
    # weird value can never emit a malformed `status/` or `priority/` tag.
    tags: list[str] = [
        f"type/{node_type.value}",
        f"status/{slugify(status) or 'active'}",
        f"priority/{slugify(priority) or 'medium'}",
    ]
    if lifecycle:
        tags.append(f"para/{lifecycle.value}")
    if domain:
        tags.append(f"domain/{domain}")
    if source:
        tags.append(f"source/{slugify(source)}")

    # De-dupe, preserve order.
    seen: set[str] = set()
    deduped = [t for t in tags if not (t in seen or seen.add(t))]
    return Classification(node_type, lifecycle, domain, deduped, confidence,
                          rationale)
