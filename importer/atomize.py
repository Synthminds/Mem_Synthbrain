"""Atomize a conversation into small, linkable notes.

A wall-of-text transcript is hard to retrieve against; the Zettelkasten insight
is that one *idea* per note is the linkable unit. This Tier-1 splitter pulls the
high-value atoms out of a summary/transcript — **decisions, action items, and
open questions** — and gives each a **deterministic ID** derived from the
source id + normalized text, so re-importing the same conversation produces the
same atom ids (idempotent, dedup-safe, honoring the "read-before-write /
validate every Mem response" discipline).

Deliberately high-precision (cue-driven) rather than high-recall: generic
statements are left in the parent note. The LLM tier (see
`second-brain-architecture.md`) can mine the softer "insight" atoms later.
Pure + stdlib.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from .ontology import NodeType
from .tags import slugify

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
_WS = re.compile(r"\s+")

_QUESTION = re.compile(r"\?\s*$")
_ACTION = re.compile(
    r"\b(need(s)? to|have to|should|must|will|let'?s|to-?do|action item|"
    r"follow[ -]?up|i'?ll|we'?ll|make sure|remember to|schedule|send|email|"
    r"call|book|assign|deadline|by (monday|tuesday|wednesday|thursday|friday|"
    r"next week|tomorrow|eod))\b",
    re.IGNORECASE,
)
_DECISION = re.compile(
    r"\b(decided|decision|we'?ll go with|agreed|going to|chose|settled on|"
    r"final(ized|ised)?|the plan is|conclusion)\b",
    re.IGNORECASE,
)


class AtomKind(StrEnum):
    DECISION = "decision"
    ACTION = "action"
    QUESTION = "question"


_KIND_TYPE: dict[AtomKind, NodeType] = {
    AtomKind.DECISION: NodeType.NOTE,
    AtomKind.ACTION: NodeType.TASK,
    AtomKind.QUESTION: NodeType.NOTE,
}
_KIND_STATUS: dict[AtomKind, str] = {
    AtomKind.DECISION: "active",
    AtomKind.ACTION: "open",
    AtomKind.QUESTION: "open",
}


@dataclass(frozen=True)
class Atom:
    """One extracted idea, with a stable id and its own tag set."""

    id: str
    kind: AtomKind
    text: str
    source_id: str
    node_type: NodeType
    tags: list[str]

    @property
    def title(self) -> str:
        prefix = {"decision": "Decision", "action": "Action",
                  "question": "Q"}[self.kind.value]
        text = self.text if len(self.text) <= 80 else self.text[:77] + "…"
        return f"{prefix}: {text}"


def _atom_id(source_id: str, kind: AtomKind, text: str) -> str:
    norm = _WS.sub(" ", text).strip().lower()
    digest = hashlib.blake2b(norm.encode("utf-8"), digest_size=5).hexdigest()
    return f"{source_id}:{kind.value}:{digest}"


def _classify_sentence(sentence: str) -> AtomKind | None:
    if _QUESTION.search(sentence):
        return AtomKind.QUESTION
    if _DECISION.search(sentence):
        return AtomKind.DECISION
    if _ACTION.search(sentence):
        return AtomKind.ACTION
    return None


def atomize(
    text: str,
    *,
    source_id: str,
    source: str | None = None,
    min_chars: int = 12,
) -> list[Atom]:
    """Split `text` into decision/action/question atoms with stable ids.

    De-duped by atom id, so the same sentence twice (summary + transcript)
    collapses to one atom, and re-runs are idempotent.
    """
    seen: dict[str, Atom] = {}
    for raw in _SENTENCE.findall(text):
        sentence = _WS.sub(" ", raw).strip()
        if len(sentence) < min_chars:
            continue
        kind = _classify_sentence(sentence)
        if kind is None:
            continue
        aid = _atom_id(source_id, kind, sentence)
        if aid in seen:
            continue
        node_type = _KIND_TYPE[kind]
        tags = [f"type/{node_type.value}", f"status/{_KIND_STATUS[kind]}",
                f"kind/{kind.value}"]
        if source:
            tags.append(f"source/{slugify(source)}")
        seen[aid] = Atom(aid, kind, sentence, source_id, node_type, tags)
    return list(seen.values())


def atom_counts(atoms: Sequence[Atom]) -> dict[str, int]:
    """Small summary for import reports: how many of each kind."""
    counts = {k.value: 0 for k in AtomKind}
    for a in atoms:
        counts[a.kind.value] += 1
    return counts
