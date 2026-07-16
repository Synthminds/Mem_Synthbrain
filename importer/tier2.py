"""Tier-2 classification — nearest-anchor kNN over TF-IDF.

The second rung of the auto-classification ladder (see
`second-brain-architecture.md`): when Tier-1 heuristics (`ontology.classify`)
leave a note low-confidence, compare it semantically against a small set of
**labeled anchor texts** — one representative blurb per `NodeType` — and adopt
the nearest anchor's label.

Reuses `graph.py`'s stdlib TF-IDF (unit vectors → dot product is cosine), so
there is **zero new dependency**. The `Tier2Classifier` interface is the seam:
swap TF-IDF for real sentence-embeddings later without touching callers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from .graph import tfidf_vectors, tokenize
from .ontology import Classification, NodeType

# Representative anchor text per node type. Deliberately short + editable; the
# power comes from swapping the vectorizer, not from hand-tuning these.
DEFAULT_ANCHORS: dict[NodeType, str] = {
    NodeType.MEETING: (
        "meeting agenda attendees action items next steps decisions owners "
        "standup sync kickoff retrospective follow up scheduled"
    ),
    NodeType.CONVERSATION: (
        "casual conversation chatting talking catching up small talk "
        "discussion back and forth spoken"
    ),
    NodeType.TASK: (
        "todo task action item need to do complete finish deadline assign "
        "checklist follow up reminder"
    ),
    NodeType.PERSON: (
        "person contact colleague friend name role title works at bio "
        "email phone met introduced"
    ),
    NodeType.PROJECT: (
        "project milestone deliverable timeline scope goal launch roadmap "
        "status blockers deadline outcome"
    ),
    NodeType.SOURCE: (
        "article book paper podcast video highlight quote author published "
        "read watched reference clipping"
    ),
    NodeType.CONCEPT: (
        "concept idea definition principle theory framework mental model "
        "topic explanation what is means"
    ),
    NodeType.DAILY: (
        "today this morning woke up daily log journal how i feel plans for "
        "the day reflection gratitude"
    ),
}


def _cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    # both are L2-normalized sparse vectors → dot product == cosine.
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())


class Tier2Classifier:
    """kNN classifier over labeled anchor texts."""

    def __init__(self, anchors: Mapping[NodeType, str] | None = None) -> None:
        src = anchors or DEFAULT_ANCHORS
        self.labels: list[NodeType] = list(src.keys())
        self.anchor_texts: list[str] = [src[k] for k in self.labels]

    def rank(self, text: str) -> list[tuple[NodeType, float]]:
        """All (label, cosine) pairs, best first, for `text`."""
        docs = [tokenize(t) for t in self.anchor_texts] + [tokenize(text)]
        vectors = tfidf_vectors(docs)
        query = vectors[-1]
        scored = [(label, _cosine(query, av))
                  for label, av in zip(self.labels, vectors[:-1], strict=True)]
        scored.sort(key=lambda p: -p[1])
        return scored

    def classify(self, text: str) -> tuple[NodeType, float, float]:
        """Return (best_label, score, margin-over-runner-up)."""
        scored = self.rank(text)
        if not scored:
            return NodeType.NOTE, 0.0, 0.0
        best_label, best = scored[0]
        second = scored[1][1] if len(scored) > 1 else 0.0
        return best_label, best, best - second


def refine(
    base: Classification,
    text: str,
    clf: Tier2Classifier | None = None,
    *,
    tier1_ceiling: float = 0.5,
    tier2_floor: float = 0.12,
) -> Classification:
    """Apply Tier-2 only where Tier-1 was unsure — the routing rule.

    If the Tier-1 `base.confidence` already cleared `tier1_ceiling`, keep it
    untouched. Otherwise consult the embedding classifier and adopt its label
    only when its cosine score clears `tier2_floor`, rewriting the `type/*`
    tag and bumping confidence. Never *downgrades* a confident verdict.
    """
    if base.confidence >= tier1_ceiling:
        return base
    clf = clf or Tier2Classifier()
    label, score, _margin = clf.classify(text)
    if score < tier2_floor or label is base.node_type:
        return base
    new_tags = [f"type/{label.value}" if t.startswith("type/") else t
                for t in base.tags]
    if f"type/{label.value}" not in new_tags:
        new_tags.insert(0, f"type/{label.value}")
    return replace(
        base,
        node_type=label,
        tags=new_tags,
        confidence=round(min(0.9, base.confidence + score), 3),
        rationale=[*base.rationale, f"tier2 kNN → {label.value} ({score:.2f})"],
    )


def refine_texts(anchors: Mapping[NodeType, str] | None = None) -> Tier2Classifier:
    """Convenience factory (lets callers build one classifier and reuse it)."""
    return Tier2Classifier(anchors)


__all__ = [
    "DEFAULT_ANCHORS",
    "Tier2Classifier",
    "refine",
    "refine_texts",
]
