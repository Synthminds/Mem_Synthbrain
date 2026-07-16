"""Tests for the typed knowledge graph (provenance edges, hubs, traversal)."""

from __future__ import annotations

import pytest

from importer.kgraph import (
    build_kgraph,
    explain,
    find_path,
    god_nodes,
    resolve,
)
from importer.lint import LintDoc

# Dana bridges the meeting note and the planning note (extracted edges); the
# two AI notes share vocabulary only (inferred edge); the log note is isolated.
_DOCS = [
    LintDoc("00 - Work/meeting.md", "Weekly Sync", "we discussed the roadmap",
            frontmatter={"people": ["Dana"]}),
    LintDoc("00 - Work/plan.md", "Q3 Plan", "planning milestones and owners",
            frontmatter={"people": ["Dana"]}),
    LintDoc("03 - R&D/ai-a.md", "Attention",
            "transformer attention neural training model layers"),
    LintDoc("03 - R&D/ai-b.md", "Transformers",
            "attention transformer neural training loss layers"),
    LintDoc("05 - Logs/misc.md", "Misc", "zzz qqq unrelated standalone text"),
]


@pytest.fixture(scope="module")
def graph():
    return build_kgraph(_DOCS, k=3, min_score=0.05)


def test_extracted_edge_carries_entity_rationale(graph):
    ext = [e for e in graph.edges if e.provenance == "extracted"]
    assert len(ext) == 1
    (edge,) = ext
    assert {edge.src, edge.dst} == {"00 - Work/meeting.md", "00 - Work/plan.md"}
    assert edge.kind == "co_mention"
    assert "Dana" in edge.rationale


def test_inferred_edge_carries_similarity_rationale(graph):
    inf = [e for e in graph.edges if e.provenance == "inferred"]
    pairs = [{e.src, e.dst} for e in inf]
    assert {"03 - R&D/ai-a.md", "03 - R&D/ai-b.md"} in pairs
    assert all(e.kind == "similar" and "cosine" in e.rationale for e in inf)


def test_god_nodes_ranked_by_degree(graph):
    ranked = god_nodes(graph, top=3)
    assert ranked[0][1] >= ranked[-1][1]          # non-increasing degree
    assert all(d == de + di for _n, d, de, di in ranked)


def test_path_follows_extracted_bridge(graph):
    chain = find_path(graph, "00 - Work/meeting.md", "00 - Work/plan.md")
    assert chain is not None and len(chain) == 1
    assert chain[0].provenance == "extracted"
    # oriented in walk direction
    assert chain[0].src == "00 - Work/meeting.md"


def test_path_none_when_disconnected(graph):
    assert find_path(graph, "00 - Work/meeting.md", "05 - Logs/misc.md") is None


def test_path_same_node_is_empty(graph):
    assert find_path(graph, "00 - Work/plan.md", "00 - Work/plan.md") == []


def test_explain_groups_by_provenance(graph):
    grouped = explain(graph, "00 - Work/meeting.md")
    assert [e.dst for e in grouped["extracted"]] == ["00 - Work/plan.md"]


def test_resolve_exact_then_substring(graph):
    assert resolve(graph, "q3 plan") == ["00 - Work/plan.md"]
    assert set(resolve(graph, "ai-")) == {"03 - R&D/ai-a.md", "03 - R&D/ai-b.md"}
    assert resolve(graph, "nope-nothing") == []


def test_extracted_costs_less_than_inferred():
    # A extracted-linked to B, A similarity-linked to B via shared vocab too:
    # the path must pick the extracted edge.
    docs = [
        LintDoc("a.md", "A", "shared vocab words appear here often often",
                frontmatter={"people": ["Kim"]}),
        LintDoc("b.md", "B", "shared vocab words appear here often often",
                frontmatter={"people": ["Kim"]}),
    ]
    g = build_kgraph(docs, k=2, min_score=0.01)
    kinds = {e.provenance for e in g.edges}
    assert kinds == {"extracted", "inferred"}
    chain = find_path(g, "a.md", "b.md")
    assert chain is not None and chain[0].provenance == "extracted"


def test_stopword_entities_are_capped():
    docs = [LintDoc(f"n{i}.md", f"N{i}", "text",
                    frontmatter={"people": ["Everywhere"]}) for i in range(5)]
    g = build_kgraph(docs, max_entity_sources=3)
    assert not [e for e in g.edges if e.provenance == "extracted"]
