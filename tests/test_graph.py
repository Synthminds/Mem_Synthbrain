"""Tests for the similarity-graph builder (importer/graph.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from importer.graph import (
    attach_mem_ids,
    build_graph,
    redact_graph,
    render_html,
    similarity_edges,
    tfidf_vectors,
    tokenize,
)
from importer.notes import Note
from importer.planner import ImportPlan, PlannedNote


def _note(rel_path: str, title: str, body: str, disposition: str = "migrate",
          collection: str | None = "Reference/X", tags=None) -> Note:
    return Note(
        source_path=Path(rel_path),
        rel_path=rel_path,
        title=title,
        body=body,
        frontmatter={},
        tags=tags or ["#type/note"],
        target_collection=collection,
        disposition=disposition,
    )


def _plan(*notes: Note) -> ImportPlan:
    plan = ImportPlan()
    plan.planned = [PlannedNote(note=n, subtree_path=n.rel_path.split("/", 1)[0])
                    for n in notes]
    return plan


def test_tokenize_drops_stopwords_and_short_tokens():
    toks = tokenize("The Quick brown fox is a fox")
    assert "the" not in toks and "is" not in toks and "a" not in toks
    assert toks.count("fox") == 2
    assert "quick" in toks and "brown" in toks


def test_tfidf_identical_docs_have_cosine_one():
    docs = [tokenize("alpha beta gamma alpha"), tokenize("alpha beta gamma alpha")]
    v = tfidf_vectors(docs)
    cos = sum(v[0].get(t, 0) * v[1].get(t, 0) for t in v[0])
    assert math.isclose(cos, 1.0, abs_tol=1e-9)


def test_tfidf_orthogonal_docs_have_zero_cosine():
    docs = [tokenize("apple orange banana"), tokenize("rocket planet galaxy")]
    v = tfidf_vectors(docs)
    cos = sum(v[0].get(t, 0) * v[1].get(t, 0) for t in v[0])
    assert cos == 0.0


def test_similarity_edges_connect_similar_pair_only():
    # Two near-identical docs and one unrelated -> exactly one undirected edge.
    docs = [
        tokenize("graph database neo4j knowledge nodes edges"),
        tokenize("graph database neo4j knowledge nodes edges query"),
        tokenize("sourdough bread baking yeast flour oven"),
    ]
    v = tfidf_vectors(docs)
    edges = similarity_edges(v, k=6, min_score=0.05)
    assert edges, "expected at least one edge between the similar docs"
    pairs = {(i, j) for i, j, _ in edges}
    assert (0, 1) in pairs
    # The unrelated doc shares no terms, so it must not connect.
    assert all(2 not in (i, j) for i, j in pairs)


def test_edges_are_undirected_and_unique():
    docs = [tokenize("alpha beta gamma"), tokenize("alpha beta gamma")] * 2
    v = tfidf_vectors(docs)
    edges = similarity_edges(v, k=6, min_score=0.01)
    seen = {(i, j) for i, j, _ in edges}
    assert len(seen) == len(edges)               # no duplicates
    assert all(i < j for i, j, _ in edges)        # canonical orientation


def test_build_graph_shapes_nodes_links_and_meta():
    plan = _plan(
        _note("00 - Work/a.md", "Graph DBs", "graph database neo4j nodes edges"),
        _note("00 - Work/b.md", "More Graphs", "graph database neo4j nodes edge query"),
        _note("01 - Hub/c.md", "Baking", "sourdough bread yeast flour oven"),
    )
    g = build_graph(plan, k=6, min_score=0.05, scope="test")
    assert g["meta"]["node_count"] == 3
    assert g["meta"]["edge_basis"] == "tfidf-cosine"
    assert g["meta"]["scope"] == "test"
    assert {n["id"] for n in g["nodes"]} == {
        "00 - Work/a.md", "00 - Work/b.md", "01 - Hub/c.md"}
    # group is the top-level folder
    assert {n["group"] for n in g["nodes"]} == {"00 - Work", "01 - Hub"}
    # links reference node ids, never self-loop
    ids = {n["id"] for n in g["nodes"]}
    for link in g["links"]:
        assert link["source"] in ids and link["target"] in ids
        assert link["source"] != link["target"]


def test_render_html_embeds_data_and_escapes_angle_brackets():
    plan = _plan(_note("00 - Work/x.md", "Has <script> in title", "body text here"))
    g = build_graph(plan)
    html = render_html(g)
    assert "__GRAPH_DATA__" not in html              # token was replaced
    assert "00 - Work/x.md" in html                  # data embedded
    # No raw "<script>" from the note title may appear inside the JSON payload.
    assert "<script> in title" not in html
    assert "\\u003cscript> in title" in html


def test_empty_doc_produces_empty_vector():
    v = tfidf_vectors([tokenize(""), tokenize("alpha beta")])
    assert v[0] == {}


def test_build_graph_empty_plan_is_clean():
    g = build_graph(_plan())
    assert g["meta"]["node_count"] == 0
    assert g["meta"]["link_count"] == 0
    assert g["nodes"] == [] and g["links"] == []


def test_nodes_carry_collection_and_default_mem_id():
    plan = _plan(_note("00 - Work/a.md", "A", "graph database nodes"))
    g = build_graph(plan)
    node = g["nodes"][0]
    assert "collection" in node          # the Mem category grouping field
    assert node["mem_id"] is None        # unset until joined from the ledger


def test_attach_mem_ids_joins_ledger_and_sets_template(tmp_path):
    plan = _plan(
        _note("00 - Work/a.md", "A", "graph database nodes edges"),
        _note("00 - Work/b.md", "B", "graph database nodes query"),
    )
    g = build_graph(plan)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({
        "00 - Work/a.md": "note-uuid-a",
        "00 - Work/b.md": "FAILED: boom",       # failed entries must NOT link
        "some/other.md": "note-uuid-x",          # unknown id ignored
    }), encoding="utf-8")
    matched = attach_mem_ids(g, ledger, "https://mem.ai/m/{id}")
    assert matched == 1
    by_id = {n["id"]: n for n in g["nodes"]}
    assert by_id["00 - Work/a.md"]["mem_id"] == "note-uuid-a"
    assert by_id["00 - Work/b.md"]["mem_id"] is None
    assert g["meta"]["mem_url_template"] == "https://mem.ai/m/{id}"


def test_attach_mem_ids_missing_ledger_is_noop(tmp_path):
    g = build_graph(_plan(_note("00 - Work/a.md", "A", "text body")))
    matched = attach_mem_ids(g, tmp_path / "absent.json")
    assert matched == 0
    assert g["nodes"][0]["mem_id"] is None
    assert "mem_url_template" in g["meta"]      # template still recorded


def test_redacted_graph_never_carries_mem_ids():
    plan = _plan(_note("00 - Work/Clients/acme.md", "Acme Corp", "client work notes"))
    g = build_graph(plan)
    g["nodes"][0]["mem_id"] = "secret-note-id"
    red = redact_graph(g)
    assert all("mem_id" not in n for n in red["nodes"])
    assert all("collection" not in n for n in red["nodes"])


def test_build_graph_single_node_has_no_links():
    g = build_graph(_plan(_note("00 - Work/solo.md", "Solo", "lonely note text")))
    assert g["meta"]["node_count"] == 1
    assert g["links"] == []


def test_redact_strips_all_vault_identifying_strings():
    # Two similar notes whose titles/paths/tags carry a (placeholder) client name.
    plan = _plan(
        _note("00 - Work/Clients/Acme/strategy.md", "Acme Engagement Strategy",
              "client roadmap milestones revenue acme planning",
              tags=["#client/acme", "#type/strategy"]),
        _note("00 - Work/Clients/Acme/notes.md", "Acme Notes",
              "client roadmap milestones revenue acme planning sync",
              tags=["#client/acme"]),
    )
    g = redact_graph(build_graph(plan, min_score=0.01))
    blob = json.dumps(g)
    # No client name, path segment, filename, title or tag may survive anywhere.
    for leak in ("Acme", "acme", "Clients", "strategy.md", "Engagement", "#client"):
        assert leak not in blob, f"redaction leaked: {leak!r}"
    assert g["meta"]["redacted"] is True
    for n in g["nodes"]:
        assert n["id"].startswith("n") and n["title"] == n["id"]
        assert "tags" not in n and "collection" not in n
    # Links must still reference the opaque ids (similarity preserved).
    ids = {n["id"] for n in g["nodes"]}
    assert g["links"], "expected the two similar notes to stay connected"
    for e in g["links"]:
        assert e["source"] in ids and e["target"] in ids


def test_redact_preserves_node_and_link_counts():
    plan = _plan(
        _note("00 - Work/a.md", "Graph DBs", "graph database neo4j nodes edges"),
        _note("00 - Work/b.md", "More Graphs", "graph database neo4j nodes edge query"),
        _note("01 - Hub/c.md", "Baking", "sourdough bread yeast flour oven"),
    )
    full = build_graph(plan, min_score=0.05)
    red = redact_graph(full)
    assert red["meta"]["node_count"] == full["meta"]["node_count"]
    assert len(red["links"]) == len(full["links"])
    assert {n["group"] for n in red["nodes"]} == {"00 - Work", "01 - Hub"}
