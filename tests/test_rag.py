"""Tests for the RAG retrieval + assembly core."""

from __future__ import annotations

from importer.rag import (
    Doc,
    answer,
    assemble_context,
    build_prompt,
    chunk_docs,
    retrieve,
)

_DOCS = [
    Doc("n1", "Mem migration meeting",
        "We decided to migrate the vault to Mem using the importer pipeline.",
        ("type/meeting", "project/synthbrain")),
    Doc("n2", "Fish tank care",
        "Feed the guppies each morning and keep the snake plant near light.",
        ("type/conversation",)),
    Doc("n3", "Pricing chat",
        "Discussed pricing tiers and the migration budget for the project.",
        ("type/meeting", "project/synthbrain")),
]


def test_retrieve_ranks_relevant_docs_first():
    hits = retrieve("how are we migrating the vault to Mem?", _DOCS, k=2)
    assert hits[0].doc.id == "n1"
    assert all(h.score > 0 for h in hits)


def test_require_tags_is_a_hard_structured_filter():
    hits = retrieve("morning routine", _DOCS, require_tags=["type/meeting"])
    assert {h.doc.id for h in hits} <= {"n1", "n3"}  # the guppy note excluded


def test_require_tags_all_must_match():
    hits = retrieve("anything", _DOCS,
                    require_tags=["type/meeting", "project/synthbrain"])
    assert {h.doc.id for h in hits} == {"n1", "n3"}


def test_boost_tags_upweights_without_excluding():
    plain = retrieve("project", _DOCS, k=3)
    boosted = retrieve("project", _DOCS, k=3, boost_tags=["project/synthbrain"])
    # boosting doesn't drop the guppy note, but lifts the tagged ones
    assert boosted[0].doc.id in {"n1", "n3"}
    assert len(plain) == len(boosted)


def test_chunk_docs_splits_on_paragraphs_and_keeps_tags():
    d = Doc("big", "Long", "para one.\n\npara two.\n\npara three.", ("type/note",))
    chunks = chunk_docs([d], max_chars=15)
    assert len(chunks) >= 2
    assert all(c.id.startswith("big#") for c in chunks)
    assert all(c.tags == ("type/note",) for c in chunks)


def test_assemble_context_numbers_and_budgets():
    hits = retrieve("migration", _DOCS, k=3)
    ctx = assemble_context(hits, max_chars=10_000)
    assert "[1]" in ctx
    tiny = assemble_context(hits, max_chars=1)  # always keeps at least one
    assert tiny.startswith("[1]")


def test_build_prompt_handles_empty_context():
    p = build_prompt("q?", "")
    assert "no relevant notes found" in p
    assert "cite sources as [n]" in p


def test_answer_end_to_end_with_fake_llm():
    captured = {}

    def fake_llm(prompt: str) -> str:
        captured["prompt"] = prompt
        return "We migrate via the importer pipeline [1]."

    ans = answer("how do we migrate?", _DOCS, fake_llm, k=2)
    assert ans.text.endswith("[1].")
    assert ans.hits and ans.hits[0].doc.id == "n1"
    assert ans.sources[0].startswith("[1] ")
    assert "# Context from SynthBrain" in captured["prompt"]
