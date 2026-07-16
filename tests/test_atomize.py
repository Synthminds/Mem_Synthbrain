"""Tests for the conversation atomizer."""

from __future__ import annotations

from importer.atomize import Atom, AtomKind, atom_counts, atomize
from importer.ontology import NodeType


def _texts(atoms: list[Atom], kind: AtomKind) -> set[str]:
    return {a.text for a in atoms if a.kind is kind}


def test_extracts_decisions_actions_questions():
    text = (
        "We decided to ship on Friday. "
        "I'll send the recap email tomorrow. "
        "What should we do about the pricing page? "
        "The weather was nice today."  # generic -> dropped
    )
    atoms = atomize(text, source_id="c1")
    assert _texts(atoms, AtomKind.DECISION) == {"We decided to ship on Friday."}
    assert _texts(atoms, AtomKind.ACTION) == {"I'll send the recap email tomorrow."}
    assert _texts(atoms, AtomKind.QUESTION) == {
        "What should we do about the pricing page?"
    }
    assert len(atoms) == 3  # the generic sentence is not an atom


def test_action_maps_to_task_type_and_open_status():
    atoms = atomize("We need to book the venue.", source_id="c1", source="fieldy")
    a = atoms[0]
    assert a.node_type is NodeType.TASK
    assert "type/task" in a.tags and "status/open" in a.tags
    assert "kind/action" in a.tags and "source/fieldy" in a.tags


def test_ids_are_deterministic_and_idempotent():
    text = "We decided to migrate to Mem."
    a1 = atomize(text, source_id="conv-9")[0]
    a2 = atomize(text, source_id="conv-9")[0]
    assert a1.id == a2.id
    assert a1.id.startswith("conv-9:decision:")


def test_same_sentence_in_summary_and_transcript_collapses():
    # decision appears twice -> one atom (idempotent within a run)
    text = "We decided to ship. Blah blah. We decided to ship."
    atoms = atomize(text, source_id="c1")
    assert len(atoms) == 1


def test_short_fragments_are_ignored():
    assert atomize("Ok. Yes. No?", source_id="c1", min_chars=12) == []


def test_title_prefixes_and_truncates():
    a = atomize("What is the long-term plan for the whole thing?",
                source_id="c1")[0]
    assert a.title.startswith("Q: ")


def test_atom_counts_summary():
    text = (
        "We decided to use Mem. "
        "I'll draft the schema tonight. "
        "Should we support offline mode?"
    )
    counts = atom_counts(atomize(text, source_id="c1"))
    assert counts == {"decision": 1, "action": 1, "question": 1}
