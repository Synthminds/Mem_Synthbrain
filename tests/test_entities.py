"""Tests for Tier-1 entity/relationship extraction and auto-MOC generation."""

from __future__ import annotations

from importer.entities import entities_from_edges, extract_edges
from importer.moc import build_mocs
from importer.ontology import NodeType, RelationType


def test_wikilinks_become_reference_edges():
    edges = extract_edges("See [[Project Atlas]] and [[Dana Lee|Dana]].")
    refs = [e for e in edges if e.relation is RelationType.REFERENCES]
    assert {e.target for e in refs} == {"Project Atlas", "Dana Lee"}
    assert all(e.confidence == 1.0 for e in refs)


def test_frontmatter_authors_and_attendees_typed():
    edges = extract_edges(
        "body",
        {"authors": "Alex", "attendees": ["Dana", "Sam"], "org": "Acme Inc"},
    )
    by_rel = {(e.relation, e.target) for e in edges}
    assert (RelationType.AUTHORED_BY, "Alex") in by_rel
    assert (RelationType.ATTENDED_BY, "Dana") in by_rel
    assert (RelationType.MENTIONS, "Acme Inc") in by_rel
    orgs = [e for e in edges if e.target_type is NodeType.ORGANIZATION]
    assert orgs and orgs[0].target == "Acme Inc"


def test_meeting_participants_become_attendees():
    edges = extract_edges("talk", node_type=NodeType.MEETING,
                          participants=["Alex", "Dana", "Unknown"])
    attendees = {e.target for e in edges if e.relation is RelationType.ATTENDED_BY}
    assert attendees == {"Alex", "Dana"}  # "Unknown" dropped


def test_conversation_participants_are_mentions_not_attendees():
    edges = extract_edges("talk", node_type=NodeType.CONVERSATION,
                          participants=["Alex"])
    assert any(e.relation is RelationType.MENTIONS and e.target == "Alex"
               for e in edges)


def test_edges_deduped_keeping_highest_confidence():
    # 'Alex' as both a low-conf handle and a high-conf author -> one edge, 1.0
    edges = extract_edges("ping @Alex", {"authors": "Alex"})
    hits = [e for e in edges if e.target == "Alex"]
    assert len(hits) == 1 and hits[0].confidence == 1.0


def test_entities_from_edges_excludes_note_references():
    edges = extract_edges("[[Some Note]]", {"people": ["Dana"]})
    ents = entities_from_edges(edges)
    assert [e.name for e in ents] == ["Dana"]  # the note ref is not an entity


def test_person_and_org_same_name_are_distinct_entities():
    # "Apple" the person and "Apple" the org must not collapse into one.
    edges = extract_edges("body", {"people": ["Apple"], "org": ["Apple"]})
    ents = entities_from_edges(edges)
    types = {e.node_type for e in ents}
    assert types == {NodeType.PERSON, NodeType.ORGANIZATION}
    assert len(ents) == 2


def test_emoji_only_entity_names_are_skipped():
    # A pure-emoji name slugs to "" — can't identify it, so it's not an entity.
    edges = extract_edges("body", {"people": ["🤖", "Dana"]})
    assert [e.name for e in entities_from_edges(edges)] == ["Dana"]


def test_build_mocs_skips_empty_slug_targets_no_malformed_tag():
    # Three DISTINCT emoji wiki-link targets must NOT merge into one bogus hub.
    note_edges = {
        "n1": extract_edges("[[🎉]] [[🚀]] [[✨]]"),
        "n2": extract_edges("[[🎉]] [[🚀]] [[✨]]"),
        "n3": extract_edges("[[🎉]] [[🚀]] [[✨]]"),
    }
    mocs = build_mocs(note_edges, min_members=3)
    assert mocs == []  # no stable slug -> no hubs, no `topic/` malformed tag
    for m in mocs:  # defensive: never a trailing-empty facet tag
        assert not any(t.endswith("/") for t in m.tags)


def test_build_mocs_emerges_at_threshold():
    # Dana appears in 3 notes -> earns a MOC; Sam in 1 -> does not.
    note_edges = {
        "Call 1": extract_edges("x", {"people": ["Dana"]}),
        "Call 2": extract_edges("x", {"people": ["Dana", "Sam"]}),
        "Call 3": extract_edges("x", {"people": ["Dana"]}),
    }
    mocs = build_mocs(note_edges, min_members=3)
    assert len(mocs) == 1
    dana = mocs[0]
    assert dana.hub == "Dana"
    assert dana.members == ["Call 1", "Call 2", "Call 3"]
    assert "type/moc" in dana.tags and "person/dana" in dana.tags
    md = dana.to_markdown()
    assert md.startswith("Dana MOC")
    assert "- [[Call 1]]" in md
