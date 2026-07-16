"""Tests for the SynthBrain ontology / classification layer."""

from __future__ import annotations

from importer.ontology import (
    FACETS,
    Lifecycle,
    NodeType,
    RelationType,
    classify,
)


def test_fieldy_conversation_is_typed_and_sourced():
    c = classify("Career longevity chat", "Unknown: hi\nUnknown: bye",
                 source="fieldy")
    assert c.node_type is NodeType.CONVERSATION
    assert "type/conversation" in c.tags
    assert "source/fieldy" in c.tags
    assert "para/resource" in c.tags  # captured logs are Resources
    assert c.confidence >= 0.8


def test_fieldy_with_named_speakers_becomes_meeting():
    c = classify("Q3 roadmap sync", "lots of talk",
                 source="fieldy", participants=["Alex", "Dana", "Unknown"])
    assert c.node_type is NodeType.MEETING


def test_frontmatter_type_wins_with_full_confidence():
    c = classify("Dana Lee", "bio", frontmatter={"type": "Person"})
    assert c.node_type is NodeType.PERSON
    assert c.confidence == 1.0
    assert "type/person" in c.tags


def test_date_titled_note_is_daily():
    c = classify("2026-07-04 morning", "woke up, coffee")
    assert c.node_type is NodeType.DAILY


def test_checkbox_heavy_note_is_task_list():
    body = "- [ ] a\n- [x] b\n- [ ] c\n- [ ] d"
    c = classify("Errands", body)
    assert c.node_type is NodeType.TASK


def test_project_collection_sets_lifecycle_and_domain():
    c = classify("Kickoff notes", "body", target_collection="Projects/SynthBrain")
    assert c.lifecycle is Lifecycle.PROJECT
    assert "para/project" in c.tags
    assert "domain/synthbrain" in c.tags


def test_archive_disposition_forces_archive_lifecycle():
    c = classify("Old note", "body", disposition="archive-only")
    assert c.lifecycle is Lifecycle.ARCHIVE
    assert "para/archive" in c.tags


def test_tags_are_deduped_and_every_tag_is_namespaced():
    c = classify("x", "y", source="fieldy", status="active", priority="medium")
    assert len(c.tags) == len(set(c.tags))
    assert all("/" in t and t.split("/", 1)[0] in FACETS for t in c.tags)


def test_default_note_has_low_confidence_for_later_tiers():
    c = classify("Some stray thought", "just a line")
    assert c.node_type is NodeType.NOTE
    assert c.confidence < 0.5  # embedding/LLM tier may override


def test_relation_vocabulary_is_active_voice_slugs():
    assert RelationType.AUTHORED_BY.value == "authored_by"
    assert {r.value for r in RelationType} >= {"mentions", "part_of", "relates_to"}
