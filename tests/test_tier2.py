"""Tests for the Tier-2 nearest-anchor classifier and the routing rule."""

from __future__ import annotations

from importer.ontology import Classification, NodeType, classify
from importer.tier2 import Tier2Classifier, refine


def test_meeting_text_ranks_meeting_first():
    clf = Tier2Classifier()
    label, score, _margin = clf.classify(
        "Agenda for the standup: action items, owners, and next steps decided."
    )
    assert label is NodeType.MEETING
    assert score > 0


def test_source_text_ranks_source_first():
    clf = Tier2Classifier()
    label, _s, _m = clf.classify(
        "Highlights from the article I read; the author published a great paper."
    )
    assert label is NodeType.SOURCE


def test_refine_leaves_confident_tier1_untouched():
    base = Classification(NodeType.PERSON, None, None, ["type/person"], 1.0)
    out = refine(base, "anything at all", tier1_ceiling=0.5)
    assert out is base  # short-circuits, no change


def test_refine_upgrades_low_confidence_note():
    # Tier-1 default 'note' (low confidence) over clearly meeting-ish text.
    base = classify("Weekly team", "agenda attendees action items next steps "
                                   "owners decided follow up scheduled")
    assert base.node_type is NodeType.MEETING or base.confidence < 0.5
    low = Classification(NodeType.NOTE, None, None,
                         ["type/note", "status/active"], 0.4)
    out = refine(low, "agenda attendees action items next steps owners decided")
    assert out.node_type is NodeType.MEETING
    assert "type/meeting" in out.tags and "type/note" not in out.tags
    assert out.confidence > 0.4
    assert any("tier2" in r for r in out.rationale)


def test_refine_respects_tier2_floor():
    low = Classification(NodeType.NOTE, None, None, ["type/note"], 0.3)
    # gibberish → no anchor clears the floor → unchanged
    out = refine(low, "zzzq wq xqz", tier2_floor=0.9)
    assert out.node_type is NodeType.NOTE
