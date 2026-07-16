"""Tests for the knowledge-health lint pass."""

from __future__ import annotations

from importer.lint import LintDoc, lint


def _cats(report) -> set[str]:
    return {f.category for f in report.findings}


def _subjects(report, category) -> set[str]:
    return {f.subject for f in report.findings if f.category == category}


def test_orphan_note_flagged():
    docs = [
        LintDoc("a", "Mem migration",
                "we migrate the vault to mem using the importer pipeline again"),
        LintDoc("b", "Mem pipeline",
                "the importer pipeline migrates vault notes into mem cleanly"),
        LintDoc("c", "Guppy care",
                "feed the aquarium fish flakes each morning near the window"),
    ]
    rep = lint(docs, orphan_min_score=0.05)
    assert "c" in _subjects(rep, "orphan")     # unrelated → orphan
    assert "a" not in _subjects(rep, "orphan")  # a/b are similar


def test_thin_and_missing_frontmatter():
    docs = [LintDoc("t", "Stub", "too short")]
    rep = lint(docs)
    assert "thin" in _cats(rep)
    assert "no-frontmatter" in _cats(rep)


def test_vocab_drift_unknown_facet_and_unfaceted():
    docs = [LintDoc("v", "Note", "body " * 40,
                    tags=("type/note", "banana/x", "loose"),
                    frontmatter={"x": 1})]
    rep = lint(docs)
    details = " ".join(f.detail for f in rep.findings if f.category == "vocab-drift")
    assert "banana/" in details          # unknown facet
    assert "loose" in details            # un-faceted
    assert "type/note" not in details    # valid facet not flagged


def test_stale_status_from_tag_and_frontmatter():
    docs = [
        LintDoc("s1", "Old idea", "body " * 40, tags=("status/someday",),
                frontmatter={"x": 1}),
        LintDoc("s2", "Archived", "body " * 40, frontmatter={"status": "archived"}),
        LintDoc("s3", "Active", "body " * 40, tags=("status/active",),
                frontmatter={"x": 1}),
    ]
    rep = lint(docs)
    assert _subjects(rep, "stale") == {"s1", "s2"}  # active is not stale


def test_under_linked_entity_without_page():
    # "Dana" appears in 3 notes, none titled Dana -> under-linked entity.
    docs = [
        LintDoc("n1", "Call 1", "body", frontmatter={"people": ["Dana"]}),
        LintDoc("n2", "Call 2", "body", frontmatter={"people": ["Dana"]}),
        LintDoc("n3", "Call 3", "body", frontmatter={"people": ["Dana"]}),
    ]
    rep = lint(docs, min_entity_refs=3)
    assert "Dana" in _subjects(rep, "under-linked")


def test_entity_with_its_own_page_not_flagged():
    docs = [
        LintDoc("n1", "Call", "body", frontmatter={"people": ["Dana"]}),
        LintDoc("n2", "Call2", "body", frontmatter={"people": ["Dana"]}),
        LintDoc("dana", "Dana", "bio page", frontmatter={"type": "person"}),
    ]
    rep = lint(docs, min_entity_refs=2)
    assert "Dana" not in _subjects(rep, "under-linked")  # has a page


def test_report_markdown_has_summary_and_is_typed():
    rep = lint([LintDoc("t", "Stub", "x")])
    md = rep.to_markdown()
    assert md.startswith("# SynthBrain — Lint Report")
    assert "#type/moc" in md and "#kind/lint" in md
    assert "## Summary" in md
