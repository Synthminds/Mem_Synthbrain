"""Tests for the wiki ingest (local synthesis) build."""

from __future__ import annotations

from importer.lint import LintDoc
from importer.wiki import build_wiki, render_index


def test_build_wiki_concept_per_folder_area_named_by_terms():
    docs = [
        LintDoc("03 - R&D/AI/a.md", "A",
                "transformer attention model training gradient descent neural"),
        LintDoc("03 - R&D/AI/b.md", "B",
                "attention transformer neural network training loss gradient"),
        LintDoc("03 - R&D/AI/c.md", "C",
                "neural transformer attention model gradient training network"),
        LintDoc("00 - Work/solo.md", "Solo", "one-off note nothing else here"),
    ]
    build = build_wiki(docs, min_cluster=3)
    assert build.scanned == 4
    # the AI folder (3 notes) becomes a concept; the solo Work note does not.
    assert len(build.concepts) == 1
    c = build.concepts[0]
    assert set(c.members) == {"03 - R&D/AI/a.md", "03 - R&D/AI/b.md",
                              "03 - R&D/AI/c.md"}
    assert c.slug.endswith("ai")
    assert any(t in {"transformer", "attention", "neural", "gradient", "training"}
               for t in c.terms)
    assert c.to_markdown().splitlines()[0] == c.title


def test_build_wiki_authors_entity_pages_above_threshold():
    docs = [
        LintDoc("n1.md", "Call 1", "body", frontmatter={"people": ["Dana"]}),
        LintDoc("n2.md", "Call 2", "body", frontmatter={"people": ["Dana"]}),
        LintDoc("n3.md", "Solo", "body", frontmatter={"people": ["Sam"]}),
    ]
    build = build_wiki(docs, min_entity_sources=2)
    names = {e.name for e in build.entities}
    assert "Dana" in names          # 2 sources
    assert "Sam" not in names       # only 1


def test_render_index_has_counts_and_links():
    docs = [
        LintDoc("00 - Work/a.md", "A", "alpha beta gamma delta epsilon zeta eta"),
        LintDoc("00 - Work/b.md", "B", "alpha beta gamma delta epsilon zeta eta"),
        LintDoc("00 - Work/c.md", "C", "alpha beta gamma delta epsilon zeta eta"),
    ]
    idx = render_index(build_wiki(docs, min_cluster=3))
    assert "# SynthBrain Wiki — Index" in idx
    assert "## Notes by area" in idx and "00 - Work" in idx
    assert "## Concepts" in idx
    assert "sources: 3" in idx
