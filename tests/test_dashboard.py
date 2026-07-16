"""Tests for the dashboard renderer (pure, no I/O)."""

from __future__ import annotations

from importer.dashboard import _page, render_dashboard
from importer.lint import LintDoc, lint
from importer.wiki import build_wiki

_DOCS = [
    LintDoc("03 - R&D/AI/a.md", "A", "transformer attention neural training model"),
    LintDoc("03 - R&D/AI/b.md", "B", "attention transformer neural training loss"),
    LintDoc("03 - R&D/AI/c.md", "C", "neural transformer attention model training"),
    LintDoc("00 - Work/x.md", "X", "client work statement of work agenda notes",
            frontmatter={"people": ["Dana"]}),
]


def test_dashboard_shows_core_numbers_and_sections():
    build = build_wiki(_DOCS, min_cluster=3)
    report = lint(_DOCS)
    body = render_dashboard(build, report, generated="2026-07-04")
    assert "SynthBrain" in body
    assert ">4<" in body                       # 4 notes ingested tile
    assert "Notes by area" in body
    assert "Notes by type" in body
    assert "Top concept areas" in body
    assert "Knowledge health (lint)" in body
    assert "03 - R&amp;D" in body              # a real top-area appears (HTML-escaped)
    assert "Ai" in body                        # the AI concept cluster title
    assert "2026-07-04" in body


def test_dashboard_renders_god_nodes_when_given():
    build = build_wiki(_DOCS, min_cluster=3)
    body = render_dashboard(build, lint(_DOCS), generated="now",
                            hubs=[("03 - R&D/AI/a.md", 4, 1, 3)])
    assert "god nodes" in body
    assert "importer.kgraph" in body
    assert ">a<" in body                          # bare note name as the label
    assert 'title="03 - R&amp;D/AI/a.md"' in body  # full path as the tooltip


def test_page_is_self_contained_html():
    html = _page(render_dashboard(build_wiki(_DOCS), lint(_DOCS), generated="now"))
    assert html.startswith("<!doctype html>")
    assert "<style>" in html and "</style>" in html      # inline CSS, no CDN
    assert "http://" not in html and "https://" not in html  # no external refs
    assert "prefers-color-scheme" in html                # theme-aware
