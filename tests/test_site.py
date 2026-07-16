"""Tests for the hostable hub bundle (importer/site.py)."""

from __future__ import annotations

import json

from importer.site import build_hub_html, build_site


def test_hub_html_is_self_contained_and_frames_siblings():
    html = build_hub_html(notes=658, cols=12, concepts=154, entities=42,
                          generated="2026-07-16")
    assert html.startswith("<!doctype html>")
    assert 'src="graph.html"' in html
    assert 'src="dashboard.html"' in html
    assert "658" in html and "154" in html and "42" in html
    assert "2026-07-16" in html
    # a Mem launcher, no embedded iframe of mem (it blocks framing)
    assert "https://mem.ai/notes" in html
    assert "<iframe src=\"https://mem.ai" not in html


def _fixture(tmp_path):
    (tmp_path / "Area").mkdir()
    (tmp_path / "Area" / "a.md").write_text(
        "# Alpha\n\ngraph database nodes edges query", encoding="utf-8")
    (tmp_path / "Area" / "b.md").write_text(
        "# Beta\n\ngraph database nodes edges traversal", encoding="utf-8")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({
        "version": 1, "status": "approved",
        "subtrees": [{"path": "Area", "md": 2, "disposition": "migrate",
                      "target": "Reference/Area"}],
    }), encoding="utf-8")
    return manifest


def test_build_site_writes_three_files(tmp_path):
    manifest = _fixture(tmp_path)
    out = tmp_path / "site"
    stats = build_site(tmp_path, out, manifest, ledger=None,
                       mem_url_template="https://mem.ai/notes/{id}",
                       generated="now")
    assert (out / "index.html").exists()
    assert (out / "graph.html").exists()
    assert (out / "dashboard.html").exists()
    assert stats["nodes"] == 2
    assert stats["collections"] == 1          # Reference/Area
    # the graph carries real paths (private bundle, NOT redacted to n0000)
    graph_html = (out / "graph.html").read_text(encoding="utf-8")
    assert "Area/a.md" in graph_html
    assert "Reference/Area" in graph_html     # Mem category present on nodes


def test_build_site_joins_ledger_for_mem_links(tmp_path):
    manifest = _fixture(tmp_path)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"Area/a.md": "note-uuid-a"}), encoding="utf-8")
    out = tmp_path / "site"
    build_site(tmp_path, out, manifest, ledger=ledger,
               mem_url_template="https://mem.ai/notes/{id}", generated="now")
    graph_html = (out / "graph.html").read_text(encoding="utf-8")
    assert "note-uuid-a" in graph_html
    assert "https://mem.ai/notes/{id}" in graph_html   # template in meta
