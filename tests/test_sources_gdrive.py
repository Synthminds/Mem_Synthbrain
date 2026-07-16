"""Tests for the Google Drive connector (pure — reads a staged manifest)."""

from __future__ import annotations

import json

from importer.mem_client import DryRunMemClient
from importer.sources.gdrive import GDriveSource, write_manifest
from importer.sources.runner import run_source

_FILES = [
    {"id": "f1", "name": "Q3 Plan", "mime_type": "application/vnd.google-apps.document",
     "modified_time": "2026-07-01T10:00:00Z", "text": "roadmap milestones and owners",
     "web_url": "https://docs.google.com/d/f1"},
    {"id": "f2", "name": "Notes", "mime_type": "text/plain",
     "modified_time": "2026-07-02T12:00:00Z", "text": "meeting notes about the launch"},
    {"id": "f3", "name": "Empty binary", "mime_type": "image/png",
     "modified_time": "2026-07-03T09:00:00Z", "text": ""},   # no extractable text
]


def _staged(tmp_path, files=_FILES):
    write_manifest(tmp_path, files)
    return GDriveSource(staging=tmp_path)


def test_write_manifest_roundtrips(tmp_path):
    p = write_manifest(tmp_path, _FILES)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert [f["id"] for f in data["files"]] == ["f1", "f2", "f3"]
    assert not (tmp_path / "manifest.json.tmp").exists()


def test_iter_items_orders_by_modified_time(tmp_path):
    src = _staged(tmp_path)
    ids = [it.id for it in src.iter_items()]
    assert ids == ["f1", "f2", "f3"]


def test_since_filters_to_changed_files(tmp_path):
    src = _staged(tmp_path)
    ids = [it.id for it in src.iter_items(since="2026-07-01T10:00:00Z")]
    assert ids == ["f2", "f3"]                       # strictly after the watermark


def test_to_note_classifies_and_tags_source(tmp_path):
    src = _staged(tmp_path)
    item = next(src.iter_items())
    note = src.to_note(item)
    assert note.frontmatter["source"] == "gdrive"
    assert note.frontmatter["source_id"] == "f1"
    assert note.frontmatter["modified_time"] == "2026-07-01T10:00:00Z"
    assert "source/gdrive" in note.tags
    assert "docs.google.com/d/f1" in note.body       # link preserved in body


def test_empty_text_file_is_low_quality(tmp_path):
    src = _staged(tmp_path)
    items = {it.id: it for it in src.iter_items()}
    assert src.is_low_quality(items["f3"]) is True    # image, no extracted text
    assert src.is_low_quality(items["f1"]) is False


def test_backfill_creates_notes_for_text_files_only(tmp_path):
    src = _staged(tmp_path)
    plan, results = run_source(src, DryRunMemClient(), since=None)
    created = [pn.note.frontmatter["source_id"] for pn in plan.planned]
    assert created == ["f1", "f2"]                    # f3 pruned (empty)
    assert results["created"] == 2
    # watermark advances past the pruned empty file too (it is resolved)
    assert results["safe_last_seen"] == "2026-07-03T09:00:00Z"


def test_changed_file_skipped_when_id_known_but_watermark_advances(tmp_path):
    # f1 already imported; a live re-check stages f1 (edited) + new f2.
    src = _staged(tmp_path, files=[
        {"id": "f1", "name": "Q3 Plan v2", "mime_type": "text/plain",
         "modified_time": "2026-07-05T10:00:00Z", "text": "edited roadmap"},
        {"id": "f2", "name": "Notes", "mime_type": "text/plain",
         "modified_time": "2026-07-02T12:00:00Z", "text": "launch notes"},
    ])
    plan, results = run_source(src, DryRunMemClient(), known_ids={"f1"})
    created = [pn.note.frontmatter["source_id"] for pn in plan.planned]
    assert created == ["f2"]                          # changed f1 deferred to Phase C
    # f1 is a known id -> resolved -> watermark still advances past it
    assert results["safe_last_seen"] == "2026-07-05T10:00:00Z"


def test_missing_manifest_yields_nothing(tmp_path):
    src = GDriveSource(staging=tmp_path / "absent")
    assert list(src.iter_items()) == []
