import json
from pathlib import Path

import pytest

from importer.manifest import ManifestError, load_manifest

REAL_MANIFEST = (
    Path(__file__).resolve().parent.parent / "sample" / "manifest.json"
)


def test_loads_real_manifest():
    m = load_manifest(REAL_MANIFEST)
    assert m.subtrees, "expected subtrees"
    # The pilot is the Prompts folder.
    pilot = m.pilot()
    assert pilot is not None
    assert "Prompts" in pilot.path
    # Importing subtrees all declare a target.
    for s in m.importing():
        assert s.target


def test_missing_file():
    with pytest.raises(ManifestError):
        load_manifest("/does/not/exist.json")


def test_invalid_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_unknown_disposition_rejected(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"subtrees": [
        {"path": "x", "disposition": "teleport", "target": "Reference/X"}
    ]}), encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_importing_subtree_requires_target(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"subtrees": [
        {"path": "x", "disposition": "migrate"}
    ]}), encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_drop_subtree_needs_no_target(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"subtrees": [
        {"path": "x", "disposition": "drop"}
    ]}), encoding="utf-8")
    m = load_manifest(p)
    assert m.subtrees[0].imports is False
