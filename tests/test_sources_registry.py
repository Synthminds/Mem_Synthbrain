"""Tests for the source registry (sources.json) — config, validation, upsert."""

from __future__ import annotations

import pytest

from importer.sources.registry import (
    RegistryError,
    RegistrySource,
    load_registry,
    remove_source,
    upsert_source,
)


def test_upsert_and_load_roundtrip(tmp_path):
    reg = tmp_path / "sources.json"
    upsert_source(RegistrySource(id="gdrive", type="gdrive", mode="live",
                                 cadence="daily", collection="Reference/Drive"), reg)
    loaded = load_registry(reg)
    assert len(loaded) == 1
    assert loaded[0].id == "gdrive"
    assert loaded[0].mode == "live"
    assert loaded[0].cadence == "daily"


def test_upsert_replaces_same_id(tmp_path):
    reg = tmp_path / "sources.json"
    upsert_source(RegistrySource(id="x", type="fieldy", mode="backfill-only"), reg)
    upsert_source(RegistrySource(id="x", type="fieldy", mode="live",
                                 cadence="hourly"), reg)
    loaded = load_registry(reg)
    assert len(loaded) == 1
    assert loaded[0].mode == "live" and loaded[0].cadence == "hourly"


def test_live_source_requires_real_cadence():
    with pytest.raises(RegistryError):
        RegistrySource(id="x", type="gdrive", mode="live",
                       cadence="manual").validate()


def test_invalid_mode_rejected():
    with pytest.raises(RegistryError):
        RegistrySource(id="x", type="gdrive", mode="sometimes").validate()


def test_remove_source(tmp_path):
    reg = tmp_path / "sources.json"
    upsert_source(RegistrySource(id="a", type="fieldy"), reg)
    upsert_source(RegistrySource(id="b", type="gdrive", mode="live",
                                 cadence="daily"), reg)
    assert remove_source("a", reg) is True
    assert [s.id for s in load_registry(reg)] == ["b"]
    assert remove_source("nope", reg) is False


def test_cursor_path_is_per_source():
    s = RegistrySource(id="gdrive-work", type="gdrive")
    assert s.cursor_path.name == "gdrive-work.json"


def test_load_missing_registry_is_empty(tmp_path):
    assert load_registry(tmp_path / "absent.json") == []


def test_shipped_registry_is_valid():
    # The tracked sources.json at repo root must always parse + validate.
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    sources = load_registry(root / "sources.json")
    assert any(s.id == "fieldy" for s in sources)
