import json
from pathlib import Path

import pytest

from importer.manifest import load_manifest
from importer.mem_client import DryRunMemClient, LiveMemClient
from importer.planner import execute_plan, plan_imports


@pytest.fixture
def fixture_vault(tmp_path: Path) -> Path:
    """A tiny synthetic vault + manifest covering every disposition."""
    root = tmp_path
    # migrate subtree with two notes (one with frontmatter, one without)
    proj = root / "Proj"
    proj.mkdir()
    (proj / "alpha.md").write_text(
        "---\ntags:\n  - research\n---\nAlpha body", encoding="utf-8"
    )
    (proj / "beta.md.md").write_text("Beta body (double ext)", encoding="utf-8")
    # an attachment folder that must be skipped
    att = proj / "attachments"
    att.mkdir()
    (att / "note_in_attachments.md").write_text("should be skipped", encoding="utf-8")

    # drop subtree
    drop = root / "Junk"
    drop.mkdir()
    (drop / "noise.md").write_text("noise", encoding="utf-8")

    manifest = {
        "subtrees": [
            {"path": "Proj", "disposition": "migrate", "target": "Projects/Proj"},
            {"path": "Junk", "disposition": "drop"},
            {"path": "Infra", "disposition": "infrastructure"},
        ]
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_plan_skips_non_importing_and_attachments(fixture_vault: Path):
    m = load_manifest(fixture_vault / "manifest.json")
    plan = plan_imports(m, fixture_vault)

    # Only the two notes under Proj are planned; the attachments note is skipped.
    titles = sorted(pn.note.title for pn in plan.planned)
    assert titles == ["alpha", "beta"]  # beta.md.md -> "beta"

    skipped_paths = {s.path for s in plan.skipped}
    assert skipped_paths == {"Junk", "Infra"}


def test_double_extension_title_cleaned(fixture_vault: Path):
    m = load_manifest(fixture_vault / "manifest.json")
    plan = plan_imports(m, fixture_vault)
    beta = next(pn for pn in plan.planned if pn.note.title == "beta")
    assert not beta.note.title.endswith(".md")


def test_dry_run_records_but_writes_nothing(fixture_vault: Path):
    m = load_manifest(fixture_vault / "manifest.json")
    plan = plan_imports(m, fixture_vault)
    client = DryRunMemClient()
    results = execute_plan(plan, client)

    assert results["created"] == 2
    assert results["updated"] == 0
    assert len(client.created) == 2
    # read-before-write: a search happened for every planned note
    assert len(client.searches) == 2
    # tags applied at creation time
    for rec in client.created:
        assert any(t.startswith("status/") for t in rec["tags"])
        assert rec["collection"] == "Projects/Proj"


def test_update_path_when_search_finds_existing(fixture_vault: Path):
    m = load_manifest(fixture_vault / "manifest.json")
    plan = plan_imports(m, fixture_vault)

    class ExistingClient(DryRunMemClient):
        def search_notes(self, query):
            self.searches.append(query)
            return [{"id": "existing-123"}]

    results = execute_plan(plan, ExistingClient())
    assert results["updated"] == 2
    assert results["created"] == 0


def test_pilot_selection(fixture_vault: Path):
    # Mark Proj as pilot via a fresh manifest.
    data = json.loads((fixture_vault / "manifest.json").read_text())
    data["subtrees"][0]["pilot"] = True
    (fixture_vault / "m2.json").write_text(json.dumps(data), encoding="utf-8")
    m = load_manifest(fixture_vault / "m2.json")
    plan = plan_imports(m, fixture_vault, pilot=True)
    assert plan.planned_count == 2
    assert not plan.skipped  # only the pilot subtree was considered


def test_live_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("MEM_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        LiveMemClient()


def test_live_client_constructs_with_key_and_builds_content(monkeypatch):
    monkeypatch.setenv("MEM_API_KEY", "test-key")
    c = LiveMemClient()
    assert c.api_key == "test-key"
    content = c._content("My Title", "Body", ["source/fieldy", "type/conversation"])
    assert content.splitlines()[0] == "My Title"  # first line = title
    assert "#source/fieldy #type/conversation" in content  # hashtags = tags
