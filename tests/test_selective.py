import json
from pathlib import Path

from importer.manifest import load_manifest
from importer.planner import plan_imports


def _vault(tmp_path: Path, disposition: str) -> Path:
    root = tmp_path
    sub = root / "Area"
    sub.mkdir()
    (sub / "thin.md").write_text("tiny", encoding="utf-8")          # 4 chars
    (sub / "rich.md").write_text("x" * 500, encoding="utf-8")       # 500 chars
    manifest = {"subtrees": [
        {"path": "Area", "disposition": disposition, "target": "Reference/Area"}
    ]}
    (root / "m.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_selective_prunes_thin_stubs(tmp_path: Path):
    root = _vault(tmp_path, "migrate-selective")
    m = load_manifest(root / "m.json")
    plan = plan_imports(m, root, min_chars=100)
    titles = [pn.note.title for pn in plan.planned]
    assert titles == ["rich"]
    assert plan.pruned_count == 1
    assert any("thin.md" in p for p in plan.pruned_thin)


def test_plain_migrate_never_pruned(tmp_path: Path):
    root = _vault(tmp_path, "migrate")
    m = load_manifest(root / "m.json")
    plan = plan_imports(m, root, min_chars=100)
    # Even with min_chars set, non-selective 'migrate' keeps everything.
    assert sorted(pn.note.title for pn in plan.planned) == ["rich", "thin"]
    assert plan.pruned_count == 0


def test_min_chars_zero_disables_pruning(tmp_path: Path):
    root = _vault(tmp_path, "migrate-selective")
    m = load_manifest(root / "m.json")
    plan = plan_imports(m, root, min_chars=0)
    assert plan.planned_count == 2
    assert plan.pruned_count == 0
