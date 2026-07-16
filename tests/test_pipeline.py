"""Tests for the consolidated full-pipe ops plan (vault + wiki)."""

from __future__ import annotations

import json

from importer.mem_ops import load_ops
from importer.pipeline import WIKI_COLLECTION, vault_ops, wiki_ops


def _mk_wiki(root):
    wiki = root / "wiki"
    (wiki / "concepts").mkdir(parents=True)
    (wiki / "entities").mkdir()
    (wiki / "index.md").write_text("# SynthBrain Wiki — Index\n\nbody",
                                   encoding="utf-8")
    (wiki / "concepts" / "ai.md").write_text(
        "Ai\n\nTags: #type/concept #status/active\n\n> cluster", encoding="utf-8")
    (wiki / "entities" / "person-dana.md").write_text(
        "Dana\n\nTags: #type/person\n\n> referenced", encoding="utf-8")


def test_wiki_ops_cover_index_and_pages(tmp_path):
    _mk_wiki(tmp_path)
    ops = wiki_ops(tmp_path)
    ids = [op.source_id for op in ops]
    assert ids == ["wiki/index.md", "wiki/concepts/ai.md",
                   "wiki/entities/person-dana.md"]
    assert all(op.collection == WIKI_COLLECTION for op in ops)
    assert all(op.kind == "upsert" for op in ops)


def test_wiki_ops_parse_title_and_tags(tmp_path):
    _mk_wiki(tmp_path)
    by_id = {op.source_id: op for op in wiki_ops(tmp_path)}
    assert by_id["wiki/index.md"].title == "SynthBrain Wiki — Index"
    assert by_id["wiki/concepts/ai.md"].tags == ["type/concept", "status/active"]


def test_wiki_ops_empty_when_no_wiki(tmp_path):
    assert wiki_ops(tmp_path) == []


def test_wiki_ops_skip_yaml_frontmatter_for_title_and_tags(tmp_path):
    # Regression (reviewer catch): the REAL index.md/SCHEMA.md open with a YAML
    # block — the title must come from the first heading AFTER it (never "---")
    # and tags from the frontmatter `tags:` list.
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "index.md").write_text(
        "---\ncreated: 2026-07-04\ntags:\n  - type/moc\n  - status/active\n"
        "type: moc\n---\n\n# SynthBrain Wiki — Index\n\n> catalog body\n",
        encoding="utf-8")
    (op,) = wiki_ops(tmp_path)
    assert op.title == "SynthBrain Wiki — Index"      # not "---"
    assert op.tags == ["type/moc", "status/active"]
    assert "---" not in op.body.splitlines()[0:1]     # frontmatter stripped
    assert "# SynthBrain Wiki — Index" in op.body


def test_vault_ops_carry_relpath_source_id(tmp_path):
    (tmp_path / "Area" / "sub").mkdir(parents=True)
    (tmp_path / "Area" / "sub" / "note.md").write_text(
        "# A Note\n\nreal content here", encoding="utf-8")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({
        "version": 1, "status": "approved",
        "subtrees": [{"path": "Area", "md": 1, "disposition": "migrate",
                      "target": "Reference/Area"}],
    }), encoding="utf-8")
    ops = vault_ops(tmp_path, manifest)
    assert len(ops) == 1
    assert ops[0].source_id == "Area/sub/note.md"
    assert ops[0].collection == "Reference/Area"
    assert ops[0].tags                    # full tag set applied at creation time


def test_ops_roundtrip_through_emit(tmp_path):
    _mk_wiki(tmp_path)
    from importer.mem_ops import emit_ops
    p = emit_ops(tmp_path / "ops.json", wiki_ops(tmp_path))
    assert [op.source_id for op in load_ops(p)] == [
        "wiki/index.md", "wiki/concepts/ai.md", "wiki/entities/person-dana.md"]


def test_replay_is_resumable_and_idempotent(tmp_path):
    from importer.mem_client import DryRunMemClient, MemResult
    from importer.mem_ops import replay_ops
    _mk_wiki(tmp_path)
    ops = wiki_ops(tmp_path)
    ledger = tmp_path / "ledger.json"

    class _FlakyMem(DryRunMemClient):
        def __init__(self, fail_title):
            super().__init__()
            self.fail_title = fail_title

        def create_note(self, title, body, collection, tags):
            res = super().create_note(title, body, collection, tags)
            if title == self.fail_title:
                return MemResult(ok=False, detail="boom")
            return res

    # First run: the concept page fails -> written=2, failed=1, ledger has 2.
    stats = replay_ops(ops, _FlakyMem("Ai"), ledger)
    assert stats == {"replayed": 2, "skipped": 0, "failed": 1}
    # Second run: the 2 in the ledger are skipped; the failed one retries OK.
    stats2 = replay_ops(ops, DryRunMemClient(), ledger)
    assert stats2 == {"replayed": 1, "skipped": 2, "failed": 0}
    # Third run: everything skipped — fully idempotent.
    stats3 = replay_ops(ops, DryRunMemClient(), ledger)
    assert stats3 == {"replayed": 0, "skipped": 3, "failed": 0}


def test_replay_appends_source_id_marker(tmp_path):
    from importer.mem_client import DryRunMemClient
    from importer.mem_ops import ID_MARKER, replay_ops

    class _Capture(DryRunMemClient):
        bodies: list = []

        def create_note(self, title, body, collection, tags):
            self.bodies.append(body)
            return super().create_note(title, body, collection, tags)

    _mk_wiki(tmp_path)
    mem = _Capture()
    _Capture.bodies = []
    replay_ops(wiki_ops(tmp_path), mem, tmp_path / "l.json", limit=1)
    assert ID_MARKER in _Capture.bodies[0]   # supersede lookup key embedded


def test_replay_limit_caps_new_writes(tmp_path):
    from importer.mem_client import DryRunMemClient
    from importer.mem_ops import replay_ops
    _mk_wiki(tmp_path)
    stats = replay_ops(wiki_ops(tmp_path), DryRunMemClient(),
                       tmp_path / "l.json", limit=2)
    assert stats["replayed"] == 2
