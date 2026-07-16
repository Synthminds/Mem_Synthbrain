"""Tests for the executable Mem ops plan (OpRecordingMemClient + emit/load)."""

from __future__ import annotations

from pathlib import Path

from importer.mem_ops import (
    ID_MARKER,
    MemOp,
    OpRecordingMemClient,
    emit_ops,
    load_ops,
)
from importer.notes import Note
from importer.planner import ImportPlan, PlannedNote, execute_plan


def _note(source_id: str, *, fieldy: bool = False,
          collection: str = "Reference/X") -> Note:
    key = "fieldy_id" if fieldy else "source_id"
    return Note(
        source_path=Path(f"s/{source_id}.md"), rel_path=f"s/{source_id}.md",
        title=f"Title {source_id}", body="the body",
        frontmatter={key: source_id}, tags=["type/note", "source/x"],
        target_collection=collection, disposition="migrate", flags=[])


def test_write_note_records_upsert_with_source_id_and_collection():
    rec = OpRecordingMemClient()
    res = rec.write_note(_note("f1"))
    assert res.ok
    assert len(rec.ops) == 1
    op = rec.ops[0]
    assert op.kind == "upsert"
    assert op.source_id == "f1"
    assert op.collection == "Reference/X"
    assert op.tags == ["type/note", "source/x"]


def test_write_note_reads_fieldy_id_fallback():
    rec = OpRecordingMemClient()
    rec.write_note(_note("conv9", fieldy=True))
    assert rec.ops[0].source_id == "conv9"


def test_marker_stamps_source_id_for_later_lookup():
    op = MemOp("upsert", "f1", "T", "b")
    assert f"{ID_MARKER}=f1" in op.marker()
    assert MemOp("upsert", None, "T", "b").marker() == ""


def test_execute_plan_prefers_write_note_fast_path():
    # The op-recorder gets the WHOLE note (source_id + collection), which the
    # decomposed create_note signature would have dropped.
    rec = OpRecordingMemClient()
    plan = ImportPlan(planned=[
        PlannedNote(note=_note("a"), subtree_path="s"),
        PlannedNote(note=_note("b"), subtree_path="s"),
    ])
    results = execute_plan(plan, rec)
    assert results["created"] == 2
    assert [op.source_id for op in rec.ops] == ["a", "b"]
    assert rec.searches == []             # rich path skips the title search


def test_emit_and_load_roundtrip(tmp_path):
    rec = OpRecordingMemClient()
    rec.write_note(_note("a"))
    rec.write_note(_note("b", collection="Reference/Y"))
    p = emit_ops(tmp_path / "ops.json", rec.ops)
    assert not (tmp_path / "ops.json.tmp").exists()
    loaded = load_ops(p)
    assert [op.source_id for op in loaded] == ["a", "b"]
    assert loaded[1].collection == "Reference/Y"


def test_classic_clients_unaffected_by_fast_path():
    # A client WITHOUT write_note still uses the search -> create/update path.
    from importer.mem_client import DryRunMemClient
    dry = DryRunMemClient()
    plan = ImportPlan(planned=[PlannedNote(note=_note("a"), subtree_path="s")])
    results = execute_plan(plan, dry)
    assert results["created"] == 1
    assert dry.searches == ["Title a"]    # classic path DID search by title
