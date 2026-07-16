from pathlib import Path

from importer.preflight import (
    analyze_attachments,
    apply_renames,
    find_double_extension,
    plan_renames,
)


def test_finds_and_renames_double_extension(tmp_path: Path):
    (tmp_path / "a.md.md").write_text("x", encoding="utf-8")
    (tmp_path / "b.md").write_text("y", encoding="utf-8")
    doubles = find_double_extension(tmp_path)
    assert [p.name for p in doubles] == ["a.md.md"]

    renames = plan_renames(doubles)
    assert renames[0].new.name == "a.md"

    apply_renames(renames)
    assert (tmp_path / "a.md").exists()
    assert not (tmp_path / "a.md.md").exists()


def test_rename_collision_is_skipped(tmp_path: Path):
    (tmp_path / "a.md.md").write_text("x", encoding="utf-8")
    (tmp_path / "a.md").write_text("already here", encoding="utf-8")
    renames = plan_renames(find_double_extension(tmp_path))
    assert renames[0].skipped_reason == "target exists"
    apply_renames(renames)
    # Original untouched because target existed.
    assert (tmp_path / "a.md.md").exists()
    assert (tmp_path / "a.md").read_text() == "already here"


def test_attachment_orphans_and_broken_refs(tmp_path: Path):
    # A note that embeds one image (present) and links one (missing).
    (tmp_path / "note.md").write_text(
        "See ![[diagram.png]] and ![alt](missing.pdf)", encoding="utf-8"
    )
    att = tmp_path / "attachments"
    att.mkdir()
    (att / "diagram.png").write_bytes(b"\x89PNG")
    (att / "unused.png").write_bytes(b"\x89PNG")  # orphan

    rep = analyze_attachments(tmp_path)
    assert rep.by_ext.get(".png") == 2
    assert "unused.png" in rep.orphans
    assert "diagram.png" not in rep.orphans      # referenced
    assert "missing.pdf" in rep.broken_refs       # referenced but absent


def test_main_report_only_does_not_mutate(tmp_path: Path, capsys):
    from importer.preflight import main
    (tmp_path / "x.md.md").write_text("x", encoding="utf-8")
    rc = main(["--root", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "x.md.md").exists()  # not applied
    out = capsys.readouterr().out
    assert "would rename" in out
