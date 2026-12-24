"""SAN-63: resume over tied timestamps must not skip a staged record.

Offline and synthetic: in-memory stub source, DryRunMemClient, a temp cursor file.
`_cli_run` mirrors the persist path of `_cmd_run` in `importer/sources/__main__.py`:
load cursor -> since + known ids -> floor = resume_floor(saved, since) ->
run_source, saving the floor after each write -> save `safe_last_seen` when a
timestamp group completed, else the floor.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from importer.mem_client import DryRunMemClient, MemResult
from importer.sources.cursor import frontier, load_cursor, resume_floor, save_cursor
from importer.sources.runner import run_source
from tests.test_sources_runner import _StubSource, _item


class _FailSome(DryRunMemClient):
    def __init__(self, fail_ids: set[str]) -> None:
        super().__init__()
        self.fail_titles = {f"T {i}" for i in fail_ids}

    def create_note(self, title, body, collection, tags):
        res = super().create_note(title, body, collection, tags)
        return MemResult(ok=False, detail="boom") if title in self.fail_titles else res


def _cli_run(src, mem, cursor_path: Path, *, limit: int = 0) -> list[str]:
    cursor = load_cursor(cursor_path)
    since = cursor.get("last_seen")
    known = set(cursor.get("imported_ids", []))
    imported = set(known)
    prior = resume_floor(cursor.get("last_seen"), since)
    written: list[str] = []

    def _persist(pn) -> None:
        sid = str(pn.note.frontmatter["source_id"])
        imported.add(sid)
        written.append(sid)
        save_cursor(cursor_path, prior, imported)

    _, results = run_source(src, mem, since=since, known_ids=known, limit=limit,
                            on_item_done=_persist)
    safe = results.get("safe_last_seen")
    save_cursor(cursor_path, safe if safe is not None else prior, imported)
    return written


def _runs(src, cursor_path, mems, *, limit=0):
    return [_cli_run(src, m, cursor_path, limit=limit) for m in mems]


def test_frontier_holds_before_incomplete_tie_group():
    items = [_item("x", "t1"), _item("y", "t2"), _item("z", "t2")]
    assert frontier(items, {"x", "y"}, key=lambda i: i.id, ts=lambda i: i.timestamp) == "t1"
    assert frontier(items, {"x", "y", "z"}, key=lambda i: i.id, ts=lambda i: i.timestamp) == "t2"


def test_tied_second_fails_is_retried_once(tmp_path):
    src = _StubSource([_item("a", "t1"), _item("b", "t1")])
    cur = tmp_path / "cursor.json"
    r1, r2, r3 = _runs(src, cur, [_FailSome({"b"}), DryRunMemClient(), DryRunMemClient()])
    assert (r1, r2, r3) == (["a"], ["b"], [])
    assert load_cursor(cur) == {"last_seen": "t1", "imported_ids": ["a", "b"]}


def test_tied_reversed_order(tmp_path):
    src = _StubSource([_item("b", "t1"), _item("a", "t1")])
    cur = tmp_path / "cursor.json"
    r1, r2, r3 = _runs(src, cur, [_FailSome({"a"}), DryRunMemClient(), DryRunMemClient()])
    assert (r1, r2, r3) == (["b"], ["a"], [])


def test_tied_limit_one_without_failure(tmp_path):
    src = _StubSource([_item("a", "t1"), _item("b", "t1")])
    cur = tmp_path / "cursor.json"
    r1, r2, r3 = _runs(src, cur, [DryRunMemClient()] * 3, limit=1)
    assert len(r1) == 1 and len(r2) == 1 and r3 == []
    assert sorted(r1 + r2) == ["a", "b"]
    assert load_cursor(cur)["last_seen"] == "t1"


def test_tie_then_later_success_does_not_duplicate(tmp_path):
    src = _StubSource([_item("a", "t1"), _item("b", "t1"), _item("c", "t2")])
    cur = tmp_path / "cursor.json"
    r1, r2, r3 = _runs(src, cur, [_FailSome({"b"}), DryRunMemClient(), DryRunMemClient()])
    assert (r1, r2, r3) == (["a", "c"], ["b"], [])
    assert load_cursor(cur)["last_seen"] == "t2"


def test_every_outstanding_item_retried_once(tmp_path):
    src = _StubSource([_item("a", "t1"), _item("b", "t1"), _item("c", "t2"),
                       _item("d", "t2"), _item("e", "t3")])
    cur = tmp_path / "cursor.json"
    runs = _runs(src, cur, [_FailSome({"b", "d"}), DryRunMemClient(), DryRunMemClient()])
    assert runs[0] == ["a", "c", "e"]
    assert sorted(runs[1]) == ["b", "d"]
    assert runs[2] == []
    counts = Counter(i for r in runs for i in r)
    assert counts == Counter({"a": 1, "b": 1, "c": 1, "d": 1, "e": 1})


def test_saved_cursor_round_trip_keeps_prior_watermark(tmp_path):
    cur = tmp_path / "cursor.json"
    save_cursor(cur, "t0", [])
    src = _StubSource([_item("old", "t0"), _item("a", "t1"), _item("b", "t1")])
    r1 = _cli_run(src, _FailSome({"b"}), cur)
    assert r1 == ["a"]
    assert load_cursor(cur) == {"last_seen": "t0", "imported_ids": ["a"]}
    r2 = _cli_run(src, DryRunMemClient(), cur)
    assert r2 == ["b"]
    assert load_cursor(cur) == {"last_seen": "t1", "imported_ids": ["a", "b"]}
