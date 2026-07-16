"""Tests for the resumable cursor primitives (load/save/frontier)."""

from __future__ import annotations

from dataclasses import dataclass

from importer.sources.cursor import frontier, load_cursor, save_cursor


@dataclass
class _Item:
    id: str
    timestamp: str


def test_cursor_roundtrip_and_default(tmp_path):
    p = tmp_path / "c.json"
    assert load_cursor(p) == {"last_seen": None, "imported_ids": []}
    save_cursor(p, "2026-06-20T12:00:00Z", ["b", "a", "a"])
    loaded = load_cursor(p)
    assert loaded["last_seen"] == "2026-06-20T12:00:00Z"
    assert loaded["imported_ids"] == ["a", "b"]        # de-duped + sorted


def test_save_cursor_is_atomic_and_leaves_no_tmp(tmp_path):
    p = tmp_path / "c.json"
    save_cursor(p, "2026-06-20T10:00:00Z", ["a"])
    save_cursor(p, "2026-06-21T10:00:00Z", ["a", "b"])  # overwrite path
    assert load_cursor(p)["imported_ids"] == ["a", "b"]
    assert not (tmp_path / "c.json.tmp").exists()


def _key(i: _Item) -> str:
    return i.id


def _ts(i: _Item) -> str:
    return i.timestamp


def test_frontier_advances_across_resolved_prefix():
    items = [_Item("a", "t1"), _Item("b", "t2"), _Item("c", "t3")]
    assert frontier(items, {"a", "b", "c"}, key=_key, ts=_ts) == "t3"


def test_frontier_stops_at_first_unresolved():
    items = [_Item("a", "t1"), _Item("bad", "t2"), _Item("c", "t3")]
    # advances past a, stops at bad — even though c is resolved
    assert frontier(items, {"a", "c"}, key=_key, ts=_ts) == "t1"


def test_frontier_none_when_earliest_unresolved():
    items = [_Item("bad", "t1"), _Item("b", "t2")]
    assert frontier(items, {"b"}, key=_key, ts=_ts) is None


def test_frontier_orders_by_timestamp_not_input_order():
    items = [_Item("late", "t3"), _Item("early", "t1"), _Item("mid", "t2")]
    # only the two earliest resolved -> watermark is t2, blocked by unresolved late
    assert frontier(items, {"early", "mid"}, key=_key, ts=_ts) == "t2"
