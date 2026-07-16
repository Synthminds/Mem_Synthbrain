"""Tests for the generic runner over a minimal non-Fieldy Source.

These prove the framework machinery independently of Fieldy: dedup, quality
filter, enrich/defer, the frontier watermark, and the on_item_done callback.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from importer.mem_client import DryRunMemClient, MemResult
from importer.notes import Note
from importer.sources.base import SourceError, SourceItem
from importer.sources.runner import run_source


def _item(iid: str, ts: str, body: str = "some body text",
          kind: str = "") -> SourceItem:
    return SourceItem(id=iid, title=f"T {iid}", timestamp=ts, body=body, kind=kind)


@dataclass
class _StubSource:
    """A minimal in-memory Source (no network) exercising every hook."""

    items: list[SourceItem]
    name: str = "stub"
    collection: str = "Reference/Stub"
    min_chars: int = 0
    fail_enrich: set[str] = field(default_factory=set)

    def iter_items(self, since: str | None = None) -> Iterator[SourceItem]:
        for it in sorted(self.items, key=lambda x: x.timestamp):
            if since is None or it.timestamp > since:
                yield it

    def to_note(self, item: SourceItem) -> Note:
        return Note(
            source_path=Path(f"{self.name}/{item.id}.md"),
            rel_path=f"{self.name}/{item.id}.md",
            title=item.title, body=item.body,
            frontmatter={"source_id": item.id},
            tags=["source/stub"], target_collection=self.collection,
            disposition="migrate", flags=[f"source:{self.name}"])

    def needs_enrich(self, item: SourceItem) -> bool:
        return not item.body.strip()

    def enrich(self, item: SourceItem) -> None:
        if item.id in self.fail_enrich:
            raise SourceError(f"enrich failed for {item.id}")
        item.body = f"enriched body for {item.id}"

    def is_low_quality(self, item: SourceItem) -> bool:
        return bool(self.min_chars and len(item.body.strip()) < self.min_chars)


def test_backfill_plans_everything():
    src = _StubSource([_item("a", "t1"), _item("b", "t2")])
    plan, results = run_source(src, DryRunMemClient(), since=None)
    assert plan.planned_count == 2
    assert results["created"] == 2
    assert results["safe_last_seen"] == "t2"


def test_dedup_skips_known_ids():
    src = _StubSource([_item("a", "t1"), _item("b", "t2")])
    plan, _ = run_source(src, DryRunMemClient(), known_ids={"a"})
    assert [pn.note.frontmatter["source_id"] for pn in plan.planned] == ["b"]


def test_quality_filter_prunes_and_counts_as_resolved():
    src = _StubSource([_item("short", "t1", body="hi"), _item("ok", "t2")],
                      min_chars=5)
    plan, results = run_source(src, DryRunMemClient())
    assert plan.pruned_count == 1
    # pruned item is resolved, so the watermark advances past it
    assert results["safe_last_seen"] == "t2"


def test_enrich_fills_blank_bodies():
    src = _StubSource([_item("a", "t1", body="")])
    plan, _ = run_source(src, DryRunMemClient(), enrich=True)
    assert "enriched body for a" in plan.planned[0].note.body


def test_enrich_off_leaves_body_blank():
    src = _StubSource([_item("a", "t1", body="")])
    plan, _ = run_source(src, DryRunMemClient(), enrich=False)
    assert plan.planned[0].note.body == ""


def test_deferred_enrich_holds_watermark_when_earliest():
    # 'bad' is EARLIEST and its enrich fails -> deferred, watermark must not pass
    src = _StubSource([_item("bad", "t1", body=""), _item("ok", "t2", body="")],
                      fail_enrich={"bad"})
    plan, results = run_source(src, DryRunMemClient(), enrich=True)
    assert [pn.note.frontmatter["source_id"] for pn in plan.planned] == ["ok"]
    assert results["deferred"] == 1
    assert results["safe_last_seen"] is None


def test_deferred_enrich_when_latest_advances_watermark():
    src = _StubSource([_item("ok", "t1", body=""), _item("bad", "t2", body="")],
                      fail_enrich={"bad"})
    _, results = run_source(src, DryRunMemClient(), enrich=True)
    assert results["safe_last_seen"] == "t1"


def test_limit_caps_planned():
    src = _StubSource([_item(x, f"t{i}") for i, x in enumerate("abcd")])
    plan, _ = run_source(src, DryRunMemClient(), limit=2)
    assert plan.planned_count == 2


class _FailingMem(DryRunMemClient):
    def __init__(self, fail_title: str) -> None:
        super().__init__()
        self.fail_title = fail_title

    def create_note(self, title, body, collection, tags):
        res = super().create_note(title, body, collection, tags)
        return MemResult(ok=False, detail="boom") if title == self.fail_title else res


def test_failed_write_holds_watermark_and_callback_fires_on_success_only():
    src = _StubSource([_item("x", "t1"), _item("y", "t2")])
    # source titles are "T x" / "T y"
    done: list[str] = []
    _, results = run_source(
        src, _FailingMem("T x"),
        on_item_done=lambda pn: done.append(pn.note.frontmatter["source_id"]))
    assert results["failed"] == 1
    assert done == ["y"]
    assert results["safe_last_seen"] is None    # stuck before x


def test_partial_pull_survives_source_error():
    @dataclass
    class _Flaky(_StubSource):
        def iter_items(self, since: str | None = None) -> Iterator[SourceItem]:
            yield self.items[0]
            raise SourceError("window closed")

    src = _Flaky([_item("a", "t1"), _item("b", "t2")])
    plan, results = run_source(src, DryRunMemClient())
    assert plan.planned_count == 1
    assert results["total"] == 1
