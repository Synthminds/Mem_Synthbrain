"""Tests for the Fieldy AI -> Mem pull pipeline (importer/fieldy.py).

These exercise everything that is NOT schema-dependent: the normalized
transform, tag set, dedup, cursor, and the dry-run runner. The live API adapter
(LiveFieldyClient) is intentionally unimplemented and only asserted to stay gated.
"""

from __future__ import annotations

import pytest

from importer.fieldy import (
    DEFAULT_COLLECTION,
    FakeFieldyClient,
    FieldyAPIError,
    FieldyConversation,
    LiveFieldyClient,
    build_body,
    conversation_to_note,
    fieldy_tags,
    load_cursor,
    plan_conversations,
    run,
    save_cursor,
)
from importer.mem_client import DryRunMemClient


def _conv(cid: str, started_at: str, **kw) -> FieldyConversation:
    return FieldyConversation(
        id=cid,
        title=kw.get("title", f"Call {cid}"),
        started_at=started_at,
        transcript=kw.get("transcript", "hello there, this is a test transcript"),
        summary=kw.get("summary"),
        participants=kw.get("participants", []),
        topics=kw.get("topics", []),
        url=kw.get("url"),
        conv_type=kw.get("conv_type", "FULL"),
    )


def test_fieldy_tags_carry_source_and_type():
    tags = fieldy_tags(_conv("a", "2026-06-20T10:00:00Z", topics=["Product Roadmap"]))
    assert "source/fieldy" in tags
    assert "type/conversation" in tags
    assert "status/active" in tags
    assert "domain/product-roadmap" in tags          # topic slugged into domain ns
    assert len(tags) == len(set(tags))               # no dupes


def test_fieldy_tags_use_ontology_lifecycle_and_type():
    # multi-party named call -> classified as a MEETING, tagged para/resource
    conv = _conv("m", "2026-06-20T10:00:00Z",
                 participants=["Alex", "Dana"])
    tags = fieldy_tags(conv)
    assert "type/meeting" in tags
    assert "para/resource" in tags
    assert "source/fieldy" in tags


def test_conversation_note_records_node_type_in_frontmatter():
    note = conversation_to_note(_conv("a", "2026-06-20T10:00:00Z"))
    assert note.frontmatter["node_type"] == "conversation"


def test_build_body_puts_summary_before_transcript():
    conv = _conv("a", "2026-06-20T10:00:00Z", summary="short recap",
                 transcript="the full transcript", participants=["Alex", "Client"],
                 url="https://fieldy.ai/c/a")
    body = build_body(conv)
    assert body.index("## Summary") < body.index("## Transcript")
    assert "short recap" in body and "the full transcript" in body
    assert "Alex, Client" in body
    assert "[Open in Fieldy](https://fieldy.ai/c/a)" in body


def test_build_body_without_summary_still_has_transcript():
    body = build_body(_conv("a", "2026-06-20T10:00:00Z"))
    assert "## Summary" not in body
    assert "## Transcript" in body


def test_conversation_to_note_shape():
    note = conversation_to_note(_conv("xyz", "2026-06-20T10:00:00Z", title="Sync"))
    assert note.title == "Sync"
    assert note.rel_path == "fieldy/xyz.md"
    assert note.target_collection == DEFAULT_COLLECTION
    assert note.disposition == "migrate"
    assert note.frontmatter["fieldy_id"] == "xyz"
    assert "source:fieldy" in note.flags


def test_conversation_to_note_falls_back_to_dated_title():
    note = conversation_to_note(_conv("a", "2026-06-20T10:00:00Z", title="   "))
    assert note.title == "Fieldy conversation 2026-06-20T10:00:00Z"


def test_fake_client_filters_by_since():
    client = FakeFieldyClient([
        _conv("old", "2026-06-19T09:00:00Z"),
        _conv("new", "2026-06-20T09:00:00Z"),
    ])
    got = [c.id for c in client.iter_conversations(since="2026-06-20T00:00:00Z")]
    assert got == ["new"]


def test_plan_dedups_known_ids():
    convs = [_conv("a", "2026-06-20T10:00:00Z"), _conv("b", "2026-06-20T11:00:00Z")]
    plan = plan_conversations(convs, known_ids={"a"})
    titles = [pn.note.rel_path for pn in plan.planned]
    assert titles == ["fieldy/b.md"]


def test_plan_skip_brief_filters_brief_conversations():
    convs = [
        _conv("a", "2026-06-20T10:00:00Z", conv_type="FULL"),
        _conv("b", "2026-06-20T11:00:00Z", conv_type="BRIEF"),
    ]
    plan = plan_conversations(convs, skip_brief=True)
    assert [pn.note.rel_path for pn in plan.planned] == ["fieldy/a.md"]
    assert plan.pruned_thin == ["b"]


def test_plan_min_chars_filters_short_transcripts():
    convs = [
        _conv("long", "2026-06-20T10:00:00Z", transcript="x" * 300),
        _conv("short", "2026-06-20T11:00:00Z", transcript="hi"),
    ]
    plan = plan_conversations(convs, min_chars=100)
    assert [pn.note.rel_path for pn in plan.planned] == ["fieldy/long.md"]
    assert plan.pruned_thin == ["short"]


def test_plan_no_filter_keeps_everything():
    convs = [_conv("a", "2026-06-20T10:00:00Z", conv_type="BRIEF", transcript="hi")]
    plan = plan_conversations(convs)
    assert plan.planned_count == 1 and plan.pruned_thin == []


class _FakeWithTranscripts(FakeFieldyClient):
    def transcript_text(self, start, end=None, max_lines=5000):
        return f"Alex: spoken text for {start}"


def test_run_enriches_transcripts_for_non_brief_only():
    client = _FakeWithTranscripts([
        _conv("a", "2026-06-20T10:00:00Z", transcript="", conv_type="FULL"),
        _conv("b", "2026-06-20T11:00:00Z", transcript="", conv_type="BRIEF"),
    ])
    plan, _ = run(client, DryRunMemClient(), enrich=True, skip_brief=False)
    bodies = {pn.note.rel_path: pn.note.body for pn in plan.planned}
    # FULL gets enriched; BRIEF is skipped (left empty)
    assert "spoken text for 2026-06-20T10:00:00Z" in bodies["fieldy/a.md"]
    assert "spoken text" not in bodies["fieldy/b.md"]


def test_run_enrich_off_leaves_transcript_untouched():
    client = _FakeWithTranscripts([_conv("a", "2026-06-20T10:00:00Z",
                                          transcript="orig", conv_type="FULL")])
    plan, _ = run(client, DryRunMemClient(), enrich=False)
    assert "orig" in plan.planned[0].note.body


class _FlakyPullClient(FakeFieldyClient):
    """Yields one conversation, then dies mid-pull (Fieldy 401 window)."""

    def iter_conversations(self, since=None):
        yield self.conversations[0]
        raise FieldyAPIError("GET /conversations -> 401 (window closed)")


class _FlakyTranscriptClient(FakeFieldyClient):
    """Transcript fetch fails for one specific conversation id."""

    def __init__(self, convs, fail_start):
        super().__init__(convs)
        self.fail_start = fail_start

    def transcript_text(self, start, end=None, max_lines=5000):
        if start == self.fail_start:
            raise FieldyAPIError("GET /transcriptions -> 401 (window closed)")
        return f"Alex: text for {start}"


def test_run_keeps_partial_pull_on_conversation_error():
    convs = [_conv("a", "2026-06-20T10:00:00Z"), _conv("b", "2026-06-20T11:00:00Z")]
    plan, results = run(_FlakyPullClient(convs), DryRunMemClient(), enrich=False)
    # got conversation 'a' before the window closed; 'b' resumes next run
    assert [pn.note.frontmatter["fieldy_id"] for pn in plan.planned] == ["a"]
    assert results["total"] == 1


def test_run_defers_conversation_whose_transcript_fetch_fails():
    # The DEFERRED conversation is deliberately EARLIER than the success:
    # the watermark must NOT advance past it (that was a data-loss bug —
    # the next run's `since` would exclude it forever).
    convs = [
        _conv("bad", "2026-06-20T10:00:00Z", transcript=""),
        _conv("ok", "2026-06-20T11:00:00Z", transcript=""),
    ]
    client = _FlakyTranscriptClient(convs, fail_start="2026-06-20T10:00:00Z")
    plan, results = run(client, DryRunMemClient(), enrich=True)
    ids = [pn.note.frontmatter["fieldy_id"] for pn in plan.planned]
    # 'bad' is NOT planned (and NOT marked imported) -> retried next run
    assert ids == ["ok"]
    assert results["deferred"] == 1
    # frontier stops BEFORE the deferred conversation: no safe watermark yet
    assert results["safe_last_seen"] is None


def test_watermark_advances_only_past_resolved_conversations():
    # deferred conv is LATEST -> frontier advances through the successes
    convs = [
        _conv("a", "2026-06-20T10:00:00Z", transcript=""),
        _conv("bad", "2026-06-20T11:00:00Z", transcript=""),
    ]
    client = _FlakyTranscriptClient(convs, fail_start="2026-06-20T11:00:00Z")
    _, results = run(client, DryRunMemClient(), enrich=True)
    assert results["safe_last_seen"] == "2026-06-20T10:00:00Z"


def test_watermark_counts_pruned_brief_as_resolved():
    # BRIEF conversations are intentionally dropped -> they must not hold
    # the watermark back (we never want to re-pull them).
    convs = [
        _conv("noise", "2026-06-20T10:00:00Z", conv_type="BRIEF"),
        _conv("keep", "2026-06-20T11:00:00Z"),
    ]
    _, results = run(FakeFieldyClient(convs), DryRunMemClient(),
                     enrich=False, skip_brief=True)
    assert results["safe_last_seen"] == "2026-06-20T11:00:00Z"


class _FailingMemClient(DryRunMemClient):
    """create_note fails for one specific title."""

    def __init__(self, fail_title):
        super().__init__()
        self.fail_title = fail_title

    def create_note(self, title, body, collection, tags):
        res = super().create_note(title, body, collection, tags)
        if title == self.fail_title:
            from importer.mem_client import MemResult
            return MemResult(ok=False, detail="simulated 500")
        return res


def test_watermark_held_back_by_failed_mem_write():
    convs = [
        _conv("x", "2026-06-20T10:00:00Z", title="Fails"),
        _conv("y", "2026-06-20T11:00:00Z", title="Works"),
    ]
    done: list[str] = []
    _, results = run(FakeFieldyClient(convs), _FailingMemClient("Fails"),
                     enrich=False,
                     on_note_done=lambda pn: done.append(
                         pn.note.frontmatter["fieldy_id"]))
    assert results["failed"] == 1
    assert done == ["y"]                      # callback fires only on success
    assert results["safe_last_seen"] is None  # frontier stuck before 'x'


def test_save_cursor_is_atomic_and_leaves_no_tmp(tmp_path):
    p = tmp_path / "cursor.json"
    save_cursor(p, "2026-06-20T10:00:00Z", ["a", "b"])
    save_cursor(p, "2026-06-21T10:00:00Z", ["a", "b", "c"])  # overwrite path
    data = load_cursor(p)
    assert data["last_seen"] == "2026-06-21T10:00:00Z"
    assert data["imported_ids"] == ["a", "b", "c"]
    assert not p.with_suffix(p.suffix + ".tmp").exists()


def test_run_on_note_done_fires_per_successful_write():
    convs = [_conv("a", "2026-06-20T10:00:00Z"), _conv("b", "2026-06-20T11:00:00Z")]
    done: list[str] = []
    run(FakeFieldyClient(convs), DryRunMemClient(), enrich=False,
        on_note_done=lambda pn: done.append(pn.note.frontmatter["fieldy_id"]))
    assert done == ["a", "b"]


def test_run_dry_run_writes_nothing_but_plans():
    client = FakeFieldyClient([
        _conv("a", "2026-06-20T10:00:00Z", summary="s", topics=["AI"]),
        _conv("b", "2026-06-20T11:00:00Z"),
    ])
    mem = DryRunMemClient()
    plan, results = run(client, mem)
    assert plan.planned_count == 2
    assert results["created"] == 2          # DryRun records intents, no real I/O
    assert results["updated"] == 0
    assert len(mem.created) == 2            # captured, not written anywhere


def test_run_limit_caps_planned():
    client = FakeFieldyClient([_conv(str(i), f"2026-06-20T{i:02d}:00:00Z")
                               for i in range(5)])
    plan, _ = run(client, DryRunMemClient(), limit=2)
    assert plan.planned_count == 2


def test_cursor_roundtrip(tmp_path):
    p = tmp_path / "cursor.json"
    assert load_cursor(p) == {"last_seen": None, "imported_ids": []}
    save_cursor(p, "2026-06-20T12:00:00Z", ["b", "a", "a"])
    loaded = load_cursor(p)
    assert loaded["last_seen"] == "2026-06-20T12:00:00Z"
    assert loaded["imported_ids"] == ["a", "b"]      # deduped + sorted


def test_live_client_requires_key(monkeypatch):
    monkeypatch.delenv("FIELDY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FIELDY_API_KEY"):
        LiveFieldyClient()


def test_live_client_maps_raw_conversation():
    raw = {
        "id": "c_123",
        "title": "Strategy sync",
        "summary": "Discussed roadmap",
        "content": "Full transcript text here",
        "startTime": "2026-06-20T10:00:00Z",
        "endTime": "2026-06-20T10:30:00Z",
        "type": "FULL",
        "keywords": ["Roadmap", "Q3"],
        "speakers": ["Alex", "Client"],
    }
    conv = LiveFieldyClient._to_conversation(raw)
    assert conv.id == "c_123"
    assert conv.title == "Strategy sync"
    assert conv.started_at == "2026-06-20T10:00:00Z"
    assert conv.transcript == "Full transcript text here"
    assert conv.summary == "Discussed roadmap"
    assert conv.participants == ["Alex", "Client"]
    assert conv.topics == ["Roadmap", "Q3"]
    assert conv.conv_type == "FULL"
    assert conv.ended_at == "2026-06-20T10:30:00Z"


def test_live_client_maps_null_fields_safely():
    raw = {"id": "c_x", "title": None, "summary": None, "content": None,
           "startTime": "2026-06-20T10:00:00Z"}
    conv = LiveFieldyClient._to_conversation(raw)
    assert conv.title == "" and conv.transcript == "" and conv.summary is None
    assert conv.participants == [] and conv.topics == []
    assert conv.ended_at == ""
    # falls back to a dated title when transformed into a Note
    assert conversation_to_note(conv).title.startswith("Fieldy conversation")
