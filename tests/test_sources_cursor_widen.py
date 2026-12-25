"""SAN-63 H1: a widened pull (backfill, or an earlier --since) must not hide pending records.

These tests drive the real commands (`importer.sources.__main__.main` and
`importer.fieldy.main`) with --commit and a fake writer in place of
LiveMemClient. Everything is synthetic and offline: a staged manifest in a temp
dir, a temp registry and cursor dir, no network, no real account.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import importer.fieldy as fieldy_mod
import importer.mem_client as mem_client_mod
import importer.sources.registry as registry_mod
from importer.fieldy import FakeFieldyClient, FieldyConversation
from importer.mem_client import DryRunMemClient, MemResult
from importer.sources.__main__ import main as sources_main
from importer.sources.cursor import load_cursor, save_cursor

try:  # absent before the SAN-63 H1 fix; the other tests still run there
    from importer.sources.cursor import resume_floor
except ImportError:  # pragma: no cover
    resume_floor = None
from importer.sources.registry import RegistrySource, upsert_source

T0, T1, T2, T3 = (f"2026-01-01T00:00:0{i}Z" for i in range(4))


class _Writer(DryRunMemClient):
    """Fake Mem writer: records each successful create by title, fails some."""

    def __init__(self, fail_titles: set[str], log: list[str]) -> None:
        super().__init__()
        self.fail_titles = fail_titles
        self.log = log

    def create_note(self, title, body, collection, tags):
        if title in self.fail_titles:
            return MemResult(ok=False, detail="synthetic failure")
        res = super().create_note(title, body, collection, tags)
        if res.ok:
            self.log.append(title)
        return res


class _Env:
    """A synthetic gdrive source: a,b at T1, c at T2, old at T3; saved cursor T3 + ['old']."""

    def __init__(self, tmp_path: Path) -> None:
        self.staging = tmp_path / "staging"
        self.staging.mkdir()
        files = [("a", T1), ("b", T1), ("c", T2), ("old", T3)]
        manifest = {"files": [{"id": i, "name": f"Doc {i}", "modified_time": t,
                               "text": f"synthetic body text for document {i}"} for i, t in files]}
        (self.staging / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.registry = tmp_path / "sources.json"
        upsert_source(RegistrySource(id="gd", type="gdrive", params={"staging": str(self.staging)}),
                      self.registry)
        self.cursor_dir = tmp_path / "cursors"
        self.cursor = self.cursor_dir / "gd.json"
        self.cursor_dir.mkdir()
        save_cursor(self.cursor, T3, {"old"})

    def run(self, extra: list[str], fail: set[str] = frozenset()) -> list[str]:
        """One real `run gd --commit` with a fresh fake writer; returns the ids written."""
        written: list[str] = []
        old_dir, old_live = registry_mod.CURSOR_DIR, mem_client_mod.LiveMemClient
        registry_mod.CURSOR_DIR = self.cursor_dir
        mem_client_mod.LiveMemClient = lambda: _Writer({f"Doc {i}" for i in fail}, written)
        try:
            rc = sources_main(["--registry", str(self.registry), "run", "gd", "--commit", *extra])
        finally:
            registry_mod.CURSOR_DIR, mem_client_mod.LiveMemClient = old_dir, old_live
        assert rc == 0
        return [t.removeprefix("Doc ") for t in written]

    def mark(self):
        return load_cursor(self.cursor).get("last_seen")


def _settle(env: _Env, first: list[str], retries: list[list[str]], replay: list[str]) -> None:
    """Every pending id (a, b, c) is written exactly once across the run and its retries."""
    counts = Counter(first + [i for r in retries for i in r] + replay)
    assert counts == Counter({"a": 1, "b": 1, "c": 1}), counts
    assert retries[-1] == [] and replay == []
    assert env.mark() == T3
    assert set(load_cursor(env.cursor)["imported_ids"]) == {"a", "b", "c", "old"}


def test_resume_floor_values():
    assert resume_floor is not None, 'resume_floor missing'
    assert resume_floor(None, T1) is None
    assert resume_floor(T3, None) is None
    assert resume_floor(T3, T1) == T1
    assert resume_floor(T1, T3) == T1
    assert resume_floor(T2, T2) == T2


def test_backfill_with_limit_keeps_pending_records(tmp_path):
    env = _Env(tmp_path)
    first = env.run(["--backfill", "--limit", "1"])
    assert first == ["a"]
    assert env.mark() is None  # not T3: b and c are still pending
    r1, r2 = env.run([]), env.run([])
    assert sorted(r1) == ["b", "c"]
    _settle(env, first, [r1, r2], env.run(["--backfill"]))


def test_earlier_since_with_limit_keeps_pending_records(tmp_path):
    env = _Env(tmp_path)
    first = env.run(["--since", T0, "--limit", "1"])
    assert first == ["a"]
    assert env.mark() == T0
    r1, r2 = env.run([]), env.run([])
    assert sorted(r1) == ["b", "c"]
    _settle(env, first, [r1, r2], env.run(["--backfill"]))


def test_backfill_with_failed_write_retries_it(tmp_path):
    env = _Env(tmp_path)
    first = env.run(["--backfill"], fail={"b"})
    assert sorted(first) == ["a", "c"]
    assert env.mark() is None
    r1, r2 = env.run([]), env.run([])
    assert r1 == ["b"]
    _settle(env, first, [r1, r2], env.run(["--backfill"]))


def test_earlier_since_with_failed_write_retries_it(tmp_path):
    env = _Env(tmp_path)
    first = env.run(["--since", T0], fail={"b"})
    assert sorted(first) == ["a", "c"]
    assert env.mark() == T0
    r1, r2 = env.run([]), env.run([])
    assert r1 == ["b"]
    _settle(env, first, [r1, r2], env.run(["--backfill"]))


def test_complete_backfill_restores_the_watermark(tmp_path):
    env = _Env(tmp_path)
    first = env.run(["--backfill"])
    assert sorted(first) == ["a", "b", "c"]
    assert env.mark() == T3
    assert env.run([]) == []


def test_ordinary_run_behaviour_unchanged(tmp_path):
    env = _Env(tmp_path)
    save_cursor(env.cursor, T0, set())
    first = env.run([], fail={"b"})
    assert sorted(first) == ["a", "c", "old"]
    assert env.mark() == T0  # ordinary run: the floor is the saved watermark, as before
    r1 = env.run([])
    assert r1 == ["b"] and env.mark() == T3
    assert env.run([]) == []


def test_later_since_never_moves_the_watermark_without_proof(tmp_path):
    env = _Env(tmp_path)
    save_cursor(env.cursor, T1, {"a", "b"})
    first = env.run(["--since", T2], fail={"old"})
    assert first == []
    assert env.mark() == T1  # the earlier of saved T1 and start T2, as before the change
    assert sorted(env.run([])) == ["c", "old"]


class _FakeLive(FakeFieldyClient):
    def whoami(self) -> str:
        return "synthetic"


def _fieldy_run(tmp_path, convs, extra, fail=frozenset()):
    written: list[str] = []
    old_client, old_live = fieldy_mod.LiveFieldyClient, mem_client_mod.LiveMemClient
    fieldy_mod.LiveFieldyClient = lambda: _FakeLive(convs)
    mem_client_mod.LiveMemClient = lambda: _Writer(set(fail), written)
    try:
        rc = fieldy_mod.main(["--cursor", str(tmp_path / "fieldy.json"), "--commit",
                              "--no-transcripts", *extra])
    finally:
        fieldy_mod.LiveFieldyClient, mem_client_mod.LiveMemClient = old_client, old_live
    assert rc == 0
    return written


def _conv(cid: str, started_at: str) -> FieldyConversation:
    return FieldyConversation(id=cid, title=f"Call {cid}", started_at=started_at,
                              transcript="", summary="synthetic summary for a test call",
                              participants=[], topics=[], url=None, conv_type="FULL")


def test_fieldy_earlier_since_with_limit_keeps_pending(tmp_path):
    convs = [_conv("a", T1), _conv("b", T1), _conv("c", T2), _conv("old", T3)]
    save_cursor(tmp_path / "fieldy.json", T3, {"old"})
    first = _fieldy_run(tmp_path, convs, ["--since", T0, "--limit", "1"])
    assert len(first) == 1
    assert load_cursor(tmp_path / "fieldy.json")["last_seen"] == T0
    r1 = _fieldy_run(tmp_path, convs, [])
    r2 = _fieldy_run(tmp_path, convs, [])
    assert len(r1) == 2 and r2 == []
    assert Counter(first + r1) == Counter({t: 1 for t in set(first + r1)}) and len(set(first + r1)) == 3
    assert load_cursor(tmp_path / "fieldy.json")["last_seen"] == T3
