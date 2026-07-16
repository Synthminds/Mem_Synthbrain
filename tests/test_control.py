"""Tests for the Command Center control server (allowlist, status, runs)."""

from __future__ import annotations

import json
import sys

import pytest

from importer.control import (
    ACTIONS,
    COMMIT_ACTIONS,
    RunManager,
    build_status,
    source_run_argv,
)


def test_actions_are_fixed_argv_vectors():
    # Every action is a python -m invocation of this package — no shell, no
    # user input in the vector.
    for name, argv in ACTIONS.items():
        assert argv[0] == sys.executable, name
        assert argv[1] == "-m", name
        assert argv[2].startswith("importer."), name


def test_replay_is_the_only_commit_action():
    assert COMMIT_ACTIONS == {"replay"}
    assert "--replay" in ACTIONS["replay"]
    # and nothing else carries a live-write flag
    for name, argv in ACTIONS.items():
        if name not in COMMIT_ACTIONS:
            assert "--replay" not in argv and "--commit" not in argv, name


def _registry(tmp_path):
    reg = tmp_path / "sources.json"
    reg.write_text(json.dumps({
        "version": 1,
        "sources": [{"id": "fieldy", "type": "fieldy", "mode": "live",
                     "cadence": "daily"}],
    }), encoding="utf-8")
    return reg


def test_source_run_argv_validates_id_against_registry(tmp_path):
    reg = _registry(tmp_path)
    argv = source_run_argv("fieldy", "dry", reg)
    assert argv[-2:] == ["run", "fieldy"]
    with pytest.raises(ValueError):
        source_run_argv("evil; rm -rf /", "dry", reg)
    with pytest.raises(ValueError):
        source_run_argv("unknown", "dry", reg)


def test_source_run_argv_modes(tmp_path):
    reg = _registry(tmp_path)
    assert source_run_argv("fieldy", "backfill", reg)[-1] == "--backfill"
    assert source_run_argv("fieldy", "commit", reg)[-1] == "--commit"
    with pytest.raises(ValueError):
        source_run_argv("fieldy", "yolo", reg)


def test_build_status_reads_ledger_plan_and_registry(tmp_path):
    (tmp_path / ".mem-replay-ledger.json").write_text(
        json.dumps({"a": "1", "b": "2"}), encoding="utf-8")
    (tmp_path / "mem-ops-full.json").write_text(json.dumps({
        "version": 1,
        "ops": [{"collection": "X"}, {"collection": "X"}, {"collection": "Y"}],
    }), encoding="utf-8")
    _registry(tmp_path)
    s = build_status(tmp_path)
    assert s["ledger_done"] == 2
    assert s["plan_total"] == 3
    assert s["collections"] == {"X": 2, "Y": 1}
    assert [src["id"] for src in s["sources"]] == ["fieldy"]
    assert isinstance(s["mem_key_present"], bool)


def test_build_status_survives_missing_files(tmp_path):
    s = build_status(tmp_path)
    assert s["ledger_done"] == 0
    assert s["plan_total"] is None
    assert s["sources"] == []


def test_run_manager_tracks_output_and_exit():
    mgr = RunManager(cwd=__import__("pathlib").Path("."))
    run = mgr.start([sys.executable, "-c", "print('hello'); print('world')"])
    # wait for completion (bounded)
    import time
    for _ in range(100):
        if run.returncode is not None:
            break
        time.sleep(0.05)
    assert run.returncode == 0
    assert run.tail() == ["hello", "world"]
