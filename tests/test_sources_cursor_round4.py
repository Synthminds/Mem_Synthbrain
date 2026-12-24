"""SAN-63 round 4: every Drive row's time is checked, and the parser takes only valid text.

H2: a Drive row with an id but a missing, empty, null, false or zero time fails
the whole pull (exit 4, cursor unchanged) instead of being dropped, so a later
row cannot move the watermark past it; once corrected, to an earlier or a tied
instant, ordinary retries write each id once. M4: the date, separator, clock,
fraction and offset are validated together before normalizing, so hour 24
with a nonzero fraction and a separator other than T are refused as rows
(exit 4) and as bounds (exit 2, before any request). Everything is synthetic
and offline.
"""

from __future__ import annotations

import json
from pathlib import Path

from importer.sources.cursor import parse_instant, save_cursor
from tests.test_sources_cursor_instants import ENTRIES, _conv, _Fieldy, _once
from tests.test_sources_cursor_round3 import _Drive, _LiveFake, _raw, _sec

_ABSENT = object()
MISSING = (_ABSENT, "", None, False, 0)
MALFORMED = ("2026-01-01T24:00:00.123Z", "2026-01-01X00:00:03Z")


class _RawDrive(_Drive):
    """_Drive whose rows may leave out modified_time or give it any JSON value."""

    def stage_raw(self, rows: list[tuple[str, object]]) -> None:
        files = []
        for i, t in rows:
            row = {"id": i, "name": f"Doc {i}", "text": f"synthetic body text for document {i}"}
            if t is not _ABSENT:
                row["modified_time"] = t
            files.append(row)
        (self.staging / "manifest.json").write_text(json.dumps({"files": files}),
                                                    encoding="utf-8")


def test_drive_row_without_a_time_fails_the_pull_until_corrected(tmp_path):
    n = 0
    for missing in MISSING:
        for limit in ([], ["--limit", "1"]):
            for fixed in (_sec(2), _sec(3)):  # earlier than good, then tied with it
                n += 1
                env = _RawDrive(tmp_path / f"case{n}", [("a", _sec(1))])
                save_cursor(env.cursor, _sec(1), {"a"})
                env.stage_raw([("a", _sec(1)), ("gap", missing), ("good", _sec(3))])
                before = env.cursor.read_bytes()
                assert env.run(limit, want_rc=4) == [], (missing, limit)
                assert env.cursor.read_bytes() == before, (missing, limit)
                env.stage_raw([("a", _sec(1)), ("gap", fixed), ("good", _sec(3))])
                runs = [env.run(limit) for _ in range(3)]
                assert sorted(_once(*runs)) == ["gap", "good"], (missing, limit, fixed, runs)
                assert runs[-1] == [] and env.mark() == _sec(3)
    assert n == 20


def test_parser_refuses_a_malformed_clock_or_separator():
    for bad in (*MALFORMED, "2026-01-01T24:00:01Z", "2026-01-01T24:01:00Z",
                "2026-01-01T24:00:00.0000000001Z", "2026-01-01/00:00:03Z",
                "2026-01-01T00:00:60Z", "2026-W01-4", "2026-01-01T00:00:00+24:00"):
        try:
            parse_instant(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    # ISO 8601 end of day stays the next midnight, with or without zero digits.
    nxt = parse_instant("2026-01-02T00:00:00Z")
    assert parse_instant("2026-01-01T24:00:00Z") == nxt
    assert parse_instant("2026-01-01T24:00:00.000Z") == nxt
    for same in ("2026-01-01t00:00:03z", "2026-01-01 00:00:03", "20260101T000003Z",
                 "2026-01-01T01:00:03+01:00", "2026-01-01T01:00:03+0100"):
        assert parse_instant(same) == parse_instant(_sec(3)), same


def test_malformed_row_time_fails_drive_and_fieldy_pulls(tmp_path):
    for k, bad in enumerate(MALFORMED):
        env = _Drive(tmp_path / f"drive{k}", [("a", _sec(1)), ("bad", bad), ("good", _sec(3))])
        save_cursor(env.cursor, _sec(1), {"a"})
        before = env.cursor.read_bytes()
        assert env.run([], want_rc=4) == [] and env.cursor.read_bytes() == before, bad
        for entry in ENTRIES:
            fy = _Fieldy(tmp_path / f"{entry}{k}", entry, [])
            fy.save(_sec(1), {"old"})
            before = fy.cursor.read_bytes()
            fy.fake = _LiveFake([[_raw("g", _sec(2))], [_raw("bad", bad)]])
            assert fy.run([], want_rc=4) == [] and fy.cursor.read_bytes() == before, (entry, bad)


def test_malformed_bound_is_refused_before_any_request(tmp_path):
    for k, bad in enumerate(MALFORMED):
        for where in ("since", "mark"):
            env = _Drive(tmp_path / f"drive-{where}{k}", [("a", _sec(1)), ("new", _sec(4))])
            save_cursor(env.cursor, bad if where == "mark" else _sec(1), {"a"})
            before = env.cursor.read_bytes()
            extra = ["--since", bad] if where == "since" else []
            assert env.run(extra, want_rc=2) == [] and env.cursor.read_bytes() == before, (where, bad)
        for entry in ENTRIES:
            convs = [_conv("a", _sec(1)), _conv("new", _sec(4))]
            for where, extra in (("since", ["--since", bad]), ("mark", []),
                                 ("mark-override", ["--since", _sec(0), "--limit", "1"])):
                fy = _Fieldy(tmp_path / f"{entry}-{where}{k}", entry, convs)
                fy.save(_sec(1) if where == "since" else bad, {"a"})
                before = fy.cursor.read_bytes()
                assert fy.run(extra, want_rc=2) == [], (entry, where, bad)
                assert fy.cursor.read_bytes() == before and fy.fake.starts == [], (entry, where)
