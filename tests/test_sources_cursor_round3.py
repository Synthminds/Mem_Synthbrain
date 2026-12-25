"""SAN-63 round 3: exact instants, and no run that saves a bound it will reject.

H1: fractions beyond six digits must stay distinct, and equal instants with
trailing zeros must stay equal, when bounds are compared, rows filtered and
groups formed. M1: a row with an invalid time fails the whole pull and leaves
the cursor as it was. M2: a refused Fieldy identity check exits 4 with the
cursor unchanged. M3: every bound a run uses is checked, and an empty --since
is refused. L1: an instant outside the UTC range exits 2. The fakes keep time
with the independent clock in `test_sources_cursor_instants._instant`.
Everything is synthetic and offline.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import importer.fieldy as fieldy_mod
import importer.mem_client as mem_client_mod
import importer.sources.registry as registry_mod
from importer.fieldy import FieldyAPIError
from importer.sources.__main__ import main as sources_main
from importer.sources.cursor import load_cursor, parse_instant, save_cursor
from importer.sources.registry import RegistrySource, upsert_source
from tests.test_sources_cursor_instants import (
    DAY,
    ENTRIES,
    _conv,
    _Fieldy,
    _instant,
    _once,
    _Writer,
)


def _at(frac: str) -> str:
    return f"{DAY}.{frac}Z"


def _sec(n: int) -> str:
    return f"2026-01-01T00:00:0{n}Z"


OUT_OF_RANGE = ("0001-01-01T00:00:00+01:00", "9999-12-31T23:00:00-05:00")


def test_parse_instant_agrees_with_an_independent_clock():
    stamps = [_at("123456100"), _at("123456900"), _at("1234569"), _at("123457"),
              _at("123457000"), _at("5"), _at("500000000"), _at("4999999999"),
              DAY + "Z", "2026-01-01T01:00:00.5+01:00", "2025-12-31T19:00:00.123456900-05:00",
              _at("1234567890123456781"), _at("1234567890123456782")]  # round 4 L2
    for a, b in combinations(stamps, 2):
        want = (_instant(a) > _instant(b)) - (_instant(a) < _instant(b))
        got = (parse_instant(a) > parse_instant(b)) - (parse_instant(a) < parse_instant(b))
        assert got == want, (a, b, got, want)
    assert parse_instant(_at("123456100")) != parse_instant(_at("123456900"))
    assert parse_instant(_at("5")) == parse_instant(_at("500000000"))
    for bad in (*OUT_OF_RANGE, "2026-01-01T00:00:00+01:00:00.5", "2026-01-01.5",
                "2026-01-01T12:30.5", "2026-01-01T00:00:00.1.2Z"):
        try:
            parse_instant(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


class _Drive:
    """A synthetic gdrive source run through `importer.sources run gd --commit`."""

    def __init__(self, tmp_path: Path, rows: list[tuple[str, str]]) -> None:
        self.staging = tmp_path / "staging"
        self.staging.mkdir(parents=True)
        self.registry = tmp_path / "sources.json"
        upsert_source(RegistrySource(id="gd", type="gdrive",
                                     params={"staging": str(self.staging)}), self.registry)
        self.cursor_dir = tmp_path / "cursors"
        self.cursor_dir.mkdir()
        self.cursor = self.cursor_dir / "gd.json"
        self.stage(rows)

    def stage(self, rows: list[tuple[str, str]]) -> None:
        files = [{"id": i, "name": f"Doc {i}", "modified_time": t,
                  "text": f"synthetic body text for document {i}"} for i, t in rows]
        (self.staging / "manifest.json").write_text(json.dumps({"files": files}),
                                                    encoding="utf-8")

    def run(self, extra: list[str] = (), want_rc: int = 0) -> list[str]:
        written: list[str] = []
        saved = registry_mod.CURSOR_DIR, mem_client_mod.LiveMemClient
        registry_mod.CURSOR_DIR = self.cursor_dir
        mem_client_mod.LiveMemClient = lambda: _Writer(written)
        try:
            rc = sources_main(["--registry", str(self.registry), "run", "gd", "--commit", *extra])
        finally:
            registry_mod.CURSOR_DIR, mem_client_mod.LiveMemClient = saved
        assert rc == want_rc, (extra, rc)
        return [t.removeprefix("Doc ") for t in written]

    def mark(self):
        return load_cursor(self.cursor)["last_seen"]


def test_drive_keeps_fractions_beyond_six_digits(tmp_path):
    env = _Drive(tmp_path, [("old", _at("123456100"))])
    assert env.run() == ["old"] and env.mark() == _at("123456100")
    env.stage([("old", _at("123456100")), ("n1", _at("123456900")), ("n2", _at("123456900")),
               ("n3", _at("123457000"))])
    first, again = env.run(), env.run()
    assert sorted(first) == ["n1", "n2", "n3"] and again == []
    assert env.mark() == _at("123457000")


def test_fieldy_keeps_fractions_beyond_six_digits_and_equal_trailing_zeros(tmp_path):
    for entry in ENTRIES:
        # a and b are one instant spelled two ways; c is later by 300 ns.
        convs = [_conv("a", _at("1234562")), _conv("b", _at("123456200")),
                 _conv("c", _at("123456500")), _conv("old", _at("123456900"))]
        env = _Fieldy(tmp_path / entry, entry, convs)
        env.save(_at("123456900"), {"old"})
        first = env.run(["--since", _at("1234561"), "--limit", "1"])
        assert len(first) == 1 and first[0] in ("a", "b")
        assert env.mark() == _at("1234561")
        r1, r2 = env.run([]), env.run([])
        assert set(_once(first, r1)) == {"a", "b", "c"} and r2 == []
        assert env.mark() == _at("123456900")


def test_drive_invalid_row_fails_the_pull_until_corrected(tmp_path):
    for limit in ([], ["--limit", "1"]):
        env = _Drive(tmp_path / f"lim{len(limit)}", [("a", _sec(1)), ("bad", "2026-02-30T00:00:00Z"),
                                                      ("m", "2026-03-01T00:00:00Z")])
        save_cursor(env.cursor, _sec(1), {"a"})
        before = env.cursor.read_bytes()
        assert env.run(limit, want_rc=4) == []
        assert env.cursor.read_bytes() == before
        env.stage([("a", _sec(1)), ("bad", "2026-02-28T00:00:00Z"), ("m", "2026-03-01T00:00:00Z")])
        runs = [env.run(limit) for _ in range(3)]
        assert sorted(_once(*runs)) == ["bad", "m"] and runs[-1] == []
        if limit:
            assert runs[0] == ["bad"]  # the corrected, earlier row comes first
        assert env.mark() == "2026-03-01T00:00:00Z"


class _LiveFake(fieldy_mod.LiveFieldyClient):
    """The real Fieldy client generator over invented responses (no network)."""

    def __init__(self, pages: list[list[dict]], refuse: set[str] = frozenset()) -> None:
        super().__init__(api_key="synthetic", min_interval=0)
        self.pages, self.refuse, self.calls = pages, set(refuse), []
        self.starts: list[str] = []

    def _get(self, path, params):
        self.calls.append(path)
        if path in self.refuse:
            raise FieldyAPIError(f"synthetic refusal of {path}")
        if path == "/user/me":
            return {"email": "synthetic@example.invalid"}
        assert path == "/conversations", path
        page = int(params.get("cursor") or 0)
        nxt = str(page + 1) if page + 1 < len(self.pages) else None
        return {"items": self.pages[page], "nextCursor": nxt}


def _raw(cid: str, start: str) -> dict:
    return {"id": cid, "title": f"Call {cid}", "startTime": start, "type": "FULL",
            "summary": "synthetic summary for a test call", "endTime": ""}


def test_fieldy_invalid_start_time_fails_the_pull_until_corrected(tmp_path):
    for entry in ENTRIES:
        env = _Fieldy(tmp_path / entry, entry, [])
        env.save(_sec(1), {"old"})
        before = env.cursor.read_bytes()
        env.fake = _LiveFake([[_raw("g", _sec(2))], [_raw("bad", "2026-02-30T00:00:00Z")]])
        assert env.run([], want_rc=4) == []  # g arrived first and is not written either
        assert env.cursor.read_bytes() == before
        env.fake = _LiveFake([[_raw("g", _sec(2))], [_raw("bad", _sec(3))]])
        assert sorted(env.run([])) == ["bad", "g"] and env.mark() == _sec(3)


def test_fieldy_refused_identity_or_first_data_request_keeps_the_cursor(tmp_path):
    for entry in ENTRIES:
        env = _Fieldy(tmp_path / entry, entry, [])
        env.save(_sec(3), {"old"})
        before = env.cursor.read_bytes()
        pages = [[_raw("old", _sec(3)), _raw("new", _sec(4))]]
        if entry == "fieldy":  # the direct command checks the identity first
            env.fake = _LiveFake(pages, refuse={"/user/me"})
            assert env.run(["--since", _sec(0)], want_rc=4) == []
            assert env.cursor.read_bytes() == before and env.fake.calls == ["/user/me"]
        env.fake = _LiveFake(pages, refuse={"/conversations"})
        assert env.run(["--since", _sec(0)], want_rc=4) == []
        assert env.cursor.read_bytes() == before and "/conversations" in env.fake.calls
        env.fake = _LiveFake(pages)
        assert env.run([]) == ["new"] and env.mark() == _sec(4)


def test_every_bound_a_run_uses_is_checked_first(tmp_path):
    for entry in ENTRIES:
        convs = [_conv("a", _sec(1)), _conv("b", _sec(1)), _conv("new", _sec(4))]
        bad_mark = _Fieldy(tmp_path / f"{entry}-mark", entry, convs)
        bad_mark.save("2025-02-30T00:00:00Z", set())
        empty = _Fieldy(tmp_path / f"{entry}-empty", entry, convs)
        empty.save(_sec(3), {"a", "b"})
        for env, extra in ((bad_mark, ["--since", _sec(0), "--limit", "1"]),
                           (empty, ["--since", ""]),
                           *((empty, ["--since", v]) for v in OUT_OF_RANGE)):
            before = env.cursor.read_bytes()
            assert env.run(extra, want_rc=2) == [], (entry, extra)
            assert env.cursor.read_bytes() == before and env.fake.starts == []
        assert empty.run([]) == ["new"]


def test_backfill_still_repairs_an_invalid_saved_mark(tmp_path):
    env = _Fieldy(tmp_path, "sources", [_conv("a", _sec(1)), _conv("b", _sec(2))])
    env.save("2025-02-30T00:00:00Z", set())
    assert sorted(env.run(["--backfill"])) == ["a", "b"]
    assert env.mark() == _sec(2) and env.run([]) == []
