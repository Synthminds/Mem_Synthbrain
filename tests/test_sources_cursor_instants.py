"""SAN-63 re-review: Fieldy bounds compared by instant, invalid or refused bounds never saved.

H1: a saved watermark and a --since spelled with different precision or offsets
must be compared as instants, not strings. M1: an impossible --since is refused
before anything runs, and a first request the source refuses leaves the cursor
as it was. Both Fieldy entry points are driven: `importer.fieldy.main` and
`importer.sources.__main__.main ... run <fieldy source>`. Everything is synthetic
and offline: a time-aware fake client, a fake writer, temp cursor files.
"""

from __future__ import annotations

import calendar
import re
from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import importer.fieldy as fieldy_mod
import importer.mem_client as mem_client_mod
import importer.sources.registry as registry_mod
from importer.fieldy import FieldyAPIError, FieldyConversation
from importer.mem_client import DryRunMemClient, MemResult
from importer.sources.__main__ import main as sources_main
from importer.sources.base import SourceItem
from importer.sources.cursor import frontier, load_cursor, save_cursor
from importer.sources.gdrive import GDriveSource
from importer.sources.registry import RegistrySource, upsert_source

try:  # absent before this fix; the command tests below still run there
    from importer.sources.cursor import parse_instant, resume_floor
except ImportError:  # pragma: no cover
    parse_instant = resume_floor = None

DAY = "2026-01-01T00:00:00"
WHOLE = DAY + "Z"            # the whole second
WHOLE_OFFSET = "2025-12-31T19:00:00-05:00"  # the same instant, another spelling
WHOLE_PLUS1 = "2026-01-01T01:00:00+01:00"   # the same instant; sorts after ".900Z" as text


def _at(frac: str) -> str:
    return f"{DAY}.{frac}Z"


_REF = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?)?"
                  r"(Z|[+-]\d{2}:\d{2})?$")


def _instant(value: str) -> Fraction:
    """The fakes' own exact clock, independent of the code under test.

    Seconds since 1970 as an exact Fraction, from a plain pattern and
    calendar.timegm, so every fractional digit counts (round 3 H1: the old fake
    used the same six-digit datetime parser as the code under test; round 4 L2:
    a Decimal sum rounded to 28 digits and made 10**-19 s apart equal).
    """
    m = _REF.match(value or "")
    if m is None:
        raise ValueError(value)
    y, mo, d, h, mi, s, frac, tz = m.groups()
    datetime(int(y), int(mo), int(d))  # raises for February 30
    secs = calendar.timegm((int(y), int(mo), int(d), int(h or 0), int(mi or 0), int(s or 0)))
    if tz and tz != "Z":
        sign = 1 if tz[0] == "+" else -1
        secs -= sign * (int(tz[1:3]) * 3600 + int(tz[4:6]) * 60)
    return Fraction(secs) + (Fraction(int(frac), 10 ** len(frac)) if frac else 0)


class _TimeAwareFake:
    """Chronological fake: rows strictly after the start instant; refuses bad starts."""

    def __init__(self, convs: list[FieldyConversation], refuse: set[str] = frozenset()):
        self.convs, self.refuse, self.starts = convs, set(refuse), []

    def whoami(self) -> str:
        return "synthetic"

    def iter_conversations(self, since: str | None = None):
        self.starts.append(since)
        if since in self.refuse:
            raise FieldyAPIError(f"synthetic refusal of startTime {since}")
        try:
            start = _instant(since) if since is not None else None
        except ValueError as exc:
            raise FieldyAPIError(f"synthetic invalid startTime {since}") from exc
        for conv in sorted(self.convs, key=lambda c: _instant(c.started_at)):
            if start is None or _instant(conv.started_at) > start:
                yield conv


class _Writer(DryRunMemClient):
    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.log = log

    def create_note(self, title, body, collection, tags):
        res = super().create_note(title, body, collection, tags)
        if res.ok:
            self.log.append(title.removeprefix("Call "))
        return res if res.ok else MemResult(ok=False, detail="synthetic")


def _conv(cid: str, started_at: str) -> FieldyConversation:
    return FieldyConversation(id=cid, title=f"Call {cid}", started_at=started_at,
                              transcript="", summary="synthetic summary for a test call",
                              participants=[], topics=[], url=None, conv_type="FULL")


class _Fieldy:
    """One Fieldy scenario, run through either entry point with the same cursor semantics."""

    def __init__(self, tmp_path: Path, entry: str, convs, refuse=frozenset()) -> None:
        self.entry, self.fake = entry, _TimeAwareFake(convs, refuse)
        self.cursor_dir = tmp_path / "cursors"
        self.cursor_dir.mkdir(parents=True)
        if entry == "fieldy":
            self.cursor = tmp_path / "fieldy.json"
        else:
            self.registry = tmp_path / "sources.json"
            upsert_source(RegistrySource(id="fy", type="fieldy", params={}), self.registry)
            self.cursor = self.cursor_dir / "fy.json"

    def save(self, last_seen, ids) -> None:
        save_cursor(self.cursor, last_seen, ids)

    def mark(self):
        return load_cursor(self.cursor)["last_seen"]

    def run(self, extra: list[str], want_rc: int = 0) -> list[str]:
        written: list[str] = []
        saved = (fieldy_mod.LiveFieldyClient, mem_client_mod.LiveMemClient, registry_mod.CURSOR_DIR)
        fieldy_mod.LiveFieldyClient = lambda: self.fake
        mem_client_mod.LiveMemClient = lambda: _Writer(written)
        registry_mod.CURSOR_DIR = self.cursor_dir
        try:
            if self.entry == "fieldy":
                rc = fieldy_mod.main(["--cursor", str(self.cursor), "--commit",
                                      "--no-transcripts", *extra])
            else:
                rc = sources_main(["--registry", str(self.registry), "run", "fy", "--commit",
                                   "--no-transcripts", *extra])
        finally:
            fieldy_mod.LiveFieldyClient, mem_client_mod.LiveMemClient, registry_mod.CURSOR_DIR = saved
        assert rc == want_rc, (self.entry, extra, rc)
        return written


ENTRIES = ("fieldy", "sources")


def _once(*runs: list[str]) -> Counter:
    total = Counter(x for r in runs for x in r)
    assert all(n == 1 for n in total.values()), total
    return total


def test_parse_instant_and_floor_compare_instants():
    if resume_floor is None:
        raise AssertionError("resume_floor/parse_instant missing")
    assert parse_instant(WHOLE) == parse_instant(WHOLE_OFFSET) == parse_instant(DAY)
    assert parse_instant(_at("900")) > parse_instant(WHOLE)
    for bad in ("2025-02-30T00:00:00Z", "", "yesterday"):
        try:
            parse_instant(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    # As strings ".900Z" < "Z", so min() picked the later instant (re-review H1).
    assert resume_floor(_at("900"), WHOLE) == WHOLE
    assert resume_floor(WHOLE, _at("500")) == WHOLE
    assert resume_floor(_at("900"), WHOLE_OFFSET) == WHOLE_OFFSET
    assert resume_floor(_at("900"), WHOLE_PLUS1) == WHOLE_PLUS1
    assert resume_floor(WHOLE, WHOLE_OFFSET) == WHOLE  # same instant: the saved spelling
    assert resume_floor(None, WHOLE) is None and resume_floor(WHOLE, None) is None


def test_frontier_groups_one_instant_spelled_two_ways():
    items = [SourceItem(id="x", title="x", timestamp="2026-01-01T00:00:01Z", body="b"),
             SourceItem(id="y", title="y", timestamp="2026-01-01T01:00:01+01:00", body="b"),
             SourceItem(id="z", title="z", timestamp=_at("500"), body="b")]
    # z (00:00:00.5) comes first by instant although it sorts last as a string.
    assert frontier(items, {"z", "x"}, key=lambda i: i.id, ts=lambda i: i.timestamp) == _at("500")
    assert frontier(items, {"z", "x", "y"}, key=lambda i: i.id, ts=lambda i: i.timestamp) in (
        "2026-01-01T00:00:01Z", "2026-01-01T01:00:01+01:00")


def _h1_case(tmp_path: Path, entry: str, since: str) -> None:
    convs = [_conv("a", _at("100")), _conv("b", _at("100")), _conv("c", _at("500")),
             _conv("old", _at("900"))]
    env = _Fieldy(tmp_path, entry, convs)
    env.save(_at("900"), {"old"})
    first = env.run(["--since", since, "--limit", "1"])
    assert len(first) == 1 and first[0] in ("a", "b")
    assert env.mark() == since  # the earlier instant, kept after the per-write save
    r1, r2 = env.run([]), env.run([])
    assert set(_once(first, r1)) == {"a", "b", "c"} and r2 == []
    assert env.mark() == _at("900")


def test_fieldy_mixed_precision_since_keeps_tied_and_later_records(tmp_path):
    for entry in ENTRIES:
        _h1_case(tmp_path / entry, entry, WHOLE)


def test_fieldy_offset_spelling_of_since_behaves_the_same(tmp_path):
    for entry in ENTRIES:
        for n, since in enumerate((WHOLE_OFFSET, WHOLE_PLUS1)):
            _h1_case(tmp_path / f"{entry}{n}", entry, since)


def test_fieldy_later_fractional_since_keeps_the_earlier_saved_mark(tmp_path):
    for entry in ENTRIES:
        convs = [_conv("a", _at("100")), _conv("b", _at("700")), _conv("c", _at("700"))]
        env = _Fieldy(tmp_path / entry, entry, convs)
        env.save(WHOLE, set())
        first = env.run(["--since", _at("500"), "--limit", "1"])
        assert len(first) == 1 and first[0] in ("b", "c")
        assert env.mark() == WHOLE  # not the later .500Z
        r1, r2 = env.run([]), env.run([])
        assert set(_once(first, r1)) == {"a", "b", "c"} and r2 == []


def test_fieldy_impossible_since_is_refused_and_never_saved(tmp_path):
    for entry in ENTRIES:
        env = _Fieldy(tmp_path / entry, entry,
                      [_conv("old", "2026-01-01T00:00:03Z"), _conv("new", "2026-01-01T00:00:04Z")])
        env.save("2026-01-01T00:00:03Z", {"old"})
        before = env.cursor.read_bytes()
        assert env.run(["--since", "2025-02-30T00:00:00Z"], want_rc=2) == []
        assert env.cursor.read_bytes() == before and env.fake.starts == []
        assert env.run([]) == ["new"] and env.run([]) == []


def test_fieldy_refused_first_request_keeps_the_usable_cursor(tmp_path):
    refused = "2020-01-01T00:00:00Z"
    for entry in ENTRIES:
        env = _Fieldy(tmp_path / entry, entry,
                      [_conv("old", "2026-01-01T00:00:03Z"), _conv("new", "2026-01-01T00:00:04Z")],
                      refuse={refused})
        env.save("2026-01-01T00:00:03Z", {"old"})
        before = env.cursor.read_bytes()
        assert env.run(["--since", refused], want_rc=4) == []
        assert env.cursor.read_bytes() == before
        assert env.run([]) == ["new"] and env.run([]) == []
        assert env.mark() == "2026-01-01T00:00:04Z"


def test_gdrive_whole_second_since_keeps_a_later_fraction(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    import json
    files = [{"id": "p", "name": "p", "modified_time": "2026-01-01T00:00:00.000Z", "text": "t"},
             {"id": "q", "name": "q", "modified_time": "2026-01-01T00:00:00.500Z", "text": "t"}]
    (staging / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    got = [it.id for it in GDriveSource(staging=staging).iter_items(since=WHOLE)]
    assert got == ["q"]  # as strings ".500Z" < "Z" dropped q
