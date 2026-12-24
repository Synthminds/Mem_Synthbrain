"""The normalized item record + the Source protocol every connector implements.

`SourceItem` is the stable internal contract (generalized from Fieldy's
`FieldyConversation`): nothing downstream depends on any source's raw field
names, so a source's API schema can change without touching the runner, cursor,
planner, or tests. A `Source` maps its raw data onto `SourceItem`s and projects
each into an importer `Note`; optional hooks (`enrich`, `needs_enrich`,
`is_low_quality`) let a source defer heavy body fetches and filter noise.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..notes import Note


@dataclass
class SourceItem:
    """A normalized unit of ingestible content (a note, file, message, …).

    `timestamp` (ISO-8601) drives the frontier watermark ordering; `id` must be
    stable per source so re-runs de-dupe. `body` may start empty and be filled
    by `Source.enrich` (Fieldy's transcript, a Drive file's extracted text).
    """

    id: str
    title: str
    timestamp: str                 # ISO-8601 — orders the resume frontier
    body: str
    summary: str | None = None
    participants: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    url: str | None = None
    kind: str = ""                 # source-specific subtype (Fieldy FULL|BRIEF, …)
    extra: dict[str, Any] = field(default_factory=dict)


class SourceError(RuntimeError):
    """A recoverable source-pull/enrich error.

    The runner keeps whatever arrived before it and defers the rest to the next
    run, so a mid-backfill API hiccup never loses progress. Concrete sources
    subclass this (e.g. `FieldyAPIError`).
    """


class InvalidTimestampError(SourceError):
    """A source row whose timestamp is not a valid ISO-8601 instant.

    The runner fails the whole pull on it: the row cannot be placed in time,
    so writing other rows or advancing past them could skip it (SAN-63
    round 3 M1).
    """


@runtime_checkable
class Source(Protocol):
    """What the runner requires of a connector.

    Required: `name`, `collection`, `iter_items`, `to_note`. Optional hooks are
    resolved by the runner via `getattr` with sensible defaults:
      - `enrich(item) -> None`          fill a deferred body in place
      - `needs_enrich(item) -> bool`    default: body is blank
      - `is_low_quality(item) -> bool`  default: never (source may filter noise)
    """

    name: str
    collection: str

    def iter_items(self, since: str | None = None) -> Iterator[SourceItem]: ...
    def to_note(self, item: SourceItem) -> Note: ...
