"""Maps of Content (MOCs) — auto-generated hub notes.

An LYT-style MOC is itself a note that indexes every note about a topic,
project, or person — turning scattered conversations into a navigable hub
without deep folders. We build them bottom-up from extracted edges: any entity
or project referenced by enough notes earns a hub that back-links its members
(as Mem mentions / wiki-links).

Pure + stdlib; produces markdown bodies the importer can write to Mem like any
other note (`#type/moc`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .entities import Edge
from .ontology import NodeType
from .tags import slugify


@dataclass
class MOC:
    """A hub note: a title, its member note titles, and the tag set."""

    hub: str
    node_type: NodeType
    members: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            self.hub if self.hub.lower().endswith("moc") else f"{self.hub} MOC",
            "",
            "Tags: " + " ".join(f"#{t}" for t in self.tags),
            "",
            f"> Auto-generated hub · {len(self.members)} linked notes",
            "",
            "## Notes",
        ]
        lines += [f"- [[{m}]]" for m in self.members]
        return "\n".join(lines)


def build_mocs(
    note_edges: Mapping[str, Sequence[Edge]],
    *,
    min_members: int = 3,
) -> list[MOC]:
    """Group notes by the people/orgs/notes they reference into hub MOCs.

    `note_edges` maps a note title → its extracted edges. An entity referenced
    by >= `min_members` distinct notes earns a MOC linking those notes back.
    The threshold mirrors LYT's "notes reach a boiling point" — hubs emerge,
    they aren't declared up front.
    """
    members: dict[str, set[str]] = {}
    display: dict[str, str] = {}
    kind: dict[str, NodeType] = {}
    slug_of: dict[str, str] = {}

    for note_title, edges in note_edges.items():
        for e in edges:
            # Hub candidates are entities and referenced notes, not the free tail.
            if e.target_type not in {NodeType.PERSON, NodeType.ORGANIZATION,
                                     NodeType.PROJECT, NodeType.NOTE}:
                continue
            slug = slugify(e.target)
            if not slug:
                # A name that slugs to "" (pure emoji/punctuation) can't form a
                # stable, uniquely-tagged hub — skip rather than merge them all.
                continue
            key = f"{e.target_type.value}:{slug}"
            members.setdefault(key, set()).add(note_title)
            display.setdefault(key, e.target)
            kind.setdefault(key, e.target_type)
            slug_of.setdefault(key, slug)

    mocs: list[MOC] = []
    for key, member_set in members.items():
        if len(member_set) < min_members:
            continue
        target_type = kind[key]
        facet = ("person" if target_type is NodeType.PERSON
                 else "organization" if target_type is NodeType.ORGANIZATION
                 else "project" if target_type is NodeType.PROJECT else "topic")
        mocs.append(MOC(
            hub=display[key],
            node_type=NodeType.MOC,
            members=sorted(member_set),
            tags=["type/moc", "status/active", f"{facet}/{slug_of[key]}"],
        ))
    return sorted(mocs, key=lambda m: (-len(m.members), m.hub))


def project_mocs(projects: Iterable[tuple[str, Iterable[str]]]) -> list[MOC]:
    """Build a MOC per project from (project_name, member_titles) pairs."""
    out: list[MOC] = []
    for name, titles in projects:
        members = sorted(set(titles))
        out.append(MOC(
            hub=name, node_type=NodeType.MOC, members=members,
            tags=["type/moc", "status/active", f"project/{slugify(name)}"],
        ))
    return out
