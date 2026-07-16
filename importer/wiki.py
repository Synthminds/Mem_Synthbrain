"""Ingest — build the compounded wiki from the raw corpus (local, Hybrid substrate).

The first operation of the LLM Wiki pattern, targeting **local markdown** (the
Hybrid decision): read every note in `00`–`05` / `🛠 The Workshop`, and author a
maintained `wiki/` layer WITHOUT touching Mem — so it runs today, unblocked by
egress/keys.

The vault has zero `[[wiki-links]]` and sparse frontmatter, so structure is
*derived*, not read:
- **concept pages** — cluster notes by `graph.py` TF-IDF similarity
  (union-find over the arcs), name each cluster by its top terms, list members.
  This is the GraphRAG "community" layer.
- **entity pages** — aggregate `entities.extract_edges` across the corpus;
  author a page per person/org referenced by >= N sources.
- **index.md** — full catalog: totals, per-folder + per-`NodeType` counts, and
  links to the concept/entity pages.
- **log.md** — append one `## [DATE] ingest | …` line.

Pure core (`build_wiki`) returns page objects + rendered index; the CLI writes
them. Idempotent: generated pages are overwritten, so re-ingest is safe.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .entities import entities_from_edges, extract_edges
from .graph import tfidf_vectors, tokenize
from .lint import LintDoc, _load_docs
from .ontology import NodeType, classify
from .tags import slugify

_STOP_TERMS = frozenset({"note", "notes", "http", "https", "www", "com"})


@dataclass(frozen=True)
class ConceptPage:
    slug: str
    title: str
    terms: list[str]
    members: list[str]          # source note ids/paths

    def to_markdown(self) -> str:
        lines = [
            self.title,
            "",
            "Tags: #type/concept #status/active #source/synthbrain "
            + " ".join(f"#domain/{slugify(t)}" for t in self.terms[:3]),
            "",
            f"> Auto-derived concept cluster · {len(self.members)} notes · "
            f"key terms: {', '.join(self.terms[:8])}",
            "",
            "## Notes",
        ]
        lines += [f"- [[{m}]]" for m in self.members]
        return "\n".join(lines)


@dataclass(frozen=True)
class EntityPage:
    slug: str
    name: str
    node_type: NodeType
    sources: list[str]

    def to_markdown(self) -> str:
        return "\n".join([
            self.name,
            "",
            f"Tags: #type/{self.node_type.value} #status/active #source/synthbrain",
            "",
            f"> Referenced in {len(self.sources)} notes.",
            "",
            "## Mentioned in",
            *[f"- [[{s}]]" for s in self.sources],
        ])


@dataclass
class WikiBuild:
    concepts: list[ConceptPage] = field(default_factory=list)
    entities: list[EntityPage] = field(default_factory=list)
    type_counts: dict[str, int] = field(default_factory=dict)
    folder_counts: dict[str, int] = field(default_factory=dict)
    scanned: int = 0


def _unique(slug: str, used: set[str]) -> str:
    """Return a collision-free slug, suffixing -2/-3/… (deterministic)."""
    if slug not in used:
        used.add(slug)
        return slug
    n = 2
    while f"{slug}-{n}" in used:
        n += 1
    out = f"{slug}-{n}"
    used.add(out)
    return out


def _top_terms(vecs: Sequence[Mapping[str, float]], limit: int = 8) -> list[str]:
    """Highest aggregate TF-IDF terms across a set of note vectors (for naming)."""
    weight: dict[str, float] = {}
    for v in vecs:
        for term, w in v.items():
            if len(term) > 2 and term not in _STOP_TERMS:
                weight[term] = weight.get(term, 0.0) + w
    return [t for t, _w in sorted(weight.items(), key=lambda kv: -kv[1])[:limit]]


def build_wiki(
    docs: Sequence[LintDoc],
    *,
    min_cluster: int = 3,
    min_entity_sources: int = 2,
) -> WikiBuild:
    """Derive concept (folder area) + entity pages + catalog counts from the corpus."""
    build = WikiBuild(scanned=len(docs))

    # Catalog counts.
    for d in docs:
        folder = d.id.split("/", 1)[0]
        build.folder_counts[folder] = build.folder_counts.get(folder, 0) + 1
        nt = classify(d.title, d.body, d.frontmatter).node_type.value
        build.type_counts[nt] = build.type_counts.get(nt, 0) + 1

    # Concept pages follow the vault's OWN structure — each folder "area" (the
    # note's parent dir) is a concept/MOC, named by its top TF-IDF terms. This
    # is robust where TF-IDF connected-components collapse into one blob, and it
    # mirrors how the knowledge is actually organized (PARA folders).
    vec_of: dict[str, Mapping[str, float]] = {}
    tokenized = [(d, tokenize(d.body)) for d in docs]
    have = [(d, toks) for d, toks in tokenized if toks]
    if have:
        vectors = tfidf_vectors([toks for _d, toks in have])
        vec_of = {have[i][0].id: vectors[i] for i in range(len(have))}

    areas: dict[str, list[str]] = {}
    for d in docs:
        parent = str(Path(d.id).parent)
        if parent in {".", "wiki"} or parent.startswith("wiki/"):
            continue
        areas.setdefault(parent, []).append(d.id)
    used: set[str] = set()
    for folder, members in areas.items():
        if len(members) < min_cluster:
            continue
        terms = _top_terms([vec_of[m] for m in members if m in vec_of])
        leaf = Path(folder).name or folder
        title = slugify(leaf).replace("-", " ").title() or leaf
        slug = _unique(slugify(folder) or slugify(leaf) or "area", used)
        build.concepts.append(
            ConceptPage(slug, title, terms, sorted(members)))

    # Entity pages from aggregated extraction.
    ref: dict[str, list[str]] = {}
    kind: dict[str, NodeType] = {}
    display: dict[str, str] = {}
    for d in docs:
        for e in entities_from_edges(extract_edges(d.body, d.frontmatter)):
            key = f"{e.node_type.value}:{e.slug}"
            ref.setdefault(key, []).append(d.id)
            kind.setdefault(key, e.node_type)
            display.setdefault(key, e.name)
    used_ent: set[str] = set()
    for key, sources in ref.items():
        if len(sources) >= min_entity_sources:
            # key is "type:slug" → include type in the filename so a person and
            # an org of the same name don't clobber each other.
            slug = _unique(key.replace(":", "-"), used_ent)
            build.entities.append(
                EntityPage(slug, display[key], kind[key], sorted(sources)))

    build.concepts.sort(key=lambda c: (-len(c.members), c.slug))
    build.entities.sort(key=lambda e: (-len(e.sources), e.slug))
    return build


def render_index(build: WikiBuild) -> str:
    lines = [
        "---",
        "created: 2026-07-04",
        "updated: 2026-07-04",
        "tags:\n  - type/moc\n  - status/active\n  - kind/index",
        "type: moc",
        f"sources: {build.scanned}",
        "---",
        "",
        "# SynthBrain Wiki — Index",
        "",
        f"> {build.scanned} source notes ingested · {len(build.concepts)} concept "
        f"clusters · {len(build.entities)} entities. Derived by "
        "`python -m importer.wiki`. See [SCHEMA.md](./SCHEMA.md) · "
        "[log.md](./log.md).",
        "",
        "## Notes by area",
    ]
    lines += [f"- **{f}** — {n}" for f, n in
              sorted(build.folder_counts.items(), key=lambda kv: -kv[1])]
    lines += ["", "## Notes by type"]
    lines += [f"- `#type/{t}` — {n}" for t, n in
              sorted(build.type_counts.items(), key=lambda kv: -kv[1])]
    lines += ["", "## Concepts"]
    lines += [f"- [[concepts/{c.slug}|{c.title}]] ({len(c.members)})"
              for c in build.concepts] or ["_(none)_"]
    lines += ["", "## Entities"]
    lines += [f"- [[entities/{e.slug}|{e.name}]] (#type/{e.node_type.value}, "
              f"{len(e.sources)})" for e in build.entities] or ["_(none)_"]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.wiki",
        description="Ingest the raw vault into the local wiki/ layer (no Mem).",
    )
    p.add_argument("--root", type=Path, default=Path("."),
                   help="Vault root (raw sources); wiki/ is written under it")
    p.add_argument("--min-cluster", type=int, default=3)
    p.add_argument("--min-entity-sources", type=int, default=2)
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be written; author nothing")
    return p


def _write_pages(root: Path, build: WikiBuild) -> int:
    wiki = root / "wiki"
    written = 0
    for sub, pages in (("concepts", build.concepts), ("entities", build.entities)):
        d = wiki / sub
        d.mkdir(parents=True, exist_ok=True)
        for page in pages:
            (d / f"{page.slug}.md").write_text(page.to_markdown() + "\n",
                                               encoding="utf-8")
            written += 1
    (wiki / "index.md").write_text(render_index(build) + "\n", encoding="utf-8")
    log = wiki / "log.md"
    entry = (f"\n## [2026-07-04] ingest | {build.scanned} notes → "
             f"{len(build.concepts)} concepts, {len(build.entities)} entities\n")
    with log.open("a", encoding="utf-8") as fh:
        fh.write(entry)
    return written


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Ingest raw sources only — never re-ingest the generated wiki/ layer.
    docs = [d for d in _load_docs(args.root) if not d.id.startswith("wiki/")]
    build = build_wiki(docs, min_cluster=args.min_cluster,
                       min_entity_sources=args.min_entity_sources)
    print(f"Ingested {build.scanned} notes → {len(build.concepts)} concept "
          f"clusters, {len(build.entities)} entity pages.")
    print(f"  types: {dict(sorted(build.type_counts.items(), key=lambda k: -k[1]))}")
    if args.dry_run:
        print("  (dry-run — nothing written)")
        return 0
    written = _write_pages(args.root, build)
    print(f"  wrote {written} pages + index.md + log entry under wiki/")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
