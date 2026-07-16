"""Lint — the knowledge-health pass SynthBrain was missing.

The third first-class operation of the LLM Wiki pattern (Ingest → Query →
**Lint**). Where `preflight.py` checks *file* hygiene before import, this checks
*knowledge* health across the corpus and emits a report the wiki-linter agent
(or a human) can act on:

- **orphans** — notes with no similarity neighbours (reuses `graph.py`'s TF-IDF
  arcs; works even though the vault has zero `[[wiki-links]]`).
- **under-linked entities** — a person/org referenced across several notes but
  with no page of its own (reuses `entities.py`).
- **vocab drift** — tags outside the controlled `ontology.FACETS` namespaces.
- **stale claims** — notes flagged `status/someday`/`archived` (or an optional
  age cutoff via frontmatter dates).
- **thin / no-frontmatter** — near-empty notes and notes missing metadata.

Pure + stdlib: the `lint()` core takes plain `LintDoc`s and returns a
`LintReport`, so every check is unit-testable; the CLI just walks markdown and
feeds it in.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .entities import entities_from_edges, extract_edges
from .graph import similarity_edges, tfidf_vectors, tokenize
from .ontology import FACETS
from .tags import slugify

_STALE_STATUSES = frozenset({"someday", "archived"})


@dataclass(frozen=True)
class LintDoc:
    """One note as the linter sees it."""

    id: str
    title: str
    body: str
    tags: tuple[str, ...] = ()
    frontmatter: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Finding:
    category: str          # orphan | under-linked | vocab-drift | stale | thin | …
    severity: str          # info | warn
    subject: str           # the note id or entity/tag the finding is about
    detail: str


@dataclass
class LintReport:
    findings: list[Finding] = field(default_factory=list)
    scanned: int = 0

    def by_category(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for f in self.findings:
            counts[f.category] = counts.get(f.category, 0) + 1
        return counts

    def to_markdown(self) -> str:
        counts = self.by_category()
        lines = [
            "# SynthBrain — Lint Report",
            "",
            f"> {self.scanned} notes scanned · {len(self.findings)} findings",
            "",
            "Tags: #type/moc #status/active #source/synthbrain #kind/lint",
            "",
            "## Summary",
        ]
        summary = [f"- **{c}**: {n}" for c, n in sorted(counts.items())]
        lines += summary or ["- clean ✅"]
        for cat in sorted(counts):
            lines += ["", f"## {cat}"]
            for f in self.findings:
                if f.category == cat:
                    lines.append(f"- [{f.severity}] **{f.subject}** — {f.detail}")
        return "\n".join(lines)


def _orphans(docs: Sequence[LintDoc], k: int, min_score: float) -> list[Finding]:
    indexed = [(i, d) for i, d in enumerate(docs) if tokenize(d.body)]
    if len(indexed) < 2:
        return []
    idxs = [i for i, _ in indexed]
    vectors = tfidf_vectors([tokenize(docs[i].body) for i in idxs])
    edges = similarity_edges(vectors, k=k, min_score=min_score)
    connected = {idxs[a] for a, _b, _s in edges} | {idxs[b] for _a, b, _s in edges}
    return [
        Finding("orphan", "warn", d.id,
                "no similar notes — isolated; consider linking or a MOC")
        for i, d in indexed if i not in connected
    ]


def _thin_and_frontmatter(docs: Sequence[LintDoc], thin_chars: int) -> list[Finding]:
    out: list[Finding] = []
    for d in docs:
        if len(d.body.strip()) < thin_chars:
            out.append(Finding("thin", "info", d.id,
                               f"only {len(d.body.strip())} chars of body"))
        if not d.frontmatter:
            out.append(Finding("no-frontmatter", "info", d.id,
                               "no YAML frontmatter — not Dataview-queryable"))
    return out


def _vocab_drift(docs: Sequence[LintDoc]) -> list[Finding]:
    out: list[Finding] = []
    for d in docs:
        for tag in d.tags:
            ns = tag.split("/", 1)[0] if "/" in tag else ""
            if not ns:
                out.append(Finding("vocab-drift", "info", d.id,
                                   f"un-faceted tag '{tag}' (no namespace)"))
            elif ns not in FACETS:
                out.append(Finding("vocab-drift", "warn", d.id,
                                   f"tag '{tag}' uses unknown facet '{ns}/'"))
    return out


def _stale(docs: Sequence[LintDoc], stale_statuses: frozenset[str]) -> list[Finding]:
    out: list[Finding] = []
    for d in docs:
        fm_status = str(d.frontmatter.get("status", "")).lower()
        tag_statuses = {t.split("/", 1)[1] for t in d.tags if t.startswith("status/")}
        hit = ({fm_status} | tag_statuses) & stale_statuses
        if hit:
            out.append(Finding("stale", "info", d.id,
                               f"status {sorted(hit)} — review or refresh"))
    return out


def _under_linked_entities(docs: Sequence[LintDoc], min_refs: int) -> list[Finding]:
    page_slugs = {slugify(d.title) for d in docs}
    ref_count: dict[str, int] = {}
    display: dict[str, str] = {}
    for d in docs:
        edges = extract_edges(d.body, d.frontmatter)
        for e in entities_from_edges(edges):
            ref_count[e.slug] = ref_count.get(e.slug, 0) + 1
            display.setdefault(e.slug, e.name)
    out: list[Finding] = []
    for slug, n in sorted(ref_count.items(), key=lambda kv: -kv[1]):
        if n >= min_refs and slug not in page_slugs:
            out.append(Finding("under-linked", "warn", display[slug],
                               f"referenced in {n} notes but has no page of its own"))
    return out


def lint(
    docs: Sequence[LintDoc],
    *,
    k: int = 6,
    orphan_min_score: float = 0.08,
    thin_chars: int = 80,
    min_entity_refs: int = 3,
    stale_statuses: frozenset[str] = _STALE_STATUSES,
) -> LintReport:
    """Run every knowledge-health check over `docs` and collect findings."""
    findings: list[Finding] = []
    findings += _orphans(docs, k, orphan_min_score)
    findings += _thin_and_frontmatter(docs, thin_chars)
    findings += _vocab_drift(docs)
    findings += _stale(docs, stale_statuses)
    findings += _under_linked_entities(docs, min_entity_refs)
    return LintReport(findings=findings, scanned=len(docs))


# --- CLI: walk local markdown and lint it (no Mem dependency) ----------------

def _frontmatter_tags(meta: Mapping[str, Any]) -> tuple[str, ...]:
    raw = meta.get("tags")
    if isinstance(raw, (list, tuple)):
        return tuple(str(t).lstrip("#") for t in raw)
    if isinstance(raw, str):
        return tuple(t.lstrip("#") for t in raw.replace(",", " ").split())
    return ()


def _load_docs(root: Path) -> list[LintDoc]:
    from .frontmatter import parse_frontmatter
    docs: list[LintDoc] = []
    for p in sorted(root.rglob("*.md")):
        parts = {seg.lower() for seg in p.relative_to(root).parts}
        if parts & {"_attachments", "attachments", "node_modules", ".git"}:
            continue
        if any(seg.startswith(".") for seg in p.relative_to(root).parts):
            continue
        meta, body = parse_frontmatter(p.read_text(encoding="utf-8", errors="replace"))
        title = str(meta.get("title") or p.stem)
        docs.append(LintDoc(str(p.relative_to(root)), title, body,
                            _frontmatter_tags(meta), meta))
    return docs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.lint",
        description="Knowledge-health lint over a markdown vault (no Mem writes).",
    )
    p.add_argument("--root", type=Path, default=Path("."),
                   help="Vault root to scan (default: cwd)")
    p.add_argument("--out", type=Path, default=None,
                   help="Write the markdown report here (default: stdout)")
    p.add_argument("--min-entity-refs", type=int, default=3)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    docs = _load_docs(args.root)
    report = lint(docs, min_entity_refs=args.min_entity_refs)
    md = report.to_markdown()
    if args.out:
        args.out.write_text(md + "\n", encoding="utf-8")
        counts = report.by_category()
        print(f"Linted {report.scanned} notes → {args.out} "
              f"({len(report.findings)} findings: {counts})")
    else:
        print(md)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
