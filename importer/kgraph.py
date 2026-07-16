"""Typed knowledge graph — provenance-tagged edges + traversal queries.

Adopts the graph-layout model of Graphify (github.com/Graphify-Labs/graphify,
MIT): a knowledge graph you *traverse*, not a vector index. Three ideas ported
onto SynthBrain's stdlib engine:

- **Edge provenance.** Every arc is tagged `extracted` (explicit in the source:
  two notes name the same person/org, per `entities.extract_edges`) or
  `inferred` (derived: TF-IDF cosine similarity from `graph.py`), and carries a
  human-readable rationale — you can always ask WHY two nodes are connected.
- **God nodes.** Degree-ranked hubs: the most-connected notes are the vault's
  architectural bottlenecks / true MOCs, surfaced instead of guessed.
- **Traversal queries.** `path A B` walks the chain between any two notes
  (extracted edges preferred over inferred); `explain X` lists a note's
  neighborhood grouped by provenance.

Pure stdlib, no Mem writes, deterministic. The vendored Graphify CLI itself is
the *code*-side complement (tree-sitter over the importer sources) — run
`uv tool install graphifyy && graphify extract .` locally if wanted; it is
deliberately not a dependency here.
"""

from __future__ import annotations

import argparse
import heapq
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .entities import entities_from_edges, extract_edges
from .graph import similarity_edges, tfidf_vectors, tokenize
from .lint import LintDoc, _load_docs

# Edge traversal costs: an explicit shared-entity link is "shorter" than a
# statistical similarity, so paths prefer extracted evidence when available.
_COST = {"extracted": 1.0, "inferred": 2.0}


@dataclass(frozen=True)
class TypedEdge:
    src: str                # doc id (path)
    dst: str
    kind: str               # "co_mention" | "similar"
    provenance: str         # "extracted" | "inferred"
    weight: float
    rationale: str          # why this edge exists, in plain words


@dataclass
class KGraph:
    titles: dict[str, str] = field(default_factory=dict)   # id -> title
    edges: list[TypedEdge] = field(default_factory=list)

    def neighbors(self) -> dict[str, list[TypedEdge]]:
        adj: dict[str, list[TypedEdge]] = defaultdict(list)
        for e in self.edges:
            adj[e.src].append(e)
            adj[e.dst].append(TypedEdge(e.dst, e.src, e.kind, e.provenance,
                                        e.weight, e.rationale))
        return adj


def build_kgraph(
    docs: Sequence[LintDoc],
    *,
    k: int = 6,
    min_score: float = 0.08,
    max_entity_sources: int = 30,
) -> KGraph:
    """Build the typed graph: extracted co-mention arcs + inferred similarity arcs."""
    g = KGraph(titles={d.id: d.title for d in docs})

    # Extracted: notes that explicitly name the same entity are linked, and the
    # edge says which entity. Entities referenced from too many notes are
    # skipped (stopword-entities would create O(n^2) noise, same rationale as
    # max_df_ratio in similarity_edges).
    mentions: dict[str, list[str]] = defaultdict(list)
    display: dict[str, str] = {}
    for d in docs:
        for ent in entities_from_edges(extract_edges(d.body, d.frontmatter)):
            key = f"{ent.node_type.value}:{ent.slug}"
            mentions[key].append(d.id)
            display.setdefault(key, ent.name)
    shared: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, ids in sorted(mentions.items()):
        uniq = sorted(set(ids))
        if len(uniq) < 2 or len(uniq) > max_entity_sources:
            continue
        for a in range(len(uniq)):
            for b in range(a + 1, len(uniq)):
                shared[(uniq[a], uniq[b])].append(display[key])
    for (src, dst), names in sorted(shared.items()):
        listed = ", ".join(names[:3]) + ("…" if len(names) > 3 else "")
        g.edges.append(TypedEdge(
            src, dst, "co_mention", "extracted", float(len(names)),
            f"both mention {listed}"))

    # Inferred: TF-IDF cosine similarity (the existing engine), tagged as such.
    ids = [d.id for d in docs]
    vectors = tfidf_vectors([tokenize(f"{d.title}\n{d.body}") for d in docs])
    for i, j, score in similarity_edges(vectors, k=k, min_score=min_score):
        g.edges.append(TypedEdge(
            ids[i], ids[j], "similar", "inferred", score,
            f"TF-IDF cosine similarity {score:.2f}"))
    return g


def god_nodes(g: KGraph, top: int = 10) -> list[tuple[str, int, int, int]]:
    """Most-connected nodes: (id, degree, extracted_degree, inferred_degree)."""
    deg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for e in g.edges:
        for node in (e.src, e.dst):
            deg[node][0] += 1
            deg[node][1 if e.provenance == "extracted" else 2] += 1
    ranked = sorted(deg.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return [(n, d[0], d[1], d[2]) for n, d in ranked[:top]]


def resolve(g: KGraph, query: str) -> list[str]:
    """Match a node by id or title (exact first, then substring, case-blind)."""
    q = query.strip().lower()
    exact = [i for i, t in g.titles.items() if i.lower() == q or t.lower() == q]
    if exact:
        return exact[:1]
    return sorted(i for i, t in g.titles.items()
                  if q in i.lower() or q in t.lower())


def find_path(g: KGraph, src: str, dst: str) -> list[TypedEdge] | None:
    """Cheapest chain src -> dst (Dijkstra; extracted edges cost less).

    Returns the edge sequence walked, or None if disconnected. Each returned
    edge is oriented in walk direction so its rationale reads as a chain.
    """
    if src == dst:
        return []
    adj = g.neighbors()
    best: dict[str, float] = {src: 0.0}
    back: dict[str, TypedEdge] = {}
    heap: list[tuple[float, str]] = [(0.0, src)]
    while heap:
        cost, node = heapq.heappop(heap)
        if node == dst:
            break
        if cost > best.get(node, float("inf")):
            continue
        for e in adj.get(node, []):
            nxt = cost + _COST[e.provenance]
            if nxt < best.get(e.dst, float("inf")):
                best[e.dst] = nxt
                back[e.dst] = e
                heapq.heappush(heap, (nxt, e.dst))
    if dst not in back:
        return None
    chain: list[TypedEdge] = []
    node = dst
    while node != src:
        e = back[node]
        chain.append(e)
        node = e.src
    return list(reversed(chain))


def explain(g: KGraph, node: str) -> dict[str, list[TypedEdge]]:
    """A node's neighborhood grouped by provenance (extracted first)."""
    grouped: dict[str, list[TypedEdge]] = {"extracted": [], "inferred": []}
    for e in g.neighbors().get(node, []):
        grouped[e.provenance].append(e)
    for edges in grouped.values():
        edges.sort(key=lambda e: (-e.weight, e.dst))
    return grouped


def _label(g: KGraph, node: str) -> str:
    title = g.titles.get(node, "")
    return f"{title} ({node})" if title and title != node else node


def _resolve_or_die(g: KGraph, query: str) -> str:
    matches = resolve(g, query)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"No node matches {query!r}.")
    listing = "\n  ".join(matches[:10])
    raise SystemExit(
        f"{query!r} is ambiguous ({len(matches)} matches):\n  {listing}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.kgraph",
        description="Traverse the typed knowledge graph (paths, hubs, explain).",
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("-k", "--neighbors", type=int, default=6)
    p.add_argument("--min-score", type=float, default=0.08)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats", help="Node/edge counts by kind and provenance")
    hubs = sub.add_parser("hubs", help="Most-connected notes (god nodes)")
    hubs.add_argument("--top", type=int, default=10)
    path = sub.add_parser("path", help="Chain connecting two notes, with rationale")
    path.add_argument("src")
    path.add_argument("dst")
    ex = sub.add_parser("explain", help="Why a note is connected to its neighbors")
    ex.add_argument("node")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    docs = [d for d in _load_docs(args.root) if not d.id.startswith("wiki/")]
    g = build_kgraph(docs, k=args.neighbors, min_score=args.min_score)

    if args.cmd == "stats":
        ext = sum(1 for e in g.edges if e.provenance == "extracted")
        print(f"{len(g.titles)} nodes, {len(g.edges)} edges "
              f"({ext} extracted, {len(g.edges) - ext} inferred)")
    elif args.cmd == "hubs":
        for node, d, de, di in god_nodes(g, top=args.top):
            print(f"{d:5d}  ({de} extracted / {di} inferred)  {_label(g, node)}")
    elif args.cmd == "path":
        src = _resolve_or_die(g, args.src)
        dst = _resolve_or_die(g, args.dst)
        chain = find_path(g, src, dst)
        if chain is None:
            print(f"No path between {_label(g, src)} and {_label(g, dst)}.")
            return 1
        print(_label(g, src))
        for e in chain:
            print(f"  --[{e.kind}: {e.rationale}]--> {_label(g, e.dst)}")
    elif args.cmd == "explain":
        node = _resolve_or_die(g, args.node)
        grouped = explain(g, node)
        print(_label(g, node))
        for prov in ("extracted", "inferred"):
            for e in grouped[prov][:15]:
                print(f"  [{prov}] {e.rationale} -> {_label(g, e.dst)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
