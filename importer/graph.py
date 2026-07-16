"""Build a 3D knowledge-graph (nodes = notes, arcs = computed similarity).

The vault has no `[[wiki-links]]`, so edges cannot come from explicit links.
Instead we derive them: each note becomes a TF-IDF vector over its title+body,
and we connect notes whose cosine similarity is high. This is pure stdlib — no
embeddings, no API calls, no new dependencies (and therefore no recurring bill).

The output is a `graph.json` ({nodes, links, meta}) and, optionally, a
self-contained HTML viewer with that data embedded. Writes nothing to Mem.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .cli import DEFAULT_MANIFEST, DEFAULT_ROOT
from .manifest import ManifestError, load_manifest
from .planner import ImportPlan, plan_imports

log = logging.getLogger("importer.graph")

TEMPLATE = Path(__file__).resolve().parent / "templates" / "graph.html"
DATA_TOKEN = "__GRAPH_DATA__"  # placeholder in the template

# Tiny English stopword list — enough to stop function words dominating TF-IDF
# without pulling in a dependency. Domain terms stay; "the/and/of" go.
STOPWORDS = frozenset("""
a an and are as at be by for from has have i in is it its of on or that the to
was were will with this these those we you your our they their he she them but
not no so if then than too very can will just about into over under out up down
""".split())

TOKEN_RE = re.compile(r"[a-z][a-z0-9'-]{2,}")  # 3+ char alphanumeric tokens


@dataclass
class GraphNode:
    id: str
    title: str
    group: str
    disposition: str
    collection: str | None
    tags: list[str]
    chars: int
    mem_id: str | None = None       # Mem note UUID, joined from the replay ledger


@dataclass
class GraphLink:
    source: str
    target: str
    value: float


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords and very short tokens removed."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def tfidf_vectors(docs: list[list[str]]) -> list[dict[str, float]]:
    """L2-normalized TF-IDF sparse vectors for a list of tokenized docs.

    idf uses the smoothed `log(N / df) + 1` form; vectors are unit length so a
    plain dot product is cosine similarity.
    """
    n = len(docs)
    df: dict[str, int] = defaultdict(int)
    for tokens in docs:
        for term in set(tokens):
            df[term] += 1
    idf = {term: math.log(n / d) + 1.0 for term, d in df.items()}

    vectors: list[dict[str, float]] = []
    for tokens in docs:
        if not tokens:
            vectors.append({})
            continue
        tf: dict[str, int] = defaultdict(int)
        for term in tokens:
            tf[term] += 1
        vec = {term: (count / len(tokens)) * idf[term] for term, count in tf.items()}
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm:
            vec = {term: w / norm for term, w in vec.items()}
        vectors.append(vec)
    return vectors


def similarity_edges(
    vectors: list[dict[str, float]],
    k: int = 6,
    min_score: float = 0.08,
    max_df_ratio: float = 0.4,
) -> list[tuple[int, int, float]]:
    """Top-K cosine-similarity edges per node via an inverted index.

    An edge survives if it is in EITHER endpoint's top-K (so the graph is not
    artificially sparse), is above `min_score`, and is returned once (undirected,
    i<j). Terms appearing in more than `max_df_ratio` of docs are skipped — they
    are stopword-like and would dominate the O(df^2) pair accumulation.
    """
    n = len(vectors)
    df_cap = max(2, int(max_df_ratio * n))

    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, vec in enumerate(vectors):
        for term, w in vec.items():
            postings[term].append((i, w))

    pair_score: dict[tuple[int, int], float] = defaultdict(float)
    for plist in postings.values():
        if len(plist) < 2 or len(plist) > df_cap:
            continue
        for a in range(len(plist)):
            ia, wa = plist[a]
            for b in range(a + 1, len(plist)):
                ib, wb = plist[b]
                key = (ia, ib) if ia < ib else (ib, ia)
                pair_score[key] += wa * wb

    # Per-node candidate lists, then keep each node's top-K.
    neighbors: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for (i, j), score in pair_score.items():
        if score < min_score:
            continue
        neighbors[i].append((score, j))
        neighbors[j].append((score, i))

    kept: dict[tuple[int, int], float] = {}
    for node, cands in neighbors.items():
        cands.sort(reverse=True)
        for score, other in cands[:k]:
            key = (node, other) if node < other else (other, node)
            kept[key] = score

    return sorted(
        ((i, j, round(s, 4)) for (i, j), s in kept.items()),
        key=lambda e: e[2],
        reverse=True,
    )


def build_graph(
    plan: ImportPlan, k: int = 6, min_score: float = 0.08, scope: str = "all"
) -> dict:
    """Turn an import plan into a {meta, nodes, links} graph dict."""
    notes = [pn.note for pn in plan.planned]
    nodes = [
        GraphNode(
            id=note.rel_path,
            title=note.title,
            group=note.rel_path.split("/", 1)[0],
            disposition=note.disposition,
            collection=note.target_collection,
            tags=note.tags,
            chars=len(note.body),
        )
        for note in notes
    ]
    docs = [tokenize(f"{note.title}\n{note.body}") for note in notes]
    vectors = tfidf_vectors(docs)
    edges = similarity_edges(vectors, k=k, min_score=min_score)
    links = [
        GraphLink(source=nodes[i].id, target=nodes[j].id, value=s)
        for i, j, s in edges
    ]

    return {
        "meta": {
            "generated": datetime.now(UTC).isoformat(timespec="seconds"),
            "scope": scope,
            "node_count": len(nodes),
            "link_count": len(links),
            "k": k,
            "min_score": min_score,
            "edge_basis": "tfidf-cosine",
        },
        "nodes": [vars(node) for node in nodes],
        "links": [vars(link) for link in links],
    }


def redact_graph(graph: dict) -> dict:
    """Strip every vault-identifying string so the graph is safe to publish.

    Note titles, tags, target collections, and the path-based `id` (which can
    contain client names, e.g. `…/Clients/<name>/…`) are all removed. Only opaque
    ids (`n0042`), the top-level PARA group used for coloring, the disposition,
    and the size survive. Edges keep their quality: they were computed from the
    real title+body in `build_graph`, and are only relabelled here.
    """
    id_map = {n["id"]: f"n{i:04d}" for i, n in enumerate(graph["nodes"])}
    nodes = [
        {
            "id": id_map[n["id"]],
            "title": id_map[n["id"]],
            "group": n["group"],
            "disposition": n["disposition"],
            "chars": n["chars"],
        }
        for n in graph["nodes"]
    ]
    links = [
        {
            "source": id_map[e["source"]],
            "target": id_map[e["target"]],
            "value": e["value"],
        }
        for e in graph["links"]
    ]
    meta = dict(graph["meta"])
    meta["redacted"] = True
    return {"meta": meta, "nodes": nodes, "links": links}


def attach_mem_ids(
    graph: dict, ledger_path: Path,
    mem_url_template: str = "https://mem.ai/notes/{id}",
) -> int:
    """Join each node to its Mem note id via the replay ledger (source_id → id).

    Mutates the graph in place: sets `node["mem_id"]` where a match exists and
    records `meta["mem_url_template"]` so the viewer can build "Open in Mem"
    links. Returns the number of nodes matched. No-op when the ledger is absent.
    """
    graph["meta"]["mem_url_template"] = mem_url_template
    if not ledger_path.exists():
        return 0
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    matched = 0
    for node in graph["nodes"]:
        note_id = ledger.get(node["id"])
        if note_id and not str(note_id).startswith("FAILED"):
            node["mem_id"] = note_id
            matched += 1
    return matched


def render_html(graph: dict) -> str:
    """Embed the graph JSON into the viewer template -> self-contained HTML."""
    if not TEMPLATE.exists():
        raise FileNotFoundError(f"Viewer template missing: {TEMPLATE}")
    template = TEMPLATE.read_text(encoding="utf-8")
    # Escape `<` so a note title containing `</script>` can't break out.
    payload = json.dumps(graph, ensure_ascii=False).replace("<", "\\u003c")
    return template.replace(DATA_TOKEN, payload)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.graph",
        description="Build a 3D similarity graph of the vault (no Mem writes).",
    )
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--subtree", help="Limit to a single manifest subtree path")
    sel.add_argument("--pilot", action="store_true", help="Limit to the pilot subtree")
    p.add_argument("--out", type=Path, default=Path("synthbrain-graph.json"),
                   help="Where to write graph.json")
    p.add_argument("--html", type=Path, default=None,
                   help="Also write a self-contained HTML viewer to this path")
    p.add_argument("-k", "--neighbors", type=int, default=6,
                   help="Max similarity edges kept per node")
    p.add_argument("--min-score", type=float, default=0.08,
                   help="Minimum cosine similarity for an edge")
    p.add_argument("--redact", action="store_true",
                   help="Strip titles/tags/paths -> opaque ids (safe to publish)")
    p.add_argument("--ledger", type=Path, default=None,
                   help="Replay ledger to join node -> Mem note id (enables "
                        "'Open in Mem' links; ignored with --redact)")
    p.add_argument("--mem-url-template", default="https://mem.ai/notes/{id}",
                   help="URL template for a Mem note ({id} = note UUID)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        manifest = load_manifest(args.manifest)
    except ManifestError as exc:
        log.error("Manifest error: %s", exc)
        return 2

    scope = "pilot" if args.pilot else (args.subtree or "all")
    try:
        plan = plan_imports(manifest, args.root, only=args.subtree, pilot=args.pilot)
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    graph = build_graph(plan, k=args.neighbors, min_score=args.min_score, scope=scope)
    if args.redact:
        graph = redact_graph(graph)      # public: no titles, no Mem ids
    elif args.ledger is not None:
        matched = attach_mem_ids(graph, args.ledger, args.mem_url_template)
        log.info("Joined %d/%d nodes to Mem note ids via %s",
                 matched, graph["meta"]["node_count"], args.ledger)
    args.out.write_text(
        json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("Wrote %s — %d nodes, %d links (scope=%s%s)",
             args.out, graph["meta"]["node_count"], graph["meta"]["link_count"],
             scope, ", redacted" if args.redact else "")

    if args.html:
        args.html.write_text(render_html(graph), encoding="utf-8")
        log.info("Wrote self-contained viewer %s", args.html)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
