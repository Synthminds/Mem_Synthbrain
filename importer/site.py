"""Build a static, hostable SynthBrain hub — the Command Center's *view* layer.

`control.py` is the LOCAL control plane: it runs commands (ingest, the live Mem
replay), so it can only ever be a local server. This module produces the part
that CAN be hosted: a single self-contained `site/` bundle —

- `index.html`  — the hub: neural graph + dashboard side by side, a Mem
  launcher, and live header stats. Pure layout over same-origin iframes.
- `graph.html`  — the rich 3D graph (real titles, Mem-category colors, and
  click-through `Open in Mem` links joined from the replay ledger).
- `dashboard.html` — the ingest/lint stats view.

Everything here embeds real note titles + client names, so the bundle is
PRIVATE by design: `site/` is gitignored, and the deploy path (`scripts/
deploy-site.sh`) pushes it to a Vercel project with Deployment Protection on —
client content never enters git and the URL is login-gated. The public,
redacted graph in `public/` is unaffected.
"""
# ruff: noqa: E501  — HTML/CSS template lines are intentionally long/unwrapped.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .dashboard import _page as _dash_page
from .dashboard import render_dashboard
from .graph import attach_mem_ids, build_graph, render_html
from .kgraph import build_kgraph, god_nodes
from .lint import _load_docs, lint
from .manifest import load_manifest
from .planner import plan_imports
from .wiki import build_wiki

HUB = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>SynthBrain — Command Center</title>
<style>
:root{{--bg:#0a0c14;--fg:#e7ecf5;--muted:#8b98b5;--card:#121728;--line:#232a40;
--accent:#7aa2ff;--accent2:#6ee7b7}}
*{{box-sizing:border-box}}
body{{margin:0;height:100vh;display:flex;flex-direction:column;background:var(--bg);
color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
header{{display:flex;align-items:center;gap:1rem;padding:.55rem 1.1rem;
border-bottom:1px solid var(--line)}}
header h1{{font:700 1.05rem Georgia,serif;margin:0}}
header .stat{{color:var(--muted);font-size:.85rem}}
header .stat b{{color:var(--accent2);font-variant-numeric:tabular-nums}}
header .sp{{flex:1}}
button,a.btn{{background:transparent;border:1px solid var(--line);color:var(--fg);
border-radius:8px;padding:.35rem .8rem;font:inherit;font-size:.82rem;cursor:pointer;
text-decoration:none}}
a.btn:hover{{border-color:var(--accent)}}
#grid{{flex:1;display:grid;grid-template-columns:1.35fr 1fr;gap:8px;padding:8px;min-height:0}}
.panel{{background:var(--card);border:1px solid var(--line);border-radius:12px;
display:flex;flex-direction:column;min-height:0;overflow:hidden}}
.panel .bar{{padding:.4rem .8rem;border-bottom:1px solid var(--line);font-weight:600;
font-size:.82rem;display:flex;align-items:center;gap:.5rem}}
.panel .bar .sp{{flex:1}}
iframe{{border:0;width:100%;height:100%;flex:1;background:#0a0c14}}
.rightcol{{display:flex;flex-direction:column;gap:8px;min-height:0}}
.mem{{flex:0 0 auto}}
.mem .bar{{border-bottom:1px solid var(--line)}}
.mem .body{{padding:.7rem .8rem;color:var(--muted);font-size:.85rem;
display:flex;align-items:center;gap:.8rem;flex-wrap:wrap}}
.dash{{flex:1;min-height:0}}
</style></head><body>
<header>
  <h1>🧠 SynthBrain — Command Center</h1>
  <span class="stat"><b>{notes}</b> notes · <b>{cols}</b> collections ·
    <b>{concepts}</b> concepts · <b>{entities}</b> entities</span>
  <span class="sp"></span>
  <span class="stat">generated {generated} · private</span>
</header>
<div id="grid">
  <div class="panel">
    <div class="bar">Neural view <span class="sp"></span>
      <span class="stat">click a node → Open in Mem</span></div>
    <iframe src="graph.html" title="3D knowledge graph"></iframe>
  </div>
  <div class="rightcol">
    <div class="panel mem">
      <div class="bar">Mem.ai <span class="sp"></span>
        <a class="btn" href="https://mem.ai/notes" target="_blank" rel="noopener">
          Open Mem workspace ↗</a></div>
      <div class="body">Your knowledge lives in Mem across {cols} collections.
        Graph nodes link straight to their notes.</div>
    </div>
    <div class="panel dash">
      <div class="bar">Knowledge dashboard</div>
      <iframe src="dashboard.html" title="dashboard"></iframe>
    </div>
  </div>
</div></body></html>"""


def build_hub_html(*, notes: int, cols: int, concepts: int, entities: int,
                   generated: str) -> str:
    """Assemble the hub page (pure — no I/O). Iframes point at sibling files."""
    return HUB.format(notes=f"{notes:,}", cols=cols, concepts=concepts,
                      entities=entities, generated=generated)


def build_site(
    root: Path, out: Path, manifest: Path, ledger: Path | None,
    mem_url_template: str, generated: str,
) -> dict:
    """Write the hostable bundle (index + graph + dashboard) into `out`."""
    out.mkdir(parents=True, exist_ok=True)

    # Rich graph (real titles + Mem-category colors + note links).
    plan = plan_imports(load_manifest(manifest), root)
    graph = build_graph(plan)
    if ledger is not None:
        attach_mem_ids(graph, ledger, mem_url_template)
    (out / "graph.html").write_text(render_html(graph), encoding="utf-8")

    # Dashboard + wiki/lint stats (exclude the generated wiki/ from re-ingest).
    docs = [d for d in _load_docs(root) if not d.id.startswith("wiki/")]
    wiki = build_wiki(docs)
    report = lint(docs)
    hubs = god_nodes(build_kgraph(docs), top=12)
    (out / "dashboard.html").write_text(
        _dash_page(render_dashboard(wiki, report, generated=generated, hubs=hubs)),
        encoding="utf-8")

    cols = len({c for n in graph["nodes"] if (c := n.get("collection"))})
    (out / "index.html").write_text(
        build_hub_html(notes=graph["meta"]["node_count"], cols=cols,
                       concepts=len(wiki.concepts), entities=len(wiki.entities),
                       generated=generated),
        encoding="utf-8")
    return {"nodes": graph["meta"]["node_count"], "collections": cols,
            "concepts": len(wiki.concepts), "entities": len(wiki.entities)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.site",
        description="Build the hostable SynthBrain hub bundle (private).")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("site"))
    p.add_argument("--manifest", type=Path,
                   default=Path("🛰️ Mission Control/Migration/phase1-triage.json"))
    p.add_argument("--ledger", type=Path, default=Path(".mem-replay-ledger.json"))
    p.add_argument("--mem-url-template", default="https://mem.ai/notes/{id}")
    p.add_argument("--generated", default="just now")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ledger = args.ledger if args.ledger.exists() else None
    stats = build_site(args.root, args.out, args.manifest, ledger,
                       args.mem_url_template, args.generated)
    print(f"Built hub bundle → {args.out}/  "
          f"({stats['nodes']} nodes, {stats['collections']} collections, "
          f"{stats['concepts']} concepts, {stats['entities']} entities)")
    print("  files: index.html · graph.html · dashboard.html")
    print(f"  preview locally: open {args.out}/index.html")
    if ledger is None:
        print("  note: no ledger found — nodes have no 'Open in Mem' links yet.")
    print("  deploy (private): scripts/deploy-site.sh")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
