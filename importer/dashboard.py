"""Dashboard — a self-contained view of the ingested SynthBrain wiki.

Renders one theme-aware, dependency-free HTML page summarizing the compounded
wiki: stat tiles (notes / concepts / entities / lint findings), notes by area
and type, the top concept areas and entities, and the knowledge-health report.
Pure `render_dashboard()` core (testable); the CLI loads the vault, runs the
ingest + lint, and writes `dashboard.html`.

Private by design: the page embeds real note/area names, so it is NOT the public
Vercel surface (that stays redacted) — it is a local artifact you open yourself.
"""
# ruff: noqa: E501  — HTML/CSS template module; long style/markup lines are
# intentional and clearer unwrapped.

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

from .kgraph import build_kgraph, god_nodes
from .lint import LintReport, _load_docs, lint
from .wiki import WikiBuild, build_wiki

_CSS = """
:root{--bg:#faf9f6;--fg:#1a1a1a;--muted:#6b6b6b;--card:#fff;--line:#e6e3dc;
--accent:#b5502e;--accent2:#2e6b5e;--warn:#b58a2e}
@media (prefers-color-scheme:dark){:root{--bg:#16150f;--fg:#ece8df;--muted:#9a958a;
--card:#211f18;--line:#332f26;--accent:#e08a5f;--accent2:#5fbfa9;--warn:#e0b85f}}
:root[data-theme=dark]{--bg:#16150f;--fg:#ece8df;--muted:#9a958a;--card:#211f18;
--line:#332f26;--accent:#e08a5f;--accent2:#5fbfa9;--warn:#e0b85f}
:root[data-theme=light]{--bg:#faf9f6;--fg:#1a1a1a;--muted:#6b6b6b;--card:#fff;
--line:#e6e3dc;--accent:#b5502e;--accent2:#2e6b5e;--warn:#b58a2e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:2.4rem 1.2rem 4rem}
h1{font-family:Georgia,serif;font-size:2rem;margin:0 0 .2rem}
.sub{color:var(--muted);margin:0 0 2rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
gap:1rem;margin-bottom:2.4rem}
.tile{background:var(--card);border:1px solid var(--line);border-radius:14px;
padding:1.1rem 1.2rem}
.tile .n{font-size:2rem;font-weight:700;font-family:Georgia,serif}
.tile .l{color:var(--muted);font-size:.82rem;text-transform:uppercase;
letter-spacing:.04em}
h2{font-family:Georgia,serif;font-size:1.25rem;margin:2.2rem 0 .8rem;
border-bottom:1px solid var(--line);padding-bottom:.3rem}
.row{display:flex;align-items:center;gap:.7rem;margin:.28rem 0;font-size:.94rem}
.row .lab{flex:0 0 42%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar{flex:1;height:9px;background:var(--line);border-radius:6px;overflow:hidden}
.bar>i{display:block;height:100%;background:var(--accent)}
.bar.g>i{background:var(--accent2)}.bar.w>i{background:var(--warn)}
.row .v{flex:0 0 3.5rem;text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:2rem}
@media(max-width:720px){.grid2{grid-template-columns:1fr}.row .lab{flex-basis:52%}}
.tag{font:600 .72rem/1 ui-monospace,monospace;color:var(--accent2)}
.foot{color:var(--muted);font-size:.85rem;margin-top:3rem;border-top:1px solid var(--line);
padding-top:1rem}
a{color:var(--accent)}
"""


def _bar(label: str, value: int, total: int, cls: str = "",
         title: str | None = None) -> str:
    pct = 0 if total <= 0 else round(100 * value / total)
    return (f'<div class="row"><span class="lab" title="{html.escape(title or label)}">'
            f'{html.escape(label)}</span><span class="bar {cls}">'
            f'<i style="width:{pct}%"></i></span>'
            f'<span class="v">{value}</span></div>')


def _tile(n: int | str, label: str) -> str:
    return f'<div class="tile"><div class="n">{n}</div><div class="l">{label}</div></div>'


def render_dashboard(
    build: WikiBuild,
    report: LintReport,
    *,
    generated: str,
    hubs: list[tuple[str, int, int, int]] | None = None,
) -> str:
    total = build.scanned or 1
    tiles = "".join([
        _tile(f"{build.scanned:,}", "notes ingested"),
        _tile(len(build.concepts), "concept areas"),
        _tile(len(build.entities), "entities"),
        _tile(f"{len(report.findings):,}", "lint findings"),
    ])
    areas = "".join(_bar(a, n, total) for a, n in
                    sorted(build.folder_counts.items(), key=lambda kv: -kv[1])[:10])
    tmax = max(build.type_counts.values(), default=1)
    types = "".join(_bar(f"#type/{t}", n, tmax, "g") for t, n in
                    sorted(build.type_counts.items(), key=lambda kv: -kv[1]))
    cmax = max((len(c.members) for c in build.concepts), default=1)
    concepts = "".join(_bar(c.title, len(c.members), cmax) for c in build.concepts[:15])
    ents = "".join(_bar(f"{e.name}", len(e.sources), max(
        (len(x.sources) for x in build.entities), default=1), "g")
        for e in build.entities[:15])
    lc = report.by_category()
    lmax = max(lc.values(), default=1)
    lintrows = "".join(_bar(c, n, lmax, "w") for c, n in
                       sorted(lc.items(), key=lambda kv: -kv[1]))
    hub_html = ""
    if hubs:
        hmax = max((d for _n, d, _e, _i in hubs), default=1)
        rows = "".join(
            _bar(n.rsplit("/", 1)[-1].removesuffix(".md"), d, hmax, title=n)
            for n, d, _e, _i in hubs)
        hub_html = (
            '<h2>Most-connected notes (god nodes)</h2>'
            '<p class="sub">Degree-ranked hubs — the vault\'s de-facto MOCs. '
            'Trace any arc with <code>python -m importer.kgraph path A B</code>.</p>'
            + rows)
    return f"""<div class="wrap">
<h1>SynthBrain</h1>
<p class="sub">Compounded second-brain wiki · <span class="tag">ingest · query · lint</span> · generated {html.escape(generated)}</p>
<div class="tiles">{tiles}</div>
<div class="grid2">
<div><h2>Notes by area</h2>{areas}</div>
<div><h2>Notes by type</h2>{types}</div>
</div>
<div class="grid2">
<div><h2>Top concept areas</h2>{concepts}</div>
<div><h2>Most-referenced entities</h2>{ents or '<p class="sub">none above threshold</p>'}</div>
</div>
{hub_html}
<h2>Knowledge health (lint)</h2>{lintrows}
<p class="foot">Local artifact — embeds real note names, so not the public deploy.
Regenerate with <code>python -m importer.dashboard</code>. The RAG chatbot
(<code>importer/chat.py</code>) answers over this wiki once an LLM key is set;
the 3D similarity graph is <code>public/index.html</code> (redacted).</p>
</div>"""


def _page(body: str) -> str:
    return (f"<!doctype html><html><head><meta charset=utf-8>"
            f"<meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>SynthBrain Dashboard</title><style>{_CSS}</style></head>"
            f"<body>{body}</body></html>")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.dashboard",
        description="Render a self-contained dashboard of the ingested wiki.",
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("dashboard.html"))
    p.add_argument("--generated", default="just now")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    docs = [d for d in _load_docs(args.root) if not d.id.startswith("wiki/")]
    build = build_wiki(docs)
    report = lint(docs)
    hubs = god_nodes(build_kgraph(docs), top=12)
    args.out.write_text(_page(render_dashboard(build, report,
                                               generated=args.generated,
                                               hubs=hubs)),
                        encoding="utf-8")
    print(f"Dashboard → {args.out} ({build.scanned} notes, "
          f"{len(build.concepts)} concepts, {len(build.entities)} entities, "
          f"{len(report.findings)} lint findings)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
