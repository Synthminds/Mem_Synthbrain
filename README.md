# SynthBrain

**A local-first ingestion pipeline that turns a scattered knowledge base into a
compounding, queryable second brain — stored in [Mem.ai](https://mem.ai) and
explorable as a 3D knowledge graph.**

SynthBrain reads thousands of markdown notes, classifies and de-duplicates them
against a typed ontology, synthesizes a maintained wiki layer on top (concept +
entity pages, knowledge-health lint), and imports the whole thing into Mem —
organized into collections, idempotently, without duplicates. New content keeps
flowing in through pluggable **source connectors** (Fieldy, Google Drive,
chat-history exports) running the same pipeline on a schedule.

Local-first and dependency-light: **Python stdlib + PyYAML only** — no
embeddings, no vector store, no recurring bill. Every write path is **dry-run by
default**.

```bash
python -m venv .venv && source .venv/bin/activate
pip install pyyaml
python -m importer.graph --manifest sample/manifest.json --root sample --html demo.html
open demo.html          # a 3D knowledge graph built from the bundled synthetic sample
```

---

## The two things worth looking at

### 1. The ingestion pipelines — `importer/sources/`, `importer/pipeline.py`

Every source flows into Mem through **two conduits**, both the same
`iter_items(since)` call:

- **Backfill** — one-time full history (`since=None`).
- **Live** — an opt-in recurring re-check that adds only what's new
  (`since=<cursor watermark>`).

The core is small and deliberately generic:

| Module | Role |
|---|---|
| `sources/base.py` | `SourceItem` normalized record + the `Source` protocol |
| `sources/cursor.py` | resumable two-axis cursor: an id-set (dedup) + a **frontier watermark** that only advances past fully-resolved items — an aborted run never loses or re-imports work |
| `sources/runner.py` | `run_source`: pull → enrich → plan → execute, tolerant of partial pulls |
| `sources/registry.py` | `sources.json` — per-source **mode** (backfill \| live) + **cadence** |
| `sources/fieldy.py`, `sources/gdrive.py` | reference connectors (API-pull and staged-file shapes) |
| `mem_client.py` | Mem v2 REST client (`POST /v2/notes`, `Bearer` auth, collection-on-create) |
| `mem_ops.py` | records a replayable, idempotent **upsert-by-source-id** plan (supersede, don't duplicate) |
| `ontology.py` | deterministic Tier-1 classifier: `NodeType`, PARA lifecycle, faceted tags applied at creation time |

```bash
python -m importer.sources add                 # register a source (asks: live? cadence?)
python -m importer.sources run <id> --backfill # dry-run plan by default
python -m importer.pipeline --replay           # pipe everything into Mem (resumable, idempotent)
```

Live Mem writes require an explicit flag plus a `MEM_API_KEY`.

### 2. The graph visualization — `importer/graph.py` + `templates/graph.html`

Notes rarely link to each other, so structure is *derived*: each note becomes a
TF-IDF vector and notes are connected by cosine similarity (top-K per node) —
pure stdlib, no embeddings, no API calls. The result is a self-contained 3D
force-directed viewer:

- nodes **colored by their Mem collection**, sized by length;
- click any node for its **connectivity** (degree, hub flag), its closest notes,
  and a click-through link to the note in Mem;
- a **redaction mode** strips every identifying string to opaque ids for safe
  public hosting.

```bash
python -m importer.graph --html graph.html --redact   # safe-to-publish build
python -m importer.control                             # local dashboard: graph + stats + controls
```

A redacted, self-contained sample viewer is in [`public/index.html`](./public/index.html).

---

## Architecture at a glance

```
sources (Fieldy · Google Drive · file drops · a note vault)
        │  iter_items(since)               ← backfill or live, one call
        ▼
   runner ── cursor (id-set + frontier watermark)   ← resumable, idempotent
        │
        ▼
   planner ── ontology.classify ── entities / MOC synthesis
        │
        ▼
   mem_client (v2 REST)  ·  mem_ops (replayable upsert plan)  →  Mem.ai collections
        │
        ├─►  wiki/  (LLM-Wiki layer: concept + entity pages, lint)
        └─►  graph.py → 3D similarity graph → dashboard / Command Center
```

## Design principles

- **Local-first, stdlib-only.** One runtime dependency (PyYAML).
- **Dry-run by default.** Every write path defaults to a plan; committing is
  explicit and gated.
- **Idempotent + resumable.** The frontier watermark means a killed run resumes
  exactly where it stopped and never duplicates.
- **Deterministic classification.** Tags are assigned at creation time from a
  typed ontology, so what lands in Mem is already organized.

## Try it

```bash
pip install pyyaml

# 1. build a 3D graph from the bundled synthetic sample
python -m importer.graph --manifest sample/manifest.json --root sample --html demo.html

# 2. see what an import WOULD do (dry-run — writes nothing)
python -m importer.sources run demo-notes --backfill   # (after: python -m importer.sources add)

# 3. run the tests (200+, offline, no network)
pip install -e ".[dev]" && pytest -q tests
```

`sample/` contains a handful of synthetic notes so every command above runs with
zero setup. Point `--root` / a manifest at your own markdown to run it for real.

## Layout

- [`importer/`](./importer/) — the connector codebase.
- [`importer/sources/`](./importer/sources/) — the multi-source ingestion framework.
- [`tests/`](./tests/) — unit tests (fast, offline).
- [`public/`](./public/) — the redacted, self-contained graph viewer.
- [`sample/`](./sample/) — synthetic notes + manifest for a zero-setup demo.

---

*Built with the [Claude Autonomy Kit](https://claude.com/claude-code). Ontology
and the LLM-Wiki maintenance layer are the project's own; the connector core is
stdlib-only by design.*
