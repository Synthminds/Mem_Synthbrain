"""The full pipe — one consolidated Mem ops plan for EVERYTHING.

Builds a single replayable ops plan covering both knowledge layers:
- **Vault** — every note the Phase-1 manifest marks importing (`migrate` /
  `migrate-selective`), via the existing `plan_imports` → `execute_plan` path
  with an `OpRecordingMemClient` (so each op carries source_id, tags, target
  collection).
- **Wiki** — the synthesized layer (`wiki/`: index, SCHEMA, log, concept pages,
  entity pages), each page one upsert op into the wiki collection. This is the
  compounded second-brain artifact, not just raw notes.

The output (`mem-ops-full.json`) is the payload for "pipe everything into Mem":
the agent session (Mem MCP) or a keyed REST run replays it idempotently —
upsert-by-source_id means re-runs supersede instead of duplicating. No Mem
access is needed to BUILD the plan; building and replaying are deliberately
separate steps (dry-run discipline).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .frontmatter import parse_frontmatter
from .manifest import load_manifest
from .mem_ops import MemOp, OpRecordingMemClient, emit_ops
from .planner import execute_plan, plan_imports

WIKI_COLLECTION = "SynthBrain Wiki"


def _wiki_page_op(path: Path, root: Path) -> MemOp:
    rel = path.relative_to(root).as_posix()
    # Strip YAML frontmatter first — index.md/SCHEMA.md open with a `---` block,
    # and the naive "first non-empty line" would make the Mem title "---".
    meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    lines = body.splitlines()
    title = next((ln.lstrip("# ").strip() for ln in lines if ln.strip()), path.stem)
    # Tags: frontmatter `tags:` list first, else a body "Tags: #a #b" line.
    raw = meta.get("tags")
    tags = [str(t).lstrip("#") for t in raw] if isinstance(raw, list) else []
    if not tags:
        for ln in lines[:10]:
            if ln.startswith("Tags:"):
                tags = [t.lstrip("#") for t in ln.split()[1:] if t.startswith("#")]
                break
    return MemOp(kind="upsert", source_id=rel, title=title, body=body,
                 tags=tags, collection=WIKI_COLLECTION)


def wiki_ops(root: Path) -> list[MemOp]:
    """One upsert op per wiki page (index/SCHEMA/log first, then pages)."""
    wiki = root / "wiki"
    if not wiki.is_dir():
        return []
    ordered: list[Path] = []
    for name in ("index.md", "SCHEMA.md", "log.md"):
        p = wiki / name
        if p.exists():
            ordered.append(p)
    for sub in ("concepts", "entities"):
        d = wiki / sub
        if d.is_dir():
            ordered.extend(sorted(d.glob("*.md")))
    return [_wiki_page_op(p, root) for p in ordered]


def vault_ops(root: Path, manifest_path: Path, min_chars: int = 0) -> list[MemOp]:
    """Ops for every manifest-importing vault note (source_id = rel_path)."""
    manifest = load_manifest(manifest_path)
    plan = plan_imports(manifest, root, min_chars=min_chars)
    rec = OpRecordingMemClient()
    for pn in plan.planned:
        # Vault notes have no source_id frontmatter; the rel_path IS the stable id.
        pn.note.frontmatter.setdefault("source_id", pn.note.rel_path)
    execute_plan(plan, rec)
    return rec.ops


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.pipeline",
        description="Emit (and optionally replay) ONE consolidated Mem ops "
                    "plan: vault + wiki layers.")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--manifest", type=Path,
                   default=Path("🛰️ Mission Control/Migration/phase1-triage.json"))
    p.add_argument("--out", type=Path, default=Path("mem-ops-full.json"))
    p.add_argument("--min-chars", type=int, default=0)
    p.add_argument("--skip-vault", action="store_true")
    p.add_argument("--skip-wiki", action="store_true")
    p.add_argument("--replay", action="store_true",
                   help="REPLAY the emitted plan into Mem via REST (LIVE writes;"
                        " needs MEM_API_KEY + egress). Resumable via the ledger.")
    p.add_argument("--ledger", type=Path, default=Path(".mem-replay-ledger.json"))
    p.add_argument("--limit", type=int, default=0,
                   help="replay at most N new ops this run (0 = all)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ops: list[MemOp] = []
    n_vault = n_wiki = 0
    if not args.skip_vault:
        v = vault_ops(args.root, args.manifest, min_chars=args.min_chars)
        n_vault = len(v)
        ops.extend(v)
    if not args.skip_wiki:
        w = wiki_ops(args.root)
        n_wiki = len(w)
        ops.extend(w)
    emit_ops(args.out, ops)
    collections = sorted({op.collection for op in ops if op.collection})
    print(f"Full pipe plan → {args.out}")
    print(f"  vault ops: {n_vault}  ·  wiki ops: {n_wiki}  ·  total: {len(ops)}")
    print(f"  collections: {len(collections)}")
    for c in collections:
        print(f"    - {c}: {sum(1 for op in ops if op.collection == c)}")

    if not args.replay:
        print("Plan only — nothing written to Mem. Add --replay (needs "
              "MEM_API_KEY + egress to api.mem.ai) to pipe it in, resumably.")
        return 0

    from .mem_client import LiveMemClient
    from .mem_ops import replay_ops
    try:
        mem = LiveMemClient()
    except RuntimeError as exc:
        print(f"REPLAY BLOCKED: {exc}")
        return 3
    stats = replay_ops(ops, mem, args.ledger, limit=args.limit)
    print(f"Replay: {stats['replayed']} written, {stats['skipped']} already in "
          f"ledger, {stats['failed']} failed. Ledger: {args.ledger}")
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
