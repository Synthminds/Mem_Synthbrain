"""Command-line entry point for the SynthBrain → Mem.ai importer.

Dry-run is the DEFAULT. A real run requires --commit, and even then the live
Mem client is not wired yet (it raises), so --commit currently fails loudly by
design rather than writing unreviewed content.

Examples:
    python -m importer --pilot                  # dry-run the Phase 2 pilot
    python -m importer --subtree "04 - 🤖 Prompts"
    python -m importer                          # dry-run the whole manifest
    python -m importer --commit                 # (blocked until Mem MCP is wired)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .manifest import ManifestError, load_manifest
from .mem_client import DryRunMemClient, LiveMemClient
from .planner import ImportPlan, execute_plan, plan_imports

# This standalone repo ships a synthetic `sample/` corpus + manifest so every
# command runs with zero setup. Point --root / --manifest at your own markdown
# to run it for real.
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "sample"
DEFAULT_MANIFEST = DEFAULT_ROOT / "manifest.json"

log = logging.getLogger("importer")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="importer", description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                   help="Path to phase1-triage.json")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                   help="Vault root (defaults to repo root)")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--subtree", help="Limit to a single manifest subtree path")
    sel.add_argument("--pilot", action="store_true",
                     help="Limit to the manifest's pilot subtree")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=True,
                      help="Log intended writes only (DEFAULT)")
    mode.add_argument("--commit", dest="dry_run", action="store_false",
                      help="Perform real Mem writes (blocked: Mem MCP not wired)")
    p.add_argument("--limit", type=int, default=0,
                   help="Cap planned notes (0 = no cap); useful for spot checks")
    p.add_argument("--min-chars", type=int, default=0,
                   help="Prune thin stubs (< N body chars) in migrate-selective "
                        "subtrees only (0 = no pruning)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="List every planned note")
    return p


def _print_report(plan: ImportPlan, dry_run: bool, results: dict[str, int],
                  verbose: bool) -> None:
    mode = "DRY RUN — no Mem writes" if dry_run else "COMMIT"
    print(f"\n=== SynthBrain importer • {mode} ===")
    print(f"Planned notes: {plan.planned_count}")

    by_col = plan.counts_by_collection()
    if by_col:
        print("\nBy target collection:")
        for col, n in sorted(by_col.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {n:>5}  {col}")

    if plan.pruned_count:
        print(f"\nPruned thin stubs (selective, < min-chars): {plan.pruned_count}")

    if plan.skipped:
        print("\nSkipped subtrees:")
        for s in plan.skipped:
            print(f"  [{s.disposition}] {s.path} ({s.md} md) — {s.reason}")

    if verbose and plan.planned:
        print("\nPlanned notes:")
        for pn in plan.planned:
            print(f"  → {pn.note.target_collection} :: {pn.note.title}")
            print(f"      tags: {', '.join(pn.note.tags)}")

    print(f"\nResult: created={results['created']} updated={results['updated']} "
          f"total={results['total']}")
    if dry_run:
        print("Nothing was written. Re-run with --commit once Mem MCP is wired.\n")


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

    log.info("Manifest v%s (status=%s), %d subtrees",
             manifest.version, manifest.status, len(manifest.subtrees))

    try:
        plan = plan_imports(
            manifest, args.root, only=args.subtree, pilot=args.pilot,
            min_chars=args.min_chars,
        )
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    if args.limit and len(plan.planned) > args.limit:
        log.info("Capping planned notes from %d to %d (--limit)",
                 len(plan.planned), args.limit)
        plan.planned = plan.planned[: args.limit]

    if args.dry_run:
        client = DryRunMemClient()
    else:
        # LiveMemClient needs MEM_API_KEY; without it (e.g. in CI) it raises.
        try:
            client = LiveMemClient()  # type: ignore[assignment]
        except (NotImplementedError, RuntimeError) as exc:
            log.error("%s", exc)
            return 3

    results = execute_plan(plan, client)
    _print_report(plan, args.dry_run, results, args.verbose)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
