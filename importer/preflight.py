"""Pre-flight cleanup and analysis for the vault, ahead of Phase 2 import.

Two kinds of operation:
  * SAFE MUTATION (opt-in via --apply): fix the `.md.md` double-extension files
    flagged in the triage manifest. Collision-safe; reversible via git.
  * ANALYSIS ONLY (never mutates): inventory attachments and `.canvas` files,
    and find orphaned attachments / broken embeds. Attachment *flattening and
    re-linking* happen during import (per CLAUDE.md), not here — this module
    only surfaces what the import pass will need to handle.

Usage:
    python -m importer.preflight                 # report only (no changes)
    python -m importer.preflight --apply          # also perform .md.md renames
    python -m importer.preflight --root PATH
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Folders that hold binaries rather than notes.
ATTACHMENT_DIRS = {"attachments", "_attachments"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"}
BINARY_EXTS = IMAGE_EXTS | {".pdf", ".m4a", ".mp3", ".rar", ".zip", ".canvas"}

# Obsidian embed/link forms + standard markdown image/link.
_WIKI_REF = re.compile(r"!?\[\[([^\]|#]+)")          # [[name]] / ![[name]]
_MD_REF = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")      # [alt](path) / ![alt](path)
_URL_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://|^(?:mailto|data):", re.IGNORECASE)


def _is_hidden(rel: Path) -> bool:
    """True if any path segment is a hidden/dotted dir (.git, .agents, …)."""
    return any(seg.startswith(".") for seg in rel.parts)


@dataclass
class Rename:
    old: Path
    new: Path
    applied: bool = False
    skipped_reason: str = ""


@dataclass
class AttachmentReport:
    by_ext: dict[str, int] = field(default_factory=dict)
    folders: list[str] = field(default_factory=list)
    total: int = 0
    orphans: list[str] = field(default_factory=list)
    broken_refs: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# .md.md double-extension fix
# --------------------------------------------------------------------------- #
def find_double_extension(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.md.md")
        if p.is_file() and not _is_hidden(p.relative_to(root))
    )


def plan_renames(paths: list[Path]) -> list[Rename]:
    """Plan `foo.md.md` -> `foo.md`, skipping any that would collide."""
    renames: list[Rename] = []
    for p in paths:
        target = p.with_name(p.name[: -len(".md")])  # strip ONE trailing .md
        if target.exists():
            renames.append(Rename(old=p, new=target, skipped_reason="target exists"))
        else:
            renames.append(Rename(old=p, new=target))
    return renames


def apply_renames(renames: list[Rename]) -> list[Rename]:
    for r in renames:
        if r.skipped_reason:
            continue
        r.old.rename(r.new)
        r.applied = True
    return renames


# --------------------------------------------------------------------------- #
# Attachment / canvas analysis (read-only)
# --------------------------------------------------------------------------- #
def _iter_attachment_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if _is_hidden(p.relative_to(root)):
            continue
        if p.suffix.lower() in BINARY_EXTS:
            yield p


def _collect_references(root: Path) -> set[str]:
    """Basenames referenced by any markdown note (embeds + links)."""
    refs: set[str] = set()
    for md in root.rglob("*.md"):
        if _is_hidden(md.relative_to(root)):
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in _WIKI_REF.finditer(text):
            refs.add(Path(m.group(1).strip()).name)
        for m in _MD_REF.finditer(text):
            target = m.group(1).split(" ")[0].strip()  # drop optional "title"
            if _URL_SCHEME.match(target):
                continue  # external URL, not a local attachment
            refs.add(Path(target).name)
    return refs


def analyze_attachments(root: Path) -> AttachmentReport:
    rep = AttachmentReport()
    files = list(_iter_attachment_files(root))
    rep.total = len(files)
    folders: set[str] = set()
    names: set[str] = set()
    for f in files:
        ext = f.suffix.lower()
        rep.by_ext[ext] = rep.by_ext.get(ext, 0) + 1
        names.add(f.name)
        for part in f.relative_to(root).parts[:-1]:
            if part.lower() in ATTACHMENT_DIRS:
                folders.add(str(f.parent.relative_to(root)))
    rep.folders = sorted(folders)

    refs = _collect_references(root)
    # Orphans: attachment files never referenced by name in any note.
    rep.orphans = sorted(n for n in names if n not in refs)
    # Broken: referenced names that look like attachments but have no file.
    ref_attachments = {r for r in refs if Path(r).suffix.lower() in BINARY_EXTS}
    rep.broken_refs = sorted(r for r in ref_attachments if r not in names)
    return rep


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="importer.preflight", description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--apply", action="store_true",
                   help="Perform the .md.md renames (default: report only)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root: Path = args.root

    print("=== Pre-flight: .md.md double extensions ===")
    doubles = find_double_extension(root)
    renames = plan_renames(doubles)
    print(f"Found {len(doubles)} file(s).")
    for r in renames:
        if r.skipped_reason:
            print(f"  SKIP  {r.old.name}  ({r.skipped_reason})")
        else:
            print(f"  {'RENAMED' if args.apply else 'would rename'}: "
                  f"{r.old.name} -> {r.new.name}")
    if args.apply:
        apply_renames(renames)
        done = sum(1 for r in renames if r.applied)
        print(f"Applied {done} rename(s).")
    elif doubles:
        print("(report only — pass --apply to perform renames)")

    print("\n=== Pre-flight: attachments & canvas (analysis only) ===")
    rep = analyze_attachments(root)
    print(f"Total attachment/binary files: {rep.total}")
    for ext, n in sorted(rep.by_ext.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {n:>5}  {ext}")
    print(f"Attachment folders: {len(rep.folders)}")
    print(f"Orphaned attachments (unreferenced): {len(rep.orphans)}")
    print(f"Broken embeds (referenced, missing file): {len(rep.broken_refs)}")
    print("\nNote: attachment flattening + re-linking happen during import, "
          "and .canvas rendering needs the Obsidian CLI (deferred).")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
