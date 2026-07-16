"""Build an import plan from the manifest, and execute it via a MemClient."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .manifest import Manifest, Subtree
from .mem_client import MemClient
from .notes import Note, build_note, discover_notes


@dataclass
class PlannedNote:
    note: Note
    subtree_path: str


@dataclass
class SkippedSubtree:
    path: str
    disposition: str
    reason: str
    md: int


@dataclass
class ImportPlan:
    planned: list[PlannedNote] = field(default_factory=list)
    skipped: list[SkippedSubtree] = field(default_factory=list)
    # Notes dropped by selective pruning (thin stubs), kept for the report.
    pruned_thin: list[str] = field(default_factory=list)

    @property
    def planned_count(self) -> int:
        return len(self.planned)

    @property
    def pruned_count(self) -> int:
        return len(self.pruned_thin)

    def counts_by_collection(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for pn in self.planned:
            key = pn.note.target_collection or "(none)"
            out[key] = out.get(key, 0) + 1
        return out


def plan_imports(
    manifest: Manifest,
    root: Path,
    only: str | None = None,
    pilot: bool = False,
    min_chars: int = 0,
) -> ImportPlan:
    """Walk importing subtrees and build the list of intended note creations.

    `only` restricts to a single subtree path; `pilot` restricts to the
    manifest's pilot subtree. Non-importing dispositions are recorded as
    skipped with a reason (so a dry-run report shows the full picture).

    `min_chars` enables migrate-selective pruning: in `migrate-selective`
    subtrees only, notes whose body is shorter than `min_chars` are treated as
    thin stubs and pruned (recorded in `plan.pruned_thin`). Plain `migrate`
    subtrees are never pruned — they import in full.
    """
    plan = ImportPlan()

    selected: list[Subtree]
    if pilot:
        p = manifest.pilot()
        selected = [p] if p else []
    elif only:
        s = manifest.by_path(only)
        if s is None:
            raise ValueError(f"No subtree in manifest with path: {only!r}")
        selected = [s]
    else:
        selected = manifest.subtrees

    for subtree in selected:
        if not subtree.imports:
            plan.skipped.append(
                SkippedSubtree(
                    path=subtree.path,
                    disposition=subtree.disposition,
                    reason=_skip_reason(subtree.disposition),
                    md=subtree.md,
                )
            )
            continue
        for md_path in discover_notes(root, subtree):
            note = build_note(md_path, subtree, root)
            if (
                min_chars
                and subtree.selective
                and len(note.body.strip()) < min_chars
            ):
                plan.pruned_thin.append(note.rel_path)
                continue
            plan.planned.append(PlannedNote(note=note, subtree_path=subtree.path))

    return plan


def _skip_reason(disposition: str) -> str:
    return {
        "drop": "disposition=drop — not imported (retained in git history)",
        "archive-only": "disposition=archive-only — left in place unless selective",
        "infrastructure": "disposition=infrastructure — repo-native, never migrated",
    }.get(disposition, f"disposition={disposition}")


def execute_plan(
    plan: ImportPlan,
    client: MemClient,
    on_note_done: Callable[[PlannedNote], None] | None = None,
) -> dict[str, int]:
    """Run the plan through a MemClient. Honours read-before-write.

    For each planned note: search first (per the rules), then create if no
    match, else update. With DryRunMemClient this performs no I/O and simply
    records intentions. Returns a small results summary.

    `on_note_done` fires after each SUCCESSFUL write so callers can persist
    progress incrementally (resumability) — an aborted run then resumes where
    it stopped instead of re-importing.

    A client MAY expose a richer `write_note(note)` that receives the whole
    `Note` (frontmatter `source_id`, target collection) — the decomposed
    `create_note(...)` signature drops those. When present it is preferred (so
    an op-recording / supersede-capable writer can upsert by source id); its
    result counts as a create for the summary. Clients without it use the
    classic search → create/update path unchanged.
    """
    created = updated = failed = 0
    for pn in plan.planned:
        rich = getattr(client, "write_note", None)
        if rich is not None:
            res = rich(pn.note)
            created += 1 if res.ok else 0
        else:
            matches = client.search_notes(pn.note.title)
            if matches:
                res = client.update_note(
                    matches[0].get("id", "unknown"), pn.note.body, pn.note.tags
                )
                updated += 1 if res.ok else 0
            else:
                res = client.create_note(
                    pn.note.title,
                    pn.note.body,
                    pn.note.target_collection,
                    pn.note.tags,
                )
                created += 1 if res.ok else 0
        if res.ok:
            if on_note_done is not None:
                on_note_done(pn)
        else:
            failed += 1
    return {
        "created": created, "updated": updated, "failed": failed,
        "total": created + updated,
    }
