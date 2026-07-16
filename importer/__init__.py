"""SynthBrain vault → Mem.ai importer.

Connector codebase for migrating the legacy Obsidian vault into Mem.ai,
driven by the Phase 1 triage manifest (phase1-triage.json).

Design contract (see CLAUDE.md):
- Dry-run is the DEFAULT and is non-negotiable. A real run requires an
  explicit --commit flag.
- Live Mem.ai writes go through `LiveMemClient` (Mem v2 REST: `POST /v2/notes`,
  `Bearer` auth; v0 was retired by Mem, HTTP 410, as of 2026-07). It is LIVE
  when `MEM_API_KEY` is set and egress is allowlisted — both remain the
  external gate. v2 accepts `collection_titles` at creation time, so notes
  land filed directly. Supersede (update an existing note) is not yet wired
  against v2 — go through the agent session's Mem MCP via `mem_ops` replayable
  plans for that.
- The manifest is the source of truth for which subtrees migrate and where.
- Beyond the vault importer, `importer.sources` is the multi-source framework
  (Fieldy, Google Drive, …) running the same backfill + live conduits.
"""

__version__ = "0.1.0"
