"""SynthBrain Command Center — local control server for the whole pipeline.

One stdlib HTTP server (`python -m importer.control`, binds 127.0.0.1 only)
that serves a single-screen dashboard wiring together:

- **Neural view** — the 3D TF-IDF similarity graph (`synthbrain-graph.html`),
  served same-origin so it embeds cleanly; a button (re)generates it.
- **Mem panel** — an iframe of the user's Mem.ai view. Most SaaS apps send
  `X-Frame-Options`/`frame-ancestors` that block embedding; the page detects
  that and falls back to a pop-out tile. Honest attempt, graceful fallback.
- **Ingestion controls** — buttons for the real pipeline verbs (wiki ingest,
  plan build, REST replay, per-source runs from `sources.json`), executed as
  subprocesses of the SAME allowlisted commands the CLI exposes. Dry-run
  stays the default; commit-class actions are visually gated.

Security posture: loopback bind, an ALLOWLIST of fixed argv vectors (no
shell, no user-supplied arguments beyond a registry-validated source id), and
no secrets served — status only reports whether MEM_API_KEY is present.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .sources.registry import DEFAULT_REGISTRY, load_registry

TEMPLATE = Path(__file__).resolve().parent / "templates" / "command-center.html"
GRAPH_HTML = Path("synthbrain-graph.html")
LEDGER = Path(".mem-replay-ledger.json")
OPS_PLAN = Path("mem-ops-full.json")

# Fixed argv vectors only — nothing user-supplied reaches the command line
# except a source id that must exist in the registry (validated per request).
ACTIONS: dict[str, list[str]] = {
    "wiki": [sys.executable, "-m", "importer.wiki"],
    "plan": [sys.executable, "-m", "importer.pipeline", "--out", str(OPS_PLAN)],
    "replay": [sys.executable, "-m", "importer.pipeline", "--replay"],
    # Local graph: NOT redacted (loopback only, your own data), joined to the
    # replay ledger so nodes are colored by Mem collection and link to notes.
    "graph": [sys.executable, "-m", "importer.graph", "--html", str(GRAPH_HTML),
              "--ledger", str(LEDGER)],
    "dashboard": [sys.executable, "-m", "importer.dashboard", "--out",
                  "dashboard.html"],
}
COMMIT_ACTIONS = frozenset({"replay"})   # visually gated in the UI


@dataclass
class Run:
    """A tracked subprocess: id, argv, live output tail, exit code."""

    run_id: str
    argv: list[str]
    lines: list[str] = field(default_factory=list)
    returncode: int | None = None

    def tail(self, n: int = 40) -> list[str]:
        return self.lines[-n:]


class RunManager:
    """Launches allowlisted commands and tracks their output (thread-safe)."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self.runs: dict[str, Run] = {}
        self._lock = threading.Lock()
        self._seq = 0

    def start(self, argv: list[str]) -> Run:
        with self._lock:
            self._seq += 1
            run = Run(run_id=f"run-{self._seq}", argv=argv)
            self.runs[run.run_id] = run
        thread = threading.Thread(target=self._drive, args=(run,), daemon=True)
        thread.start()
        return run

    def _drive(self, run: Run) -> None:
        try:
            proc = subprocess.Popen(
                run.argv, cwd=self.cwd, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                with self._lock:
                    run.lines.append(line.rstrip("\n"))
                    # Bound memory on long replays; the tail is what the UI shows.
                    if len(run.lines) > 2000:
                        del run.lines[:1000]
            run.returncode = proc.wait()
        except OSError as exc:  # pragma: no cover - spawn failure is environmental
            with self._lock:
                run.lines.append(f"[control] spawn failed: {exc}")
                run.returncode = -1


def build_status(cwd: Path, registry_path: Path = DEFAULT_REGISTRY) -> dict:
    """Assemble the /api/status payload (pure read; no secrets)."""
    import os

    ledger_path = cwd / LEDGER
    plan_path = cwd / OPS_PLAN
    done = 0
    if ledger_path.exists():
        try:
            done = len(json.loads(ledger_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            done = 0
    total = None
    collections: dict[str, int] = {}
    if plan_path.exists():
        try:
            ops = json.loads(plan_path.read_text(encoding="utf-8")).get("ops", [])
            total = len(ops)
            for op in ops:
                col = op.get("collection") or "(none)"
                collections[col] = collections.get(col, 0) + 1
        except (OSError, ValueError):
            total = None
    sources = []
    reg = cwd / registry_path
    if reg.exists():
        try:
            sources = [
                {"id": s.id, "type": s.type, "mode": s.mode, "cadence": s.cadence,
                 "collection": s.collection}
                for s in load_registry(reg)
            ]
        except Exception:  # registry problems must not kill status  # noqa: BLE001
            sources = []
    return {
        "ledger_done": done,
        "plan_total": total,
        "collections": collections,
        "sources": sources,
        "mem_key_present": bool(os.environ.get("MEM_API_KEY")),
        "graph_built": (cwd / GRAPH_HTML).exists(),
    }


def source_run_argv(source_id: str, mode: str, registry_path: Path) -> list[str]:
    """Validated argv for a per-source run. Raises ValueError on bad input."""
    ids = {s.id for s in load_registry(registry_path)}
    if source_id not in ids:
        raise ValueError(f"unknown source id {source_id!r}")
    argv = [sys.executable, "-m", "importer.sources", "run", source_id]
    if mode == "backfill":
        argv.append("--backfill")
    elif mode == "commit":
        argv.append("--commit")
    elif mode != "dry":
        raise ValueError(f"unknown mode {mode!r}")
    return argv


def make_handler(manager: RunManager, cwd: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:  # quiet server
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, code: int = 200) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if self.path in ("/", "/index.html"):
                self._send(200, TEMPLATE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/graph":
                target = cwd / GRAPH_HTML
                if target.exists():
                    self._send(200, target.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send(200, b"<p style='font-family:sans-serif;padding:2rem'>"
                               b"No graph yet &mdash; click <b>Build graph</b>.</p>",
                               "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._json(build_status(cwd))
            elif self.path.startswith("/api/runs/"):
                run = manager.runs.get(self.path.rsplit("/", 1)[-1])
                if run is None:
                    self._json({"error": "no such run"}, 404)
                else:
                    self._json({"run_id": run.run_id, "argv": run.argv,
                                "tail": run.tail(), "returncode": run.returncode})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            if self.path != "/api/run":
                self._json({"error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._json({"error": "bad json"}, 400)
                return
            action = req.get("action", "")
            try:
                if action == "source-run":
                    argv = source_run_argv(str(req.get("id", "")),
                                           str(req.get("mode", "dry")),
                                           cwd / DEFAULT_REGISTRY)
                elif action in ACTIONS:
                    argv = list(ACTIONS[action])
                else:
                    raise ValueError(f"unknown action {action!r}")
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
                return
            run = manager.start(argv)
            self._json({"run_id": run.run_id, "argv": argv,
                        "commit": action in COMMIT_ACTIONS})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="importer.control",
        description="Serve the SynthBrain Command Center on localhost.")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--root", type=Path, default=Path("."))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cwd = args.root.resolve()
    manager = RunManager(cwd)
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(manager, cwd))
    print(f"SynthBrain Command Center → http://127.0.0.1:{args.port}")
    print("(loopback only; Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
