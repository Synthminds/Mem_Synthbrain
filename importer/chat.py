"""ChatEngine + Claude adapter — the LLM side of the query interface.

Ties the provider-agnostic RAG core (`rag.py`) to a concrete model. The Claude
adapter is a plain `LLMFn` (prompt -> completion) built on stdlib `urllib`
against the Messages API — no new dependency, consistent with the rest of the
connector, and `api.anthropic.com` is already in the environment's default
allowlist. It is **inert until `ANTHROPIC_API_KEY` is set**, so importing or
constructing the module costs nothing; the model is only called on `ask()`.

Provider-agnostic by design: `ChatEngine` takes any `LLMFn`, so swapping Claude
for OpenRouter or a local model is a one-line change with no other edits.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .rag import Answer, Doc, LLMFn, answer

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
# Per the Claude API guidance, default to the most capable model unless the
# caller picks another. Cost is per-query and only incurred on a real ask().
DEFAULT_MODEL = "claude-opus-4-8"
REFUSAL_REPLY = "[SynthBrain: the model declined to answer this request.]"


def _payload(prompt: str, model: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }


def _extract_text(data: Mapping[str, Any]) -> str:
    """Pull the answer text from a Messages API response.

    Guards `stop_reason == "refusal"` before reading `content` (a refusal has an
    empty/partial content array), so a declined request degrades gracefully
    instead of raising an index error.
    """
    if data.get("stop_reason") == "refusal":
        return REFUSAL_REPLY
    parts = [
        b.get("text", "")
        for b in data.get("content", [])
        if isinstance(b, Mapping) and b.get("type") == "text"
    ]
    return "".join(parts).strip()


def claude_llm(
    api_key: str | None = None,
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2048,
    base_url: str = ANTHROPIC_URL,
    timeout: float = 60.0,
) -> LLMFn:
    """Build an `LLMFn` backed by Claude's Messages API (stdlib urllib).

    Requires `ANTHROPIC_API_KEY` (arg or env). `max_tokens` caps the answer
    length — a truncation guard, not a quality dial; raise it for long answers.
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Export it (never commit it) to enable "
            "the SynthBrain chatbot; the retrieval core works without it."
        )

    def _call(prompt: str) -> str:
        body = json.dumps(_payload(prompt, model, max_tokens)).encode("utf-8")
        req = urllib.request.Request(
            base_url,
            data=body,
            method="POST",
            headers={
                "content-type": "application/json",
                "x-api-key": key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise RuntimeError(f"Anthropic API {exc.code}: {detail}") from exc
        return _extract_text(data)

    return _call


@dataclass
class ChatEngine:
    """Retriever + LLM, wired to answer questions of the brain with citations."""

    docs: list[Doc]
    llm: LLMFn
    k: int = 5
    boost_tags: list[str] = field(default_factory=list)

    def ask(
        self,
        query: str,
        *,
        require_tags: Sequence[str] | None = None,
        boost_tags: Sequence[str] | None = None,
    ) -> Answer:
        """Retrieve, ground, and answer. `require_tags` filters structurally
        (e.g. only meetings about a project); `boost_tags` soft-weights."""
        return answer(
            query, self.docs, self.llm, k=self.k,
            require_tags=require_tags,
            boost_tags=list(boost_tags) if boost_tags is not None else self.boost_tags,
        )
