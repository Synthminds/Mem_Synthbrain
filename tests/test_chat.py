"""Tests for the ChatEngine and the Claude LLM adapter (no network)."""

from __future__ import annotations

import pytest

from importer.chat import (
    DEFAULT_MODEL,
    REFUSAL_REPLY,
    ChatEngine,
    _extract_text,
    _payload,
    claude_llm,
)
from importer.rag import Doc

_DOCS = [
    Doc("n1", "Mem migration", "We migrate the vault to Mem via the importer.",
        ("type/meeting", "project/synthbrain")),
    Doc("n2", "Guppies", "Feed the guppies each morning.", ("type/conversation",)),
]


def test_payload_shape_matches_messages_api():
    p = _payload("hello", "claude-opus-4-8", 2048)
    assert p["model"] == "claude-opus-4-8"
    assert p["max_tokens"] == 2048
    assert p["messages"] == [{"role": "user", "content": "hello"}]


def test_extract_text_concatenates_text_blocks():
    data = {"stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Hello "},
                        {"type": "thinking", "text": "ignore me"},
                        {"type": "text", "text": "world."}]}
    assert _extract_text(data) == "Hello world."


def test_extract_text_handles_refusal_without_indexerror():
    data = {"stop_reason": "refusal", "content": []}
    assert _extract_text(data) == REFUSAL_REPLY


def test_claude_llm_requires_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        claude_llm()


def test_claude_llm_builds_with_env_key_and_default_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    fn = claude_llm()
    assert callable(fn)          # inert until called; no network here
    assert DEFAULT_MODEL == "claude-opus-4-8"


def test_chat_engine_answers_with_citations_via_fake_llm():
    captured = {}

    def fake_llm(prompt: str) -> str:
        captured["prompt"] = prompt
        return "We migrate via the importer [1]."

    engine = ChatEngine(_DOCS, fake_llm, k=2)
    ans = engine.ask("how do we migrate to Mem?")
    assert ans.hits[0].doc.id == "n1"
    assert ans.text.endswith("[1].")
    assert ans.sources[0].startswith("[1] ")
    assert "# Context from SynthBrain" in captured["prompt"]


def test_chat_engine_require_tags_filters_structurally():
    engine = ChatEngine(_DOCS, lambda p: "ok")
    ans = engine.ask("morning routine", require_tags=["type/meeting"])
    assert {h.doc.id for h in ans.hits} == {"n1"}  # guppy note excluded
