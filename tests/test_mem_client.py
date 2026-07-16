"""Tests for LiveMemClient's HTTP contract (Mem v2 REST).

No prior test exercised the actual request shape — that's how the v0->v2
migration (endpoint, auth header) went unnoticed until a live run 410'd.
These stub `urllib.request.urlopen` so the contract (URL, headers, body,
response parsing) is a real regression test with no network.
"""

from __future__ import annotations

import json
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError

import pytest

from importer.mem_client import LiveMemClient


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def _client(monkeypatch) -> LiveMemClient:
    monkeypatch.setenv("MEM_API_KEY", "sk-mem-test")
    return LiveMemClient(min_interval=0)


def test_create_note_hits_v2_notes_endpoint_with_bearer_auth(monkeypatch):
    client = _client(monkeypatch)
    captured: dict = {}

    def fake_urlopen(req, timeout=30):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.headers)
        captured["body"] = json.loads(req.data.decode())
        return _FakeResponse({"id": "note-123", "collection_ids": ["col-1"]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    res = client.create_note("Title", "Body text", "Reference/AI", ["type/note"])

    assert captured["url"] == "https://api.mem.ai/v2/notes"
    # urllib title-cases header names ("Authorization"), not lowercase.
    assert captured["headers"]["Authorization"] == "Bearer sk-mem-test"
    assert captured["body"]["collection_titles"] == ["Reference/AI"]
    assert "Title\n\nBody text" not in captured["body"]["content"]  # tags in between
    assert res.ok is True
    assert res.note_id == "note-123"
    assert res.collection_id == "col-1"


def test_create_note_omits_collection_titles_when_no_collection(monkeypatch):
    client = _client(monkeypatch)
    captured: dict = {}

    def fake_urlopen(req, timeout=30):
        captured["body"] = json.loads(req.data.decode())
        return _FakeResponse({"id": "note-1"})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client.create_note("Title", "Body", None, [])
    assert "collection_titles" not in captured["body"]


def test_create_note_reports_http_error_without_raising(monkeypatch):
    client = _client(monkeypatch)

    def fake_urlopen(req, timeout=30):
        raise HTTPError(req.full_url, 410, "Gone",
                        Message(), BytesIO(b'{"error":"DEPRECATED"}'))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    res = client.create_note("Title", "Body", None, [])
    assert res.ok is False
    assert "410" in res.detail


def test_update_note_fails_loud_instead_of_guessing_v2_shape(monkeypatch):
    client = _client(monkeypatch)
    with pytest.raises(NotImplementedError):
        client.update_note("note-1", "body", [])


def test_search_notes_is_a_documented_noop(monkeypatch):
    client = _client(monkeypatch)
    assert client.search_notes("anything") == []
