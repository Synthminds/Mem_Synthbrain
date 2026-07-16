"""RAG core — retrieve SynthBrain content and assemble it for an LLM.

The query side of the brain: given a question, find the most relevant notes
(semantic similarity + ontology filters), pack them into a token-bounded context
with citation markers, and build a grounded prompt. The actual LLM call is
injected (`LLMFn`) so this module stays pure, testable, and provider-agnostic —
the dashboard wires in Claude (or any model) behind the same seam.

Retrieval here reuses `graph.py`'s stdlib TF-IDF so it runs with zero deps over
already-imported notes. In production the corpus is hydrated from Mem (via the
REST search endpoint) and/or the local index; the *ranking + assembly* logic is
identical either way. Swap TF-IDF for real embeddings without touching callers.

The ontology pays off in `require_tags` / `boost_tags`: structured retrieval
("#type/meeting #project/synthbrain") layered on top of semantic similarity —
exactly what a folder-only vault can't do.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .graph import tfidf_vectors, tokenize

# An LLM is just: prompt -> completion. The dashboard supplies the real one.
LLMFn = Callable[[str], str]

_PARA = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Doc:
    """A retrievable unit — a whole note or a chunk of one."""

    id: str
    title: str
    text: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hit:
    doc: Doc
    score: float


@dataclass
class Answer:
    text: str
    hits: list[Hit] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        return [f"[{i}] {h.doc.title}" for i, h in enumerate(self.hits, 1)]


def chunk_docs(docs: Sequence[Doc], *, max_chars: int = 1000) -> list[Doc]:
    """Split each doc into paragraph-packed chunks (id suffixed `#n`).

    Long transcripts retrieve poorly as one blob; chunking keeps each retrieval
    unit focused while preserving the parent id + tags for citation/filtering.
    """
    out: list[Doc] = []
    for d in docs:
        paras = [p.strip() for p in _PARA.split(d.text) if p.strip()]
        if not paras:
            continue
        buf, idx = "", 0
        for p in paras:
            if buf and len(buf) + len(p) + 2 > max_chars:
                out.append(Doc(f"{d.id}#{idx}", d.title, buf, d.tags))
                buf, idx = p, idx + 1
            else:
                buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            out.append(Doc(f"{d.id}#{idx}", d.title, buf, d.tags))
    return out


def _cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())


def retrieve(
    query: str,
    docs: Sequence[Doc],
    *,
    k: int = 5,
    require_tags: Sequence[str] | None = None,
    boost_tags: Sequence[str] | None = None,
    min_score: float = 0.0,
) -> list[Hit]:
    """Top-`k` docs for `query` by TF-IDF cosine, with ontology filters.

    `require_tags` hard-filters to docs carrying ALL of them (structured
    retrieval); `boost_tags` softly up-weights docs that share any of them.
    """
    candidates = list(docs)
    if require_tags:
        need = set(require_tags)
        candidates = [d for d in candidates if need <= set(d.tags)]
    if not candidates:
        return []

    corpus = [tokenize(d.text) for d in candidates] + [tokenize(query)]
    vectors = tfidf_vectors(corpus)
    q = vectors[-1]
    boost = set(boost_tags or ())
    # An explicit structured filter is a valid retrieval mode on its own, so
    # keep every filtered doc (ranked) even if the query matches none of them.
    structured = require_tags is not None

    scored: list[Hit] = []
    for d, v in zip(candidates, vectors[:-1], strict=True):
        score = _cosine(q, v)
        if boost and boost & set(d.tags):
            score *= 1.25
        if structured or score > min_score:
            scored.append(Hit(d, round(score, 4)))
    scored.sort(key=lambda h: -h.score)
    return scored[:k]


def assemble_context(hits: Sequence[Hit], *, max_chars: int = 6000) -> str:
    """Pack hits into a citation-numbered context block within a char budget."""
    blocks: list[str] = []
    used = 0
    for i, h in enumerate(hits, 1):
        header = f"[{i}] {h.doc.title}"
        body = h.doc.text.strip()
        block = f"{header}\n{body}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks)


SYSTEM_PROMPT = (
    "You are SynthBrain, the user's second-brain assistant. Answer using ONLY "
    "the provided context from their notes. Cite sources inline as [n] matching "
    "the numbered context. If the context doesn't contain the answer, say so "
    "plainly rather than inventing one."
)


def build_prompt(query: str, context: str, *, system: str = SYSTEM_PROMPT) -> str:
    """Assemble the grounded RAG prompt."""
    if not context.strip():
        context = "(no relevant notes found)"
    return (
        f"{system}\n\n"
        f"# Context from SynthBrain\n{context}\n\n"
        f"# Question\n{query}\n\n"
        f"# Answer (cite sources as [n])\n"
    )


def answer(
    query: str,
    docs: Sequence[Doc],
    llm: LLMFn,
    *,
    k: int = 5,
    require_tags: Sequence[str] | None = None,
    boost_tags: Sequence[str] | None = None,
    max_context_chars: int = 6000,
) -> Answer:
    """End-to-end: retrieve → assemble → prompt → LLM → cited Answer."""
    hits = retrieve(query, docs, k=k, require_tags=require_tags,
                    boost_tags=boost_tags)
    context = assemble_context(hits, max_chars=max_context_chars)
    prompt = build_prompt(query, context)
    completion = llm(prompt)
    return Answer(text=completion, hits=hits)
