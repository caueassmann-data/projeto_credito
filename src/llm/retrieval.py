"""Lightweight retrieval over a small local knowledge base.

This backs the optional RAG component of the LLM explainability layer
(Fase 4 of the project roadmap). The knowledge base is a handful of short
markdown snippets (LGPD automated-decision rights, fictional internal
credit policy notes) under ``src/llm/knowledge_base/``.

Deliberately uses TF-IDF + cosine similarity (``scikit-learn``, already a
project dependency -- no new dependency added) instead of a vector
database or embeddings API. That's an honest tradeoff for a portfolio
project: it's fully offline and deterministic (safe for tests/CI, no
network call, no cost, no flakiness), at the cost of being keyword-ish
retrieval rather than true semantic search. A real embeddings-based
upgrade (e.g. ``chromadb``) is a reasonable next step, noted in the
README, not something this module attempts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent / "knowledge_base"


@dataclass
class KnowledgeSnippet:
    source: str
    text: str


def _load_snippets() -> list[KnowledgeSnippet]:
    snippets = []
    for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
        snippets.append(KnowledgeSnippet(source=path.name, text=path.read_text(encoding="utf-8")))
    return snippets


# Loaded once at import time -- the knowledge base is small and static.
_SNIPPETS = _load_snippets()
_VECTORIZER = TfidfVectorizer(stop_words=None)
_MATRIX = _VECTORIZER.fit_transform([s.text for s in _SNIPPETS]) if _SNIPPETS else None


def retrieve_relevant_snippets(query: str, k: int = 3) -> list[KnowledgeSnippet]:
    """Return the ``k`` knowledge-base snippets most similar to ``query``."""
    if not _SNIPPETS or _MATRIX is None:
        return []
    query_vector = _VECTORIZER.transform([query])
    similarities = cosine_similarity(query_vector, _MATRIX)[0]
    ranked = sorted(zip(_SNIPPETS, similarities), key=lambda pair: pair[1], reverse=True)
    return [snippet for snippet, _score in ranked[:k]]
