"""Model-assisted question answering with citations.

In production a model drafted the answer from retrieved documents.
This offline demo uses a template draft standing in for the model:
it extracts the most relevant sentences from the retrieved
documents and cites the document ids. The *flow* is what is shown —
grounded answer, citations, no answer invented beyond the sources.
If no retrieved document scores above the threshold, it says so
instead of guessing.
"""
from __future__ import annotations

import re

from .preprocessing import tokenize

MIN_SCORE = 0.05


def _best_sentences(text: str, query_tokens: set[str], limit: int = 2) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    scored = []
    for sentence in sentences:
        tokens = set(tokenize(sentence))
        overlap = len(tokens & query_tokens)
        if overlap:
            scored.append((overlap, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [s for _, s in scored[:limit]]


def answer_question(question: str, retrieved: list[dict]) -> dict:
    """Draft an answer from retrieved documents, with citations."""
    query_tokens = set(tokenize(question))
    usable = [d for d in retrieved if d["score"] >= MIN_SCORE]
    if not usable:
        return {
            "answer": ("No relevant clinical document was found for this "
                       "question. I cannot answer from the available "
                       "documents — please rephrase or escalate to a "
                       "clinician."),
            "citations": [],
            "grounded": False,
        }
    parts: list[str] = []
    citations: list[str] = []
    for doc in usable:
        for sentence in _best_sentences(doc["text"], query_tokens):
            parts.append(f"{sentence} [{doc['id']}]")
            if doc["id"] not in citations:
                citations.append(doc["id"])
    if not parts:  # retrieved docs scored, but no sentence overlapped
        parts.append(
            f"See the retrieved documents for details: "
            f"{', '.join(d['id'] for d in usable)}.")
        citations = [d["id"] for d in usable]
    answer = ("Based on the retrieved documents (synthetic demo data):\n\n"
              + "\n".join(f"- {p}" for p in parts)
              + "\n\nThis is a demo draft, not clinical advice. "
                "A clinician must review it before any clinical use.")
    return {"answer": answer, "citations": citations, "grounded": True}
