"""Semantic retrieval — TF-IDF standing in for embeddings / vector search.

In production this was embeddings + vector search over clinical
documents. This offline demo uses TF-IDF cosine similarity over the
same document set: it shows the same retrieval shape — query,
ranked documents, scores, and metadata filtering — with no model
download and no API key. The README and docs say so explicitly.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .preprocessing import tokenize


class TfIdfRetriever:
    """TF-IDF retriever over a list of clinical documents."""

    def __init__(self, documents: list[dict]):
        self.documents = documents
        self._doc_tokens = [tokenize(d["text"]) for d in documents]
        self._idf = self._compute_idf()

    @classmethod
    def from_file(cls, path: str | Path) -> "TfIdfRetriever":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["documents"])

    def _compute_idf(self) -> dict[str, float]:
        n = len(self._doc_tokens)
        df: dict[str, int] = {}
        for tokens in self._doc_tokens:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1
        return {term: math.log((n + 1) / (count + 1)) + 1.0
                for term, count in df.items()}

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        tf: dict[str, float] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        total = max(len(tokens), 1)
        return {t: (c / total) * self._idf.get(t, 1.0) for t, c in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(a[t] * b.get(t, 0.0) for t in a)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, top_k: int = 3, **filters) -> list[dict]:
        """Search, optionally filtered by metadata.

        Filters are document fields, e.g. department="Emergency",
        doc_type="protocol", date_from="2023-01-01", date_to="2023-12-31".
        A filter of None means 'no filter on that field'.
        """
        candidates = []
        for doc, tokens in zip(self.documents, self._doc_tokens):
            if filters.get("department") and doc.get("department") != filters["department"]:
                continue
            if filters.get("doc_type") and doc.get("doc_type") != filters["doc_type"]:
                continue
            if filters.get("date_from") and doc.get("date", "") < filters["date_from"]:
                continue
            if filters.get("date_to") and doc.get("date", "") > filters["date_to"]:
                continue
            candidates.append((doc, tokens))

        query_vec = self._vector(tokenize(query))
        scored = []
        for doc, tokens in candidates:
            score = self._cosine(query_vec, self._vector(tokens))
            scored.append({"id": doc["id"], "title": doc["title"],
                           "department": doc["department"],
                           "doc_type": doc["doc_type"], "date": doc["date"],
                           "score": round(score, 3), "text": doc["text"]})
        scored.sort(key=lambda d: d["score"], reverse=True)
        return scored[:top_k]
