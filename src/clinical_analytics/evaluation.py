"""Relevance evaluation — precision / recall on a labelled query set.

In production this was relevance evaluation of retrieval quality.
Here the same metrics are computed on the synthetic labelled set in
data/evaluation_queries.json: for each query, precision@k and
recall@k against its ground-truth relevant documents.
"""
from __future__ import annotations

from .retrieval import TfIdfRetriever


def precision_recall(retrieved_ids: list[str], relevant: set[str]) -> tuple[float, float]:
    """Precision and recall of one ranked result list."""
    if not retrieved_ids:
        return 0.0, 0.0
    hits = len(set(retrieved_ids) & relevant)
    precision = hits / len(retrieved_ids)
    recall = hits / len(relevant) if relevant else 0.0
    return round(precision, 3), round(recall, 3)


def evaluate(retriever: TfIdfRetriever, labelled: list[dict], top_k: int = 3) -> dict:
    """Evaluate the retriever over the labelled set; return per-query and mean scores."""
    per_query = []
    for item in labelled:
        retrieved = retriever.search(item["question"], top_k=top_k)
        ids = [d["id"] for d in retrieved]
        precision, recall = precision_recall(ids, set(item["relevant_docs"]))
        per_query.append({
            "question": item["question"],
            "retrieved": ids,
            "relevant": item["relevant_docs"],
            "precision_at_k": precision,
            "recall_at_k": recall,
        })
    n = max(len(per_query), 1)
    mean_precision = round(sum(q["precision_at_k"] for q in per_query) / n, 3)
    mean_recall = round(sum(q["recall_at_k"] for q in per_query) / n, 3)
    return {
        "top_k": top_k,
        "queries": len(per_query),
        "mean_precision_at_k": mean_precision,
        "mean_recall_at_k": mean_recall,
        "per_query": per_query,
    }
