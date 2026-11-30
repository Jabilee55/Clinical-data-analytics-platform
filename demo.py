#!/usr/bin/env python3
"""Clinical Data Analytics Platform demo — run it in 2 minutes, no API key.

Usage:
    python3 demo.py --case 1          # chest pain protocol (Emergency)
    python3 demo.py --case 2          # diabetes dosing (Pharmacy)
    python3 demo.py --case 3          # hospital resource optimisation
    python3 demo.py --evaluate        # relevance evaluation on the labelled set
    python3 demo.py --query "..." --department Emergency --doc-type protocol

Flow shown: document preprocessing -> TF-IDF retrieval (standing in
for embeddings / vector search) -> metadata filtering -> model-assisted
Q&A draft with citations -> relevance evaluation -> resource view.

DEMO ONLY: synthetic clinical documents, template drafts standing in
for a model, no real patient data, not a clinical tool, no production
code. A clinician must review any answer before clinical use.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from clinical_analytics import (
    TfIdfRetriever,
    answer_question,
    chunk_text,
    clean_text,
    evaluate,
    optimise_resources,
)

BASE = Path(__file__).resolve().parent
DOCS = BASE / "data" / "clinical_documents.json"
CASES = BASE / "data" / "sample_queries.json"
EVAL = BASE / "data" / "evaluation_queries.json"
RESOURCES = BASE / "data" / "resource_snapshot.json"


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf-8"))["cases"]


def show_resources() -> None:
    result = optimise_resources(RESOURCES)
    print(f"\n--- Hospital resource optimisation — {result['hospital']} "
          f"({result['date']}) ---")
    print(f"{'Ward':<14}{'Beds':<10}{'Occupancy':<12}{'Staff gap':<11}Free after discharges")
    for ward in result["wards"]:
        flag = "  OVER CAPACITY" if ward["over_capacity"] else ""
        print(f"{ward['ward']:<14}{ward['beds_occupied']}/{ward['beds_total']:<8}"
              f"{ward['occupancy_pct']:<12}{ward['staffing_gap']:<11}"
              f"{ward['free_beds_after_discharges']}{flag}")
    print("\nSuggestions:")
    for suggestion in result["suggestions"]:
        print(f"  - {suggestion}")


def show_evaluation(retriever: TfIdfRetriever) -> None:
    labelled = json.loads(EVAL.read_text(encoding="utf-8"))["queries"]
    result = evaluate(retriever, labelled, top_k=3)
    print(f"\n--- Relevance evaluation — {result['queries']} labelled queries, top-3 ---")
    for item in result["per_query"]:
        print(f"  P@3={item['precision_at_k']:<6}R@3={item['recall_at_k']:<6}"
              f"{item['question'][:60]}")
    print(f"\nMean precision@3: {result['mean_precision_at_k']}")
    print(f"Mean recall@3:    {result['mean_recall_at_k']}")


def run_query(question: str, retriever: TfIdfRetriever, **filters) -> None:
    print(f"\nQuestion: {question}")
    print(f"Preprocessed: {clean_text(question)}")
    active = {k: v for k, v in filters.items() if v}
    if active:
        print(f"Metadata filters: {active}")
    retrieved = retriever.search(question, top_k=3, **filters)
    print("\nRetrieved (TF-IDF, standing in for vector search):")
    for doc in retrieved:
        chunks = chunk_text(doc["text"])
        print(f"  - {doc['id']} ({doc['score']}) — {doc['title']} "
              f"[{doc['department']} / {doc['doc_type']} / {doc['date']}, "
              f"{len(chunks)} chunk(s)]")
    result = answer_question(question, retrieved)
    print(f"\nAnswer draft (model-assisted, cited):\n{result['answer']}")
    print(f"\nCitations: {', '.join(result['citations']) or 'none — not grounded'}")
    print(f"Grounded in retrieved documents: {result['grounded']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clinical Data Analytics Platform demo")
    parser.add_argument("--case", type=int, choices=[1, 2, 3],
                        help="Run a sample query (1, 2 or 3).")
    parser.add_argument("--query", help="Custom question.")
    parser.add_argument("--department", help="Metadata filter, e.g. Emergency.")
    parser.add_argument("--doc-type", dest="doc_type", help="Metadata filter, e.g. protocol.")
    parser.add_argument("--evaluate", action="store_true",
                        help="Run relevance evaluation on the labelled set.")
    parser.add_argument("--resources", action="store_true",
                        help="Show the hospital resource optimisation view.")
    args = parser.parse_args(argv)

    retriever = TfIdfRetriever.from_file(DOCS)

    if args.evaluate:
        show_evaluation(retriever)
    if args.resources:
        show_resources()
    if args.evaluate or args.resources and not args.case and not args.query:
        return 0

    if args.case:
        case = next(c for c in load_cases() if c["id"] == args.case)
        print(f"Case {case['id']}: {case['title']}")
        if case["id"] == 3:
            show_resources()
            return 0
        run_query(case["question"], retriever,
                  department=case.get("department"), doc_type=case.get("doc_type"))
    elif args.query:
        run_query(args.query, retriever,
                  department=args.department, doc_type=args.doc_type)
    else:
        parser.error("Pass --case 1|2|3, --query '...', --evaluate or --resources")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
