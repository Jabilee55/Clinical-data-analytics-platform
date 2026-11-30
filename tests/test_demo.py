"""Smoke tests for the Clinical Data Analytics Platform demo.

All data is synthetic. Run: python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))

from clinical_analytics import (  # noqa: E402
    TfIdfRetriever,
    answer_question,
    chunk_text,
    clean_text,
    evaluate,
    optimise_resources,
    tokenize,
)

DOCS = BASE / "data" / "clinical_documents.json"
EVAL = BASE / "data" / "evaluation_queries.json"
RESOURCES = BASE / "data" / "resource_snapshot.json"


class TestPreprocessing(unittest.TestCase):
    def test_clean_text_normalises(self):
        self.assertEqual(clean_text("Chest Pain,  ECG!"), "chest pain ecg")

    def test_tokenize_drops_stopwords(self):
        tokens = tokenize("the chest pain protocol")
        self.assertNotIn("the", tokens)
        self.assertIn("chest", tokens)

    def test_chunk_text_splits_long_documents(self):
        text = "First sentence here. " * 40
        self.assertGreater(len(chunk_text(text, max_words=20)), 1)


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.retriever = TfIdfRetriever.from_file(DOCS)

    def test_retrieval_returns_relevant_doc_first(self):
        results = self.retriever.search("chest pain emergency ECG troponin")
        self.assertEqual(results[0]["id"], "DOC-001")

    def test_metadata_filter_excludes_wrong_department(self):
        results = self.retriever.search(
            "diabetes medication dosing", department="Cardiology")
        self.assertTrue(all(d["department"] == "Cardiology" for d in results))

    def test_metadata_filter_finds_pharmacy_doc(self):
        results = self.retriever.search(
            "diabetes medication dosing older adults", department="Pharmacy")
        self.assertIn("DOC-003", [d["id"] for d in results])


class TestQaAndEvaluation(unittest.TestCase):
    def setUp(self):
        self.retriever = TfIdfRetriever.from_file(DOCS)

    def test_answer_cites_sources(self):
        retrieved = self.retriever.search("chest pain emergency ECG troponin")
        result = answer_question("What is the chest pain protocol?", retrieved)
        self.assertTrue(result["grounded"])
        self.assertIn("DOC-001", result["citations"])
        self.assertIn("[DOC-001]", result["answer"])

    def test_answer_refuses_when_nothing_relevant(self):
        result = answer_question("quantum physics", [{"id": "DOC-001", "score": 0.0, "text": "x"}])
        self.assertFalse(result["grounded"])
        self.assertEqual(result["citations"], [])

    def test_evaluation_scores_are_in_range(self):
        labelled = json.loads(EVAL.read_text(encoding="utf-8"))["queries"]
        result = evaluate(self.retriever, labelled, top_k=3)
        self.assertGreater(result["mean_precision_at_k"], 0.3)
        self.assertGreater(result["mean_recall_at_k"], 0.3)
        self.assertLessEqual(result["mean_precision_at_k"], 1.0)
        self.assertLessEqual(result["mean_recall_at_k"], 1.0)


class TestResources(unittest.TestCase):
    def test_over_capacity_ward_flagged(self):
        result = optimise_resources(RESOURCES)
        self.assertIn("Emergency", result["over_capacity_wards"])
        emergency = next(w for w in result["wards"] if w["ward"] == "Emergency")
        self.assertTrue(emergency["over_capacity"])
        self.assertEqual(emergency["occupancy"], 0.95)

    def test_suggestions_mention_over_capacity_ward(self):
        result = optimise_resources(RESOURCES)
        self.assertTrue(any("Emergency" in s for s in result["suggestions"]))

    def test_data_is_labelled_synthetic(self):
        data = json.loads(DOCS.read_text(encoding="utf-8"))
        self.assertIn("SYNTHETIC", data["note"])


if __name__ == "__main__":
    unittest.main()
