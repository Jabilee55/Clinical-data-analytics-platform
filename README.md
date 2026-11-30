# Clinical Data Analytics Platform | Hospital Resource Optimization

Mar 2022 – Sep 2023 · Capgemini · AI / ML Engineer

> **Demo recreation — not production code, and not a clinical tool.**
> This repo is a runnable showcase built from the public description
> of the Clinical Data Analytics Platform, so it can be opened and
> walked through in an interview. All documents, patients, wards and
> hospitals are **synthetic and invented**. No patient data, client
> code, or internal documents are published here, and no performance
> metrics are claimed — none were available. Nothing here should be
> used for clinical decisions.

AI/ML and document-intelligence workflows for clinical data analytics
and hospital resource optimization.

## What I built

- AI/ML and document-intelligence workflows focused on NLP, semantic
  retrieval, embeddings, vector search, metadata filtering, and enterprise
  knowledge access.
- Python-based data-processing services and REST API integrations for
  intelligent document and search applications.
- Improved retrieval quality through document preprocessing, relevance
  evaluation, metadata filtering, and model-assisted question-answering
  workflows.

## Tech

Python · NLP · Semantic Retrieval · Embeddings · Vector Search · Metadata
Filtering · REST APIs · Document Intelligence

---

## Run the demo in 2 minutes

No API key, no install — Python 3.10+ standard library only.

```bash
python3 demo.py --case 1          # chest pain protocol (Emergency)
python3 demo.py --case 2          # diabetes medication dosing (Pharmacy)
python3 demo.py --case 3          # hospital resource optimisation view
python3 demo.py --evaluate        # relevance evaluation on the labelled set
python3 demo.py --resources       # resource view on its own
```

Each query run shows: preprocessing → retrieval (TF-IDF, standing in
for embeddings / vector search) → metadata filtering → Q&A draft with
citations → grounded or "not found", never guessed. Try a custom
question too:

```bash
python3 demo.py --query "How is sepsis recognised in the emergency department?" --department Emergency
```

Run the tests:

```bash
python3 -m unittest discover -s tests -v
```

## Architecture

```mermaid
flowchart TD
    A[Clinical question] --> B[Preprocessing<br/>clean, tokenise, chunk]
    B --> C[Retrieval<br/>TF-IDF, standing in for<br/>embeddings / vector search]
    C --> D[Metadata filtering<br/>department, doc type, date]
    D --> E[Q&A draft with citations]
    E --> F[Answer or 'not found']
    C --> G[Relevance evaluation<br/>precision / recall @k]
    H[Synthetic resource snapshot] --> I[Resource optimisation view]
```

Full walkthrough: [`docs/architecture.md`](docs/architecture.md).

## File map

| Path | What it is |
|---|---|
| `demo.py` | CLI entry point — run the 3 sample cases, evaluation, and the resource view |
| `src/clinical_analytics/preprocessing.py` | Clean, tokenise, chunk clinical documents |
| `src/clinical_analytics/retrieval.py` | TF-IDF retrieval over the documents, with metadata filtering |
| `src/clinical_analytics/qa.py` | Model-assisted Q&A draft with citations (template standing in for a model) |
| `src/clinical_analytics/evaluation.py` | Precision / recall @k on the labelled query set |
| `src/clinical_analytics/resources.py` | Bed occupancy, staffing gaps, reallocation suggestions (synthetic) |
| `data/clinical_documents.json` | 10 synthetic clinical documents (all invented) |
| `data/sample_queries.json` | 3 sample queries: chest pain, diabetes dosing, resource optimisation |
| `data/evaluation_queries.json` | 6 labelled queries with ground-truth relevant docs |
| `data/resource_snapshot.json` | Synthetic ward snapshot: beds, occupancy, staffing (fictional) |
| `docs/architecture.md` | End-to-end flow, grounding rule, why TF-IDF stands in for embeddings |
| `tests/test_demo.py` | Smoke tests: preprocessing, retrieval, filters, citations, evaluation, resources |

## What an interviewer should look at

1. **`src/clinical_analytics/retrieval.py` — retrieval + metadata filtering.**
   TF-IDF cosine ranking, with department / doc-type / date filters
   applied before ranking — case 2 proves the Pharmacy filter works.
2. **`src/clinical_analytics/qa.py` — the grounding rule.** Answers are
   drafted only from retrieved documents above a score threshold, with
   a citation on every sentence; if nothing relevant is found, it says
   so instead of guessing.
3. **`python3 demo.py --evaluate`.** Relevance evaluation the way the
   original project did it: precision@3 / recall@3 on a labelled set.
4. **`python3 demo.py --case 3`.** The resource optimisation view:
   Emergency at 95% occupancy is flagged, with concrete suggestions
   for freeing beds and routing admissions.
5. **`tests/test_demo.py`.** The behaviours that matter most, tested:
   relevant retrieval, metadata filters, citations, and the
   over-capacity flag.
