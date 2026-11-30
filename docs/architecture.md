# Clinical Data Analytics Platform — architecture (demo)

> **Demo recreation.** This document describes the demo in this repo,
> built from the public description of the Clinical Data Analytics
> Platform. It is not the production system, and all data is synthetic.
> It is not a clinical tool and must not be used for clinical decisions.

## End-to-end flow

```mermaid
flowchart TD
    A[Clinical question] --> B[Preprocessing<br/>clean, tokenise, chunk]
    B --> C[Retrieval<br/>TF-IDF, standing in for<br/>embeddings / vector search]
    C --> D[Metadata filtering<br/>department, doc type, date]
    D --> E[Q&A draft<br/>template standing in for<br/>a model, with citations]
    E --> F[Answer + citations<br/>or 'not found' — never guessed]
    C --> G[Relevance evaluation<br/>precision / recall @k<br/>on labelled queries]
    H[Synthetic resource snapshot] --> I[Resource optimisation view<br/>occupancy, staffing gaps,<br/>reallocation suggestions]
```

## Pipeline stages

| Stage | Job | In the demo |
|---|---|---|
| Preprocessing | Clean, tokenise and chunk clinical documents before indexing | `src/clinical_analytics/preprocessing.py` |
| Retrieval | Rank documents by relevance to the question | TF-IDF cosine similarity, `retrieval.py` — stands in for embeddings / vector search, which needs a model download |
| Metadata filtering | Narrow results by department, doc type and date | `retriever.search(..., department=..., doc_type=...)` |
| Q&A draft | Draft an answer grounded in retrieved documents, with citations | `qa.py` — template sentences from the retrieved docs, standing in for a model |
| Evaluation | Measure retrieval quality | `evaluation.py` — precision@k / recall@k on `data/evaluation_queries.json` |
| Resource optimisation | Show bed occupancy, staffing gaps and where beds can be freed | `resources.py` over `data/resource_snapshot.json` |

## Why TF-IDF instead of embeddings

Embeddings and vector search need a model download and, usually, an
API key. The demo has to run offline in an interview with no setup,
so TF-IDF stands in for them. The shape is the same — a query is
turned into a vector, documents are ranked by similarity, the top-k
are returned with scores — and the README and code say so wherever
it matters. In production, the TF-IDF step is replaced by an
embedding model and a vector index; nothing else in the pipeline
changes shape.

## Grounding rule

An answer is only drafted from retrieved documents that score above
a threshold. If nothing relevant is retrieved, the demo says so
rather than inventing an answer (`qa.py`, `MIN_SCORE`). Every
sentence in a draft carries a citation like `[DOC-001]`, and the
answer states it is a demo draft, not clinical advice.

## Resource optimisation

The snapshot is fictional: five wards, invented bed counts and
staffing. A ward at 90% occupancy or above is flagged over capacity.
Suggestions are simple and auditable: expedite expected discharges
in over-capacity wards, route new non-urgent admissions to wards
with free beds, and flag staffing gaps before taking extra
admissions. No real hospital data is involved.

## Evaluation

`python3 demo.py --evaluate` runs 6 labelled synthetic queries and
reports mean precision@3 and recall@3. It is a demo of the evaluation
*method* from the original project — relevance evaluation of
retrieval quality — not a claim about production performance. No
production metrics were available, so none are claimed.
