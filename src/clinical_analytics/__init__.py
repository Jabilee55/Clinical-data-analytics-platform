"""Clinical Data Analytics Platform — demo package.

Demo recreation with synthetic data only. Not a clinical tool.
"""

from .preprocessing import clean_text, tokenize, chunk_text
from .retrieval import TfIdfRetriever
from .qa import answer_question
from .evaluation import evaluate
from .resources import optimise_resources

__all__ = [
    "clean_text",
    "tokenize",
    "chunk_text",
    "TfIdfRetriever",
    "answer_question",
    "evaluate",
    "optimise_resources",
]
