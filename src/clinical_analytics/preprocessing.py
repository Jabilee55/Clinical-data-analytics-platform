"""Document preprocessing.

In the production system this stage was document preprocessing for
clinical text: normalising, cleaning and chunking before indexing.
Here it is the same shape, in pure Python, on synthetic documents.
"""
from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "by", "at", "from", "as", "it",
    "its", "this", "that", "these", "those", "after", "before", "within",
}

_WORD = re.compile(r"[a-z0-9]+")


def clean_text(text: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenise cleaned text; optionally drop common stopwords."""
    tokens = _WORD.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def chunk_text(text: str, max_words: int = 60) -> list[str]:
    """Split a document into word chunks, for indexing / retrieval.

    Splits on sentence boundaries first, then packs sentences into
    chunks of at most ``max_words`` words.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len((current + " " + sentence).split()) <= max_words:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks
