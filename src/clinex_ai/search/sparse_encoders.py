"""CPU Persian BM25 & Phonetic Character N-gram sparse encoders for Qdrant (Phase 2.5)."""

from __future__ import annotations

import zlib
from collections import Counter

from qdrant_client import models

from clinex_ai.nlp.phonetic import extract_phonetic_ngrams, tokenize_clinical_text

_SPARSE_HASH_MOD = 2_000_003


def _stable_index(token: str) -> int:
    """Return a deterministic unsigned integer bucket index across all Python processes."""
    return zlib.crc32(token.encode("utf-8")) % _SPARSE_HASH_MOD


def _counter_to_sparse_vector(counts: Counter[str]) -> models.SparseVector:
    """Convert token counts to a sorted Qdrant SparseVector (sublinear TF + Qdrant IDF)."""
    if not counts:
        return models.SparseVector(indices=[], values=[])
    bucket_weights: dict[int, float] = {}
    for token, freq in counts.items():
        idx = _stable_index(token)
        # Sublinear term-frequency scaling; Qdrant `Modifier.IDF` applies corpus IDF weights.
        tf_val = 1.0 + (0.5 * (freq - 1)) if freq > 1 else 1.0
        bucket_weights[idx] = bucket_weights.get(idx, 0.0) + tf_val
    sorted_items = sorted(bucket_weights.items())
    return models.SparseVector(
        indices=[idx for idx, _ in sorted_items],
        values=[val for _, val in sorted_items],
    )


def encode_persian_bm25_sparse(text: str) -> models.SparseVector:
    """Encode Persian/English clinical text into a custom Persian BM25 sparse vector."""
    tokens = tokenize_clinical_text(text, drop_stopwords=True)
    return _counter_to_sparse_vector(Counter(tokens))


def encode_phonetic_ngram_sparse(text: str) -> models.SparseVector:
    """Encode phonetically folded char 2/3-grams for fault-tolerant typo retrieval in Qdrant."""
    ngrams = extract_phonetic_ngrams(text, n_values=(2, 3))
    return _counter_to_sparse_vector(Counter(ngrams))
