"""Multilingual text embedding provider and doctor passage formatter (Phase 2, Step 2)."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from typing import Any, Protocol

from clinex_ai.db.models import Doctor
from clinex_ai.etl.pipeline import extract_deduped_subspecialties
from clinex_ai.schemas.common import clean_text

_QWEN3_QUERY_PREFIX = (
    "Instruct: Given a patient symptom description, retrieve matching medical specialists.\n"
    "Query: "
)
_TOKEN_SPECIAL_MARGIN = 10
_CHUNK_OVERLAP_RATIO = 0.20


def _l2_normalize_weighted_mean(
    vectors: Sequence[Sequence[float]],
    weights: Sequence[float] | None = None,
) -> list[float]:
    """Compute a weighted mean of embedding vectors and L2-normalize for cosine search."""
    if len(vectors) == 1:
        vec = [float(x) for x in vectors[0]]
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm > 0.0 else vec

    dim = len(vectors[0])
    resolved_weights: Sequence[float] = weights if weights is not None else [1.0] * len(vectors)
    total_w = sum(resolved_weights) or 1.0
    acc = [0.0] * dim
    for chunk_vec, w in zip(vectors, resolved_weights, strict=True):
        for i, val in enumerate(chunk_vec):
            acc[i] += float(val) * w
    acc = [val / total_w for val in acc]
    norm = math.sqrt(sum(x * x for x in acc))
    return [x / norm for x in acc] if norm > 0.0 else acc


def chunk_text_with_tokenizer(
    text: str,
    tokenizer: Any,
    max_tokens: int,
    *,
    overlap_ratio: float = _CHUNK_OVERLAP_RATIO,
) -> list[str]:
    """Split text into overlapping UTF-8 chunks that never exceed `max_tokens`.

    Uses character offsets from an untruncated Rust `tokenizers.Tokenizer` so Persian
    characters and ZWNJ (`\\u200c`) are preserved verbatim without re-decoding artifacts.
    """
    if not text or max_tokens <= 0:
        return [text] if text else []

    encoding = tokenizer.encode(text, add_special_tokens=False)
    offsets: list[tuple[int, int]] = encoding.offsets
    total_tokens = len(offsets)
    if total_tokens <= max_tokens:
        return [text]

    stride = max(16, int(max_tokens * (1.0 - overlap_ratio)))
    chunks: list[str] = []
    start = 0
    while start < total_tokens:
        end = min(start + max_tokens, total_tokens)
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        snippet = text[char_start:char_end].strip()
        if snippet:
            chunks.append(snippet)
        if end >= total_tokens:
            break
        start += stride
    return chunks or [text]


class EmbedderProtocol(Protocol):
    """Minimal embedding provider contract decoupled from any specific ML runtime."""

    @property
    def model_name(self) -> str:
        ...

    @property
    def dimension(self) -> int:
        ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        ...


def build_doctor_passage(doctor: Doctor) -> str:
    """Build a compact, high-signal semantic passage prioritizing specialty, focus, and bio."""
    parts: list[str] = []
    if doctor.specialty is not None:
        parts.append(f"تخصص: {doctor.specialty.name_fa} ({doctor.specialty.name_en})")

    metadata = doctor.metadata_json or {}
    title = metadata.get("title")
    if isinstance(title, str) and title.strip():
        parts.append(f"عنوان: {clean_text(title)}")

    clean_subs = extract_deduped_subspecialties(doctor.bio, metadata)
    if clean_subs:
        parts.append("حوزه‌های تخصصی: " + "، ".join(clean_subs))

    parts.append(clean_text(doctor.bio))
    return " | ".join(parts)


def _resolve_prefixes(model_name: str) -> tuple[str, str]:
    """Return `(query_prefix, passage_prefix)` appropriate for the configured embedding model."""
    lower = model_name.lower()
    if "e5" in lower:
        return ("query: ", "passage: ")
    if "embeddinggemma" in lower:
        return ("task: search result | query: ", "title: none | text: ")
    if "qwen3" in lower and "embedding" in lower:
        return (_QWEN3_QUERY_PREFIX, "")
    return ("", "")


class FastEmbedder:
    """ONNX-based multilingual embedder powered by `fastembed` with token-aware passage chunking."""

    def __init__(self, model_name: str, *, batch_size: int = 32) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: Any = None
        self._chunk_tokenizer: Any = None
        self._max_query_chunk_tokens: int | None = None
        self._max_passage_chunk_tokens: int | None = None
        self._model_lock = threading.Lock()
        self._dimension: int | None = None
        self._query_prefix, self._passage_prefix = _resolve_prefixes(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                from fastembed import TextEmbedding

                model = TextEmbedding(model_name=self._model_name)
                self._init_chunk_tokenizer(model)
                self._model = model
            return self._model

    def _init_chunk_tokenizer(self, model: Any) -> None:
        """Clone the model's tokenizer without truncation so long bios are chunked losslessly."""
        inner = getattr(model, "model", None)
        base_tok = getattr(inner, "tokenizer", None)
        if base_tok is None or not hasattr(base_tok, "to_str"):
            return
        trunc = getattr(base_tok, "truncation", None)
        max_len = int(trunc.get("max_length", 0)) if isinstance(trunc, dict) else 0
        if max_len <= _TOKEN_SPECIAL_MARGIN:
            return
        from tokenizers import Tokenizer

        cloned = Tokenizer.from_str(base_tok.to_str())
        cloned.no_truncation()
        cloned.no_padding()
        query_prefix_tokens = (
            len(cloned.encode(self._query_prefix, add_special_tokens=False).ids)
            if self._query_prefix
            else 0
        )
        passage_prefix_tokens = (
            len(cloned.encode(self._passage_prefix, add_special_tokens=False).ids)
            if self._passage_prefix
            else 0
        )
        self._chunk_tokenizer = cloned
        self._max_query_chunk_tokens = max(
            16, max_len - _TOKEN_SPECIAL_MARGIN - query_prefix_tokens
        )
        self._max_passage_chunk_tokens = max(
            16, max_len - _TOKEN_SPECIAL_MARGIN - passage_prefix_tokens
        )

    @property
    def dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension
        from fastembed import TextEmbedding

        for info in TextEmbedding.list_supported_models():
            if info.get("model") == self._model_name:
                dim = int(info["dim"])
                self._dimension = dim
                return dim
        # Fallback: inspect a single embedding vector
        sample = self.embed_query("clinex", already_cleaned=True)
        self._dimension = len(sample)
        return self._dimension

    def _chunk_text(self, text: str, *, is_query: bool = False) -> list[str]:
        max_tokens = (
            self._max_query_chunk_tokens if is_query else self._max_passage_chunk_tokens
        )
        if self._chunk_tokenizer is None or max_tokens is None:
            return [text]
        chunks = chunk_text_with_tokenizer(text, self._chunk_tokenizer, max_tokens)
        return chunks or [text]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()

        flat_chunks: list[str] = []
        chunk_slices: list[tuple[int, int]] = []
        for raw_text in texts:
            chunks = self._chunk_text(raw_text, is_query=False)
            start_idx = len(flat_chunks)
            for chunk in chunks:
                flat_chunks.append(
                    f"{self._passage_prefix}{chunk}" if self._passage_prefix else chunk
                )
            chunk_slices.append((start_idx, len(flat_chunks)))

        all_vectors = [
            vec.tolist() for vec in model.embed(flat_chunks, batch_size=self._batch_size)
        ]

        pooled: list[list[float]] = []
        for start_idx, end_idx in chunk_slices:
            group = all_vectors[start_idx:end_idx]
            # Slightly upweight chunk 0 (specialty + title + subspecialties + opening summary)
            # while still encoding 100% of remaining bio chunks with zero truncation.
            weights = [1.5] + [1.0] * (len(group) - 1) if len(group) > 1 else None
            pooled.append(_l2_normalize_weighted_mean(group, weights=weights))
        return pooled

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        cleaned = text if already_cleaned else clean_text(text)
        model = self._get_model()
        chunks = self._chunk_text(cleaned, is_query=True)
        prepared = [f"{self._query_prefix}{c}" if self._query_prefix else c for c in chunks]
        vectors = [vec.tolist() for vec in model.embed(prepared, batch_size=len(prepared))]
        return _l2_normalize_weighted_mean(vectors)

    async def aembed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        import asyncio

        return await asyncio.to_thread(self.embed_query, text, already_cleaned=already_cleaned)
