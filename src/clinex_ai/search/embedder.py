"""Multilingual text embedding provider and doctor passage formatter (Phase 2, Step 2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from clinex_ai.db.models import Doctor
from clinex_ai.schemas.common import clean_text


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

    def embed_query(self, text: str) -> list[float]:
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

    subspecialties = metadata.get("subspecialties")
    if isinstance(subspecialties, list):
        clean_subs = [clean_text(s) for s in subspecialties if isinstance(s, str) and s.strip()]
        if clean_subs:
            parts.append("حوزه‌های تخصصی: " + "، ".join(clean_subs))

    parts.append(clean_text(doctor.bio))
    return " | ".join(parts)


class FastEmbedder:
    """ONNX-based multilingual embedder powered by `fastembed` (no PyTorch overhead)."""

    def __init__(self, model_name: str, *, batch_size: int = 32) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: Any = None
        self._dimension: int | None = None
        self._uses_e5_prefixes = "e5" in model_name.lower()

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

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
        sample = self.embed_query("clinex")
        self._dimension = len(sample)
        return self._dimension

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = [
            f"passage: {t}" if self._uses_e5_prefixes else t
            for t in texts
        ]
        model = self._get_model()
        vectors = model.embed(prepared, batch_size=self._batch_size)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        cleaned = clean_text(text)
        prepared = f"query: {cleaned}" if self._uses_e5_prefixes else cleaned
        model = self._get_model()
        vectors = list(model.embed([prepared], batch_size=1))
        return [float(x) for x in vectors[0].tolist()]
