"""Replaceable Adapter Pattern interfaces for LLMs, embeddings, and rerankers (Phase 2.5)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class LLMProvider(Protocol):
    """Abstract contract for structured JSON LLM inference (API or future self-hosted)."""

    @property
    def model_name(self) -> str:
        ...

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        ...


class EmbeddingProvider(Protocol):
    """Abstract contract for dense text embeddings (decoupled from FastEmbed or remote APIs)."""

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


class RerankerProvider(Protocol):
    """Abstract contract for reranking candidate doctor profiles against a clinical query."""

    @property
    def model_name(self) -> str:
        ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[int, str]],
        *,
        top_k: int = 10,
        timeout_seconds: float | None = None,
    ) -> list[tuple[int, float]]:
        ...
