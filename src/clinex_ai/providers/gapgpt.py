"""GapGPT OpenAI-compatible adapters for LLM, Embedding, and Reranking roles."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Sequence
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from clinex_ai.providers.base import EmbeddingProviderError
from clinex_ai.schemas.common import clean_text

_TRANSIENT_OPENAI_ERRORS = (
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
    RateLimitError,
)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object cleanly even if the model wraps output in Markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}.")
    return parsed


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    vec = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0.0 else vec


class GapGPTLLMProvider:
    """OpenAI-compatible LLM adapter targeting the GapGPT gateway."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        base_url: str = "https://api.gapgpt.ir/v1",
        default_timeout_seconds: float = 20.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GapGPT API key must be configured via local `.env`.")
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._default_timeout = default_timeout_seconds
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self._async_client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def base_url(self) -> str:
        return self._base_url

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        timeout = timeout_seconds if timeout_seconds is not None else self._default_timeout
        resp = self._client.chat.completions.create(
            model=self._model_name,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
        content = resp.choices[0].message.content or "{}"
        return _extract_json_object(content)

    async def acomplete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        timeout = timeout_seconds if timeout_seconds is not None else self._default_timeout
        resp = await self._async_client.chat.completions.create(
            model=self._model_name,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
        content = resp.choices[0].message.content or "{}"
        return _extract_json_object(content)

    async def aclose(self) -> None:
        await self._async_client.close()


class GapGPTEmbeddingProvider:
    """Online embedding adapter using GapGPT `/v1/embeddings` (e.g., `gemini-embedding-2`)."""

    _KNOWN_DIMENSIONS: dict[str, int] = {
        "gemini-embedding-2": 3072,
        "gemini-embedding-001": 3072,
        "text-embedding-3-large": 3072,
        "text-embedding-3-small": 1536,
    }

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-embedding-2",
        base_url: str = "https://api.gapgpt.ir/v1",
        batch_size: int = 16,
        timeout_seconds: float = 8.0,
        max_retries: int = 1,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GapGPT API key must be configured via local `.env`.")
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._batch_size = max(1, batch_size)
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._dimension: int | None = self._KNOWN_DIMENSIONS.get(model_name)
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self._async_client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension
        vec = self.embed_query("clinex", already_cleaned=True)
        self._dimension = len(vec)
        return self._dimension

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned_texts = [t.strip() or " " for t in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(cleaned_texts), self._batch_size):
            batch = cleaned_texts[start : start + self._batch_size]
            resp = self._client.embeddings.create(
                model=self._model_name,
                input=batch,
                timeout=self._timeout,
            )
            sorted_data = sorted(resp.data, key=lambda item: item.index)
            for item in sorted_data:
                normed = _l2_normalize(item.embedding)
                if self._dimension is None:
                    self._dimension = len(normed)
                vectors.append(normed)
        return vectors

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        cleaned = text if already_cleaned else clean_text(text)
        prepared = cleaned.strip() or " "
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.embeddings.create(
                    model=self._model_name,
                    input=[prepared],
                    timeout=self._timeout,
                )
                normed = _l2_normalize(resp.data[0].embedding)
                if self._dimension is None:
                    self._dimension = len(normed)
                return normed
            except _TRANSIENT_OPENAI_ERRORS as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(0.25 * (attempt + 1))
            except Exception as exc:  # noqa: BLE001
                raise EmbeddingProviderError(
                    f"Embedding provider failed: {type(exc).__name__}",
                    reason="embedding_upstream_error",
                ) from exc
        raise EmbeddingProviderError(
            f"Embedding provider failed after {self._max_retries + 1} attempts: "
            f"{type(last_exc).__name__ if last_exc else 'unknown'}",
            reason="embedding_timeout_or_5xx",
        ) from last_exc

    async def aembed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        cleaned = text if already_cleaned else clean_text(text)
        prepared = cleaned.strip() or " "
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._async_client.embeddings.create(
                    model=self._model_name,
                    input=[prepared],
                    timeout=self._timeout,
                )
                normed = _l2_normalize(resp.data[0].embedding)
                if self._dimension is None:
                    self._dimension = len(normed)
                return normed
            except _TRANSIENT_OPENAI_ERRORS as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.25 * (attempt + 1))
            except Exception as exc:  # noqa: BLE001
                raise EmbeddingProviderError(
                    f"Async embedding provider failed: {type(exc).__name__}",
                    reason="embedding_upstream_error",
                ) from exc
        raise EmbeddingProviderError(
            f"Async embedding provider failed after {self._max_retries + 1} attempts: "
            f"{type(last_exc).__name__ if last_exc else 'unknown'}",
            reason="embedding_timeout_or_5xx",
        ) from last_exc

    async def aclose(self) -> None:
        await self._async_client.close()


class GapGPTRerankerProvider:
    """Listwise clinical relevance reranker powered by an injected LLMProvider."""

    def __init__(self, llm_provider: GapGPTLLMProvider) -> None:
        self._llm = llm_provider

    @property
    def model_name(self) -> str:
        return self._llm.model_name

    @staticmethod
    def _parse_rerank_scores(
        parsed: dict[str, Any],
        candidates: Sequence[tuple[int, str]],
        top_k: int,
    ) -> list[tuple[int, float]]:
        raw_scores = parsed.get("scores", [])
        valid_ids = {cid for cid, _ in candidates}
        ranked: list[tuple[int, float]] = []
        if isinstance(raw_scores, list):
            for entry in raw_scores:
                if not isinstance(entry, dict):
                    continue
                cid = entry.get("id")
                sc = entry.get("score")
                if isinstance(cid, int) and cid in valid_ids and isinstance(sc, (int, float)):
                    ranked.append((cid, max(0.0, min(1.0, float(sc)))))
        ranked.sort(key=lambda item: -item[1])
        return ranked[:top_k]

    def _build_rerank_prompts(
        self,
        query: str,
        candidates: Sequence[tuple[int, str]],
    ) -> tuple[str, str]:
        system_prompt = (
            "You are a non-diagnostic medical specialist matching reranker. "
            "Score each candidate doctor profile from 0.0 to 1.0 strictly by clinical specialty "
            "and research/fellowship relevance to the patient's complaint. "
            'Return JSON: {"scores": [{"id": <int>, "score": <float>}]}'
        )
        candidate_lines = [f"ID={cid}: {snippet[:350]}" for cid, snippet in candidates]
        user_prompt = f"Patient complaint: {query}\n\nCandidates:\n" + "\n".join(candidate_lines)
        return system_prompt, user_prompt

    def rerank(
        self,
        query: str,
        candidates: Sequence[tuple[int, str]],
        *,
        top_k: int = 10,
        timeout_seconds: float | None = None,
    ) -> list[tuple[int, float]]:
        if not candidates:
            return []
        system_prompt, user_prompt = self._build_rerank_prompts(query, candidates)
        parsed = self._llm.complete_json(
            system_prompt,
            user_prompt,
            timeout_seconds=timeout_seconds,
            max_tokens=400,
        )
        return self._parse_rerank_scores(parsed, candidates, top_k)

    async def arerank(
        self,
        query: str,
        candidates: Sequence[tuple[int, str]],
        *,
        top_k: int = 10,
        timeout_seconds: float | None = None,
    ) -> list[tuple[int, float]]:
        """Async listwise reranker powered by `acomplete_json` (P2-A12)."""
        if not candidates:
            return []
        system_prompt, user_prompt = self._build_rerank_prompts(query, candidates)
        parsed = await self._llm.acomplete_json(
            system_prompt,
            user_prompt,
            timeout_seconds=timeout_seconds,
            max_tokens=400,
        )
        return self._parse_rerank_scores(parsed, candidates, top_k)
