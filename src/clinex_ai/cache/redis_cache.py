"""Exact versioned hash cache for embeddings and LLM signals (NEVER live SQL doctor flags).

Strict design rules:
- Keys are SHA-256 digests of `(namespace, normalized_query, model_name, alias_target,
  enrichment_version)` so any model/index/enrichment bump invalidates stale entries cleanly.
- NO speculative semantic caching is permitted.
- Live operational fields (`is_online`, `is_available`, `rating`, `review_count`) and final
  ranked doctor lists are NEVER cached here.
- Every cache operation is strictly Fail-Open so a Redis outage never breaks patient search.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Protocol

logger = logging.getLogger("clinex_ai.cache")


def build_versioned_cache_key(
    *,
    namespace: str,
    normalized_query: str,
    model_name: str,
    alias_target: str,
    enrichment_version: str,
) -> str:
    """Compute a deterministic version-tagged SHA-256 Redis key."""
    payload = json.dumps(
        {
            "ns": namespace,
            "q": normalized_query,
            "model": model_name,
            "alias": alias_target,
            "enr": enrichment_version,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"clinex:{namespace}:v1:{digest}"


class VersionedCacheProtocol(Protocol):
    """Async exact-hash cache contract decoupled from Redis."""

    async def aget_embedding(self, key: str) -> list[float] | None: ...

    async def aset_embedding(self, key: str, vector: list[float], *, ttl_seconds: int) -> None: ...

    async def aget_signals(self, key: str) -> dict[str, Any] | None: ...

    async def aset_signals(
        self, key: str, signals: dict[str, Any], *, ttl_seconds: int
    ) -> None: ...

    async def ping(self) -> bool: ...

    async def aclose(self) -> None: ...


class NoOpHashCache:
    """Disabled cache implementation used when `REDIS_URL` is unset."""

    async def aget_embedding(self, key: str) -> list[float] | None:
        _ = key
        return None

    async def aset_embedding(self, key: str, vector: list[float], *, ttl_seconds: int) -> None:
        _ = (key, vector, ttl_seconds)

    async def aget_signals(self, key: str) -> dict[str, Any] | None:
        _ = key
        return None

    async def aset_signals(self, key: str, signals: dict[str, Any], *, ttl_seconds: int) -> None:
        _ = (key, signals, ttl_seconds)

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class InMemoryHashCache:
    """Thread-safe TTL in-memory exact hash cache for deterministic async unit tests."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[float, str]] = {}

    def _get_raw(self, key: str) -> str | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, raw = item
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        return raw

    def _set_raw(self, key: str, value: str, ttl_seconds: int) -> None:
        self._store[key] = (time.monotonic() + max(1, ttl_seconds), value)

    async def aget_embedding(self, key: str) -> list[float] | None:
        raw = self._get_raw(key)
        if raw is None:
            return None
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [float(x) for x in parsed]
        return None

    async def aset_embedding(self, key: str, vector: list[float], *, ttl_seconds: int) -> None:
        self._set_raw(key, json.dumps(vector, separators=(",", ":")), ttl_seconds)

    async def aget_signals(self, key: str) -> dict[str, Any] | None:
        raw = self._get_raw(key)
        if raw is None:
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None

    async def aset_signals(self, key: str, signals: dict[str, Any], *, ttl_seconds: int) -> None:
        self._set_raw(
            key,
            json.dumps(signals, ensure_ascii=False, separators=(",", ":")),
            ttl_seconds,
        )

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        self._store.clear()


class RedisHashCache:
    """Fail-open async Redis exact-hash cache with a lightweight circuit breaker (P1-A07)."""

    def __init__(
        self,
        redis_url: str,
        *,
        socket_timeout_seconds: float = 0.25,
        circuit_breaker_seconds: float = 30.0,
    ) -> None:
        import redis.asyncio as aioredis

        self._circuit_breaker_seconds = max(0.0, circuit_breaker_seconds)
        self._breaker_open_until: float = 0.0
        self._client: Any = aioredis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=socket_timeout_seconds,
            socket_timeout=socket_timeout_seconds,
        )

    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self._breaker_open_until

    def _trip_breaker(self, exc: Exception, op: str) -> None:
        if self._circuit_breaker_seconds > 0:
            self._breaker_open_until = time.monotonic() + self._circuit_breaker_seconds
        logger.warning(
            "Redis %s failed (fail-open, breaker open %.0fs): %s",
            op,
            self._circuit_breaker_seconds,
            type(exc).__name__,
        )

    def _close_breaker(self) -> None:
        self._breaker_open_until = 0.0

    async def aget_embedding(self, key: str) -> list[float] | None:
        if self.circuit_open:
            return None
        try:
            raw = await self._client.get(key)
            self._close_breaker()
            if not raw:
                return None
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed:
                return [float(x) for x in parsed]
        except Exception as exc:  # noqa: BLE001 — strict Fail-Open on cache errors
            self._trip_breaker(exc, "embedding cache read")
        return None

    async def aset_embedding(self, key: str, vector: list[float], *, ttl_seconds: int) -> None:
        if not vector or self.circuit_open:
            return
        try:
            await self._client.set(
                key,
                json.dumps(vector, separators=(",", ":")),
                ex=max(1, ttl_seconds),
            )
            self._close_breaker()
        except Exception as exc:  # noqa: BLE001
            self._trip_breaker(exc, "embedding cache write")

    async def aget_signals(self, key: str) -> dict[str, Any] | None:
        if self.circuit_open:
            return None
        try:
            raw = await self._client.get(key)
            self._close_breaker()
            if not raw:
                return None
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except Exception as exc:  # noqa: BLE001
            self._trip_breaker(exc, "signals cache read")
        return None

    async def aset_signals(self, key: str, signals: dict[str, Any], *, ttl_seconds: int) -> None:
        if self.circuit_open:
            return
        try:
            await self._client.set(
                key,
                json.dumps(signals, ensure_ascii=False, separators=(",", ":")),
                ex=max(1, ttl_seconds),
            )
            self._close_breaker()
        except Exception as exc:  # noqa: BLE001
            self._trip_breaker(exc, "signals cache write")

    async def ping(self) -> bool:
        if self.circuit_open:
            return False
        try:
            ok = bool(await self._client.ping())
            if ok:
                self._close_breaker()
            return ok
        except Exception as exc:  # noqa: BLE001
            self._trip_breaker(exc, "ping")
            return False

    async def aclose(self) -> None:
        try:
            await self._client.aclose()
        except Exception:  # noqa: BLE001
            pass
