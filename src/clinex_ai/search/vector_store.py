"""Qdrant vector store with mandatory Alias support and 4-leg hybrid retrieval (Phase 2.5)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from clinex_ai.core.config import resolve_project_root

_PROJECT_ROOT = resolve_project_root()


def _is_missing_collection_error(exc: Exception) -> bool:
    """Detect whether a Qdrant local or HTTP exception indicates a missing collection."""
    if isinstance(exc, UnexpectedResponse) and exc.status_code == 404:
        return True
    if isinstance(exc, ValueError) and "not found" in str(exc).lower():
        return True
    return False


def _resolve_qdrant_path(raw_path: str) -> str:
    """Resolve relative local Qdrant storage paths against project root when needed."""
    if raw_path == ":memory:":
        return raw_path
    candidate = Path(raw_path)
    if candidate.is_absolute():
        candidate.mkdir(parents=True, exist_ok=True)
        return str(candidate)
    if candidate.exists() or candidate.parent.exists():
        candidate.mkdir(parents=True, exist_ok=True)
        return str(candidate)
    root_candidate = (_PROJECT_ROOT / candidate).resolve()
    root_candidate.mkdir(parents=True, exist_ok=True)
    return str(root_candidate)


def _dot_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product (cosine similarity for L2-normalized vectors) clamped to [0, 1]."""
    if not a or len(a) != len(b):
        return 0.0
    total = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    return max(0.0, min(1.0, total))


def _blend_dual_dense_cosines(
    cos_bio: float,
    cos_br: float,
    *,
    has_bio: bool,
    has_br: bool,
) -> float:
    """Calibrated 0.70/0.30 weighted blending resolving unweighted max (Decision 08)."""
    if has_bio and has_br:
        hi = max(cos_bio, cos_br)
        lo = min(cos_bio, cos_br)
        return max(0.0, min(1.0, 0.70 * hi + 0.30 * lo))
    if has_bio:
        return max(0.0, min(1.0, cos_bio))
    if has_br:
        return max(0.0, min(1.0, cos_br))
    return 0.0


@dataclass(frozen=True, slots=True)
class VectorHit:
    """Single semantic/hybrid search hit returned by Qdrant."""

    doctor_id: int
    score: float
    payload: dict[str, Any] | None = None


class QdrantVectorStore:
    """Qdrant client wrapper with remote/local/`:memory:` modes, aliases, and 4-leg RRF."""

    def __init__(
        self,
        *,
        collection_name: str,
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self._collection_name = collection_name
        self._is_local = False
        self._local_path: Path | None = None
        self._local_aliases: dict[str, str] = {}

        if client is not None:
            self._client = client
        elif path is not None:
            self._is_local = True
            resolved = _resolve_qdrant_path(path)
            if resolved == ":memory:":
                self._client = QdrantClient(location=resolved)
            else:
                self._local_path = Path(resolved)
                self._client = QdrantClient(path=resolved)
                self._load_local_aliases()
        else:
            self._client = QdrantClient(url=url or "http://localhost:6333", api_key=api_key)

    @property
    def collection_name(self) -> str:
        return self._collection_name

    # --- Mandatory Qdrant Alias Support (Blue-Green Re-Indexing) ---

    def _alias_file(self) -> Path | None:
        if self._local_path is None:
            return None
        return self._local_path / ".clinex_aliases.json"

    def _load_local_aliases(self) -> None:
        af = self._alias_file()
        if af is not None and af.is_file():
            try:
                raw = json.loads(af.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._local_aliases = {str(k): str(v) for k, v in raw.items()}
            except Exception:  # noqa: BLE001
                self._local_aliases = {}

    def set_alias(self, alias_name: str, physical_collection: str) -> None:
        """Atomically point an alias to a versioned physical Qdrant collection."""
        if not self._is_local:
            existing_aliases = {a.alias_name for a in self._client.get_aliases().aliases}
            ops: list[models.AliasOperations] = []
            if alias_name in existing_aliases:
                ops.append(
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=alias_name)
                    )
                )
            ops.append(
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=physical_collection,
                        alias_name=alias_name,
                    )
                )
            )
            self._client.update_collection_aliases(change_aliases_operations=ops)
            return
        self._local_aliases[alias_name] = physical_collection
        af = self._alias_file()
        if af is not None:
            af.write_text(
                json.dumps(self._local_aliases, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def resolve_collection_name(self, name_or_alias: str | None = None) -> str:
        """Resolve an alias to its active physical collection (falls back to name directly)."""
        target = name_or_alias or self._collection_name
        if self._is_local:
            self._load_local_aliases()
            return self._local_aliases.get(target, target)
        return target

    # --- Legacy Single-Vector Collection Support (Phase 2 Backward Compatibility) ---

    def ensure_collection(
        self,
        vector_size: int,
        *,
        recreate_on_mismatch: bool = False,
        collection_name: str | None = None,
    ) -> None:
        """Create a single-vector cosine collection idempotently and verify dimensions."""
        target = self.resolve_collection_name(collection_name)
        if not self._client.collection_exists(target):
            self._client.create_collection(
                collection_name=target,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            self._create_payload_indexes(target)
            return

        info = self._client.get_collection(target)
        vectors_cfg = info.config.params.vectors
        if isinstance(vectors_cfg, models.VectorParams) and vectors_cfg.size != vector_size:
            if not recreate_on_mismatch:
                raise ValueError(
                    f"Qdrant collection '{target}' expects dimension "
                    f"{vectors_cfg.size}, but active embedder produces {vector_size}."
                )
            self._client.delete_collection(target)
            self._client.create_collection(
                collection_name=target,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            self._create_payload_indexes(target)

    # --- Phase 2.5 4-Leg Hybrid Named+Sparse Collection Support ---

    def ensure_hybrid_collection(
        self,
        vector_size: int,
        *,
        collection_name: str,
        recreate_on_mismatch: bool = False,
    ) -> None:
        """Create 4-leg hybrid collection (bio/bridge dense + bm25/phonetic sparse)."""
        vectors_cfg = {
            "bio_dense": models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
            "bridge_dense": models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        }
        sparse_cfg = {
            "lexical_bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
            "phonetic_ngram": models.SparseVectorParams(modifier=models.Modifier.IDF),
        }
        if not self._client.collection_exists(collection_name):
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_cfg,
                sparse_vectors_config=sparse_cfg,
            )
            self._create_payload_indexes(collection_name)
            return

        info = self._client.get_collection(collection_name)
        existing_vecs = info.config.params.vectors
        mismatch = (
            not isinstance(existing_vecs, dict)
            or "bio_dense" not in existing_vecs
            or "bridge_dense" not in existing_vecs
            or existing_vecs["bio_dense"].size != vector_size
        )
        if mismatch:
            if not recreate_on_mismatch:
                raise ValueError(
                    f"Hybrid Qdrant collection '{collection_name}' schema/dimension mismatch."
                )
            self._client.delete_collection(collection_name)
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_cfg,
                sparse_vectors_config=sparse_cfg,
            )
            self._create_payload_indexes(collection_name)

    def _create_payload_indexes(self, collection_name: str) -> None:
        """Register payload indexes when connected to a remote Qdrant server."""
        if self._is_local:
            return
        self._client.create_payload_index(
            collection_name=collection_name,
            field_name="specialty_slug",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    def upsert_points(
        self,
        points: Sequence[models.PointStruct],
        *,
        collection_name: str | None = None,
    ) -> None:
        """Upsert doctor or bridge vectors idempotently."""
        if not points:
            return
        target = self.resolve_collection_name(collection_name)
        self._client.upsert(
            collection_name=target,
            points=list(points),
            wait=True,
        )

    def list_point_ids(self, *, collection_name: str | None = None) -> set[int]:
        """Return all integer doctor IDs currently stored in the target collection."""
        target = self.resolve_collection_name(collection_name)
        if not self._client.collection_exists(target):
            return set()
        ids: set[int] = set()
        next_offset: Any = None
        while True:
            records, next_offset = self._client.scroll(
                collection_name=target,
                limit=256,
                offset=next_offset,
                with_payload=False,
                with_vectors=False,
            )
            for rec in records:
                if isinstance(rec.id, int):
                    ids.add(rec.id)
            if next_offset is None:
                break
        return ids

    def delete_ids(
        self,
        point_ids: Sequence[int],
        *,
        collection_name: str | None = None,
    ) -> int:
        """Delete the specified integer doctor IDs from Qdrant without extra scrolling."""
        if not point_ids:
            return 0
        target = self.resolve_collection_name(collection_name)
        self._client.delete(
            collection_name=target,
            points_selector=models.PointIdsList(points=list(point_ids)),
            wait=True,
        )
        return len(point_ids)

    def is_hybrid_collection(self, collection_name: str | None = None) -> bool:
        """Return True if the resolved collection uses Phase 2.5 named hybrid vectors."""
        target = self.resolve_collection_name(collection_name)
        try:
            if not self._client.collection_exists(target):
                return False
            info = self._client.get_collection(target)
            vecs = info.config.params.vectors
            return isinstance(vecs, dict) and "bio_dense" in vecs and "bridge_dense" in vecs
        except Exception:  # noqa: BLE001
            return False

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        specialty_slug: str | None = None,
        collection_name: str | None = None,
    ) -> list[VectorHit]:
        """Run single-vector cosine similarity search with optional static specialty filter."""
        target = self.resolve_collection_name(collection_name)
        conditions: list[models.Condition] = []
        if specialty_slug is not None:
            conditions.append(
                models.FieldCondition(
                    key="specialty_slug",
                    match=models.MatchValue(value=specialty_slug),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None
        try:
            response = self._client.query_points(
                collection_name=target,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return []
            raise

        hits: list[VectorHit] = []
        for pt in response.points:
            if isinstance(pt.id, int):
                payload = dict(pt.payload) if isinstance(pt.payload, dict) else None
                hits.append(VectorHit(doctor_id=pt.id, score=float(pt.score), payload=payload))
        return hits

    def search_hybrid(
        self,
        *,
        query_vector: list[float],
        bm25_sparse: models.SparseVector,
        phonetic_sparse: models.SparseVector,
        expanded_query_vector: list[float] | None = None,
        limit: int,
        specialty_slug: str | None = None,
        collection_name: str | None = None,
    ) -> list[VectorHit]:
        """Execute 4-leg Qdrant Prefetch + RRF and compute calibrated semantic relevance score."""
        target = self.resolve_collection_name(collection_name)
        if not self.is_hybrid_collection(target):
            return self.search(
                query_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target,
            )

        conditions: list[models.Condition] = []
        if specialty_slug is not None:
            conditions.append(
                models.FieldCondition(
                    key="specialty_slug",
                    match=models.MatchValue(value=specialty_slug),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None

        bridge_vec = expanded_query_vector if expanded_query_vector is not None else query_vector
        prefetch_limit = max(limit, 40)
        prefetches: list[models.Prefetch] = [
            models.Prefetch(
                query=query_vector,
                using="bio_dense",
                filter=query_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=bridge_vec,
                using="bridge_dense",
                filter=query_filter,
                limit=prefetch_limit,
            ),
        ]
        if bm25_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=bm25_sparse,
                    using="lexical_bm25",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if phonetic_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=phonetic_sparse,
                    using="phonetic_ngram",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )

        try:
            response = self._client.query_points(
                collection_name=target,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
                with_vectors=["bio_dense", "bridge_dense"],
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return []
            raise

        max_rrf = 0.5 * len(prefetches)
        hits: list[VectorHit] = []
        for pt in response.points:
            if not isinstance(pt.id, int):
                continue
            rrf_norm = max(0.0, min(1.0, float(pt.score) / max_rrf)) if max_rrf > 0 else 0.0
            dense_cos = rrf_norm
            if isinstance(pt.vector, dict):
                bio_v = pt.vector.get("bio_dense")
                br_v = pt.vector.get("bridge_dense")
                has_bio = (
                    isinstance(bio_v, list) and bool(bio_v) and isinstance(bio_v[0], (int, float))
                )
                has_br = (
                    isinstance(br_v, list) and bool(br_v) and isinstance(br_v[0], (int, float))
                )
                cos_bio = _dot_cosine(query_vector, bio_v) if has_bio else 0.0  # type: ignore[arg-type]
                cos_br = _dot_cosine(bridge_vec, br_v) if has_br else 0.0  # type: ignore[arg-type]
                dense_cos = _blend_dual_dense_cosines(
                    cos_bio, cos_br, has_bio=has_bio, has_br=has_br
                )
            # Combine calibrated dense alignment (80%) with 4-leg fault-tolerant RRF (20%)
            blended = max(0.0, min(1.0, 0.80 * dense_cos + 0.20 * rrf_norm))
            payload = dict(pt.payload) if isinstance(pt.payload, dict) else None
            hits.append(VectorHit(doctor_id=pt.id, score=blended, payload=payload))

        hits.sort(key=lambda h: -h.score)
        return hits

    def search_sparse_only(
        self,
        *,
        bm25_sparse: models.SparseVector,
        phonetic_sparse: models.SparseVector,
        limit: int,
        specialty_slug: str | None = None,
        collection_name: str | None = None,
    ) -> list[VectorHit]:
        """Degraded Fail-Open retrieval using local Qdrant sparse legs only (BM25 + Phonetic)."""
        target = self.resolve_collection_name(collection_name)
        conditions: list[models.Condition] = []
        if specialty_slug is not None:
            conditions.append(
                models.FieldCondition(
                    key="specialty_slug",
                    match=models.MatchValue(value=specialty_slug),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None
        prefetch_limit = max(limit, 40)
        prefetches: list[models.Prefetch] = []
        if bm25_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=bm25_sparse,
                    using="lexical_bm25",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if phonetic_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=phonetic_sparse,
                    using="phonetic_ngram",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if not prefetches:
            return []
        try:
            response = self._client.query_points(
                collection_name=target,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return []
            raise

        max_rrf = 0.5 * len(prefetches)
        hits: list[VectorHit] = []
        for pt in response.points:
            if not isinstance(pt.id, int):
                continue
            norm_score = max(0.0, min(1.0, float(pt.score) / max_rrf)) if max_rrf > 0 else 0.0
            payload = dict(pt.payload) if isinstance(pt.payload, dict) else None
            hits.append(VectorHit(doctor_id=pt.id, score=norm_score, payload=payload))
        hits.sort(key=lambda h: -h.score)
        return hits

    def count(self, *, collection_name: str | None = None) -> int:
        """Return total vectors currently indexed in the resolved collection."""
        target = self.resolve_collection_name(collection_name)
        if not self._client.collection_exists(target):
            return 0
        result = self._client.count(collection_name=target, exact=True)
        return int(result.count)

    def close(self) -> None:
        """Close the underlying Qdrant client cleanly."""
        self._client.close()


class AsyncQdrantVectorStore:
    """Async Qdrant wrapper supporting remote HTTP server (native aliases) and local fallback."""

    def __init__(
        self,
        *,
        collection_name: str,
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
        sync_store: QdrantVectorStore | None = None,
        alias_ttl_seconds: float = 30.0,
        hybrid_cache_ttl_seconds: float = 30.0,
    ) -> None:
        self._collection_name = collection_name
        self._sync_fallback: QdrantVectorStore | None = sync_store
        self._async_client: AsyncQdrantClient | None = None
        self._alias_ttl_seconds = max(0.0, alias_ttl_seconds)
        self._hybrid_cache_ttl_seconds = max(0.0, hybrid_cache_ttl_seconds)
        self._alias_cache: dict[str, tuple[float, str]] = {}
        self._hybrid_cache: dict[str, tuple[float, bool]] = {}
        if sync_store is not None:
            return
        if path is not None:
            self._sync_fallback = QdrantVectorStore(collection_name=collection_name, path=path)
            return
        self._async_client = AsyncQdrantClient(
            url=url or "http://localhost:6333",
            api_key=api_key,
            timeout=15,
        )

    @property
    def collection_name(self) -> str:
        return self._collection_name

    async def is_hybrid_collection(
        self,
        collection_name: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> bool:
        target = collection_name or self._collection_name
        now = time.monotonic()
        if not force_refresh and self._hybrid_cache_ttl_seconds > 0:
            cached = self._hybrid_cache.get(target)
            if cached is not None and now < cached[0]:
                return cached[1]
        if self._sync_fallback is not None:
            result = await asyncio.to_thread(self._sync_fallback.is_hybrid_collection, target)
            if self._hybrid_cache_ttl_seconds > 0:
                self._hybrid_cache[target] = (now + self._hybrid_cache_ttl_seconds, result)
            return result
        assert self._async_client is not None
        try:
            if not await self._async_client.collection_exists(target):
                return False
            info = await self._async_client.get_collection(target)
            vecs = info.config.params.vectors
            result = isinstance(vecs, dict) and "bio_dense" in vecs and "bridge_dense" in vecs
            if self._hybrid_cache_ttl_seconds > 0:
                self._hybrid_cache[target] = (now + self._hybrid_cache_ttl_seconds, result)
            return result
        except Exception:  # noqa: BLE001
            return False

    async def search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        specialty_slug: str | None = None,
        collection_name: str | None = None,
    ) -> list[VectorHit]:
        target = collection_name or self._collection_name
        if self._sync_fallback is not None:
            return await asyncio.to_thread(
                self._sync_fallback.search,
                query_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target,
            )
        assert self._async_client is not None
        conditions: list[models.Condition] = []
        if specialty_slug is not None:
            conditions.append(
                models.FieldCondition(
                    key="specialty_slug",
                    match=models.MatchValue(value=specialty_slug),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None
        try:
            response = await self._async_client.query_points(
                collection_name=target,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return []
            raise
        hits: list[VectorHit] = []
        for pt in response.points:
            if isinstance(pt.id, int):
                payload = dict(pt.payload) if isinstance(pt.payload, dict) else None
                hits.append(VectorHit(doctor_id=pt.id, score=float(pt.score), payload=payload))
        return hits

    async def search_hybrid(
        self,
        *,
        query_vector: list[float],
        bm25_sparse: models.SparseVector,
        phonetic_sparse: models.SparseVector,
        expanded_query_vector: list[float] | None = None,
        limit: int,
        specialty_slug: str | None = None,
        collection_name: str | None = None,
    ) -> list[VectorHit]:
        target = collection_name or self._collection_name
        if self._sync_fallback is not None:
            return await asyncio.to_thread(
                self._sync_fallback.search_hybrid,
                query_vector=query_vector,
                bm25_sparse=bm25_sparse,
                phonetic_sparse=phonetic_sparse,
                expanded_query_vector=expanded_query_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target,
            )
        if not await self.is_hybrid_collection(target):
            return await self.search(
                query_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target,
            )
        assert self._async_client is not None
        conditions: list[models.Condition] = []
        if specialty_slug is not None:
            conditions.append(
                models.FieldCondition(
                    key="specialty_slug",
                    match=models.MatchValue(value=specialty_slug),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None
        bridge_vec = expanded_query_vector if expanded_query_vector is not None else query_vector
        prefetch_limit = max(limit, 40)
        prefetches: list[models.Prefetch] = [
            models.Prefetch(
                query=query_vector,
                using="bio_dense",
                filter=query_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=bridge_vec,
                using="bridge_dense",
                filter=query_filter,
                limit=prefetch_limit,
            ),
        ]
        if bm25_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=bm25_sparse,
                    using="lexical_bm25",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if phonetic_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=phonetic_sparse,
                    using="phonetic_ngram",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        try:
            response = await self._async_client.query_points(
                collection_name=target,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
                with_vectors=["bio_dense", "bridge_dense"],
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return []
            raise

        max_rrf = 0.5 * len(prefetches)
        hits: list[VectorHit] = []
        for pt in response.points:
            if not isinstance(pt.id, int):
                continue
            rrf_norm = max(0.0, min(1.0, float(pt.score) / max_rrf)) if max_rrf > 0 else 0.0
            dense_cos = rrf_norm
            if isinstance(pt.vector, dict):
                bio_v = pt.vector.get("bio_dense")
                br_v = pt.vector.get("bridge_dense")
                has_bio = (
                    isinstance(bio_v, list) and bool(bio_v) and isinstance(bio_v[0], (int, float))
                )
                has_br = (
                    isinstance(br_v, list) and bool(br_v) and isinstance(br_v[0], (int, float))
                )
                cos_bio = _dot_cosine(query_vector, bio_v) if has_bio else 0.0  # type: ignore[arg-type]
                cos_br = _dot_cosine(bridge_vec, br_v) if has_br else 0.0  # type: ignore[arg-type]
                dense_cos = _blend_dual_dense_cosines(
                    cos_bio, cos_br, has_bio=has_bio, has_br=has_br
                )
            blended = max(0.0, min(1.0, 0.80 * dense_cos + 0.20 * rrf_norm))
            payload = dict(pt.payload) if isinstance(pt.payload, dict) else None
            hits.append(VectorHit(doctor_id=pt.id, score=blended, payload=payload))
        hits.sort(key=lambda h: -h.score)
        return hits

    async def search_sparse_only(
        self,
        *,
        bm25_sparse: models.SparseVector,
        phonetic_sparse: models.SparseVector,
        limit: int,
        specialty_slug: str | None = None,
        collection_name: str | None = None,
    ) -> list[VectorHit]:
        target = collection_name or self._collection_name
        if self._sync_fallback is not None:
            return await asyncio.to_thread(
                self._sync_fallback.search_sparse_only,
                bm25_sparse=bm25_sparse,
                phonetic_sparse=phonetic_sparse,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target,
            )
        assert self._async_client is not None
        conditions: list[models.Condition] = []
        if specialty_slug is not None:
            conditions.append(
                models.FieldCondition(
                    key="specialty_slug",
                    match=models.MatchValue(value=specialty_slug),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None
        prefetch_limit = max(limit, 40)
        prefetches: list[models.Prefetch] = []
        if bm25_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=bm25_sparse,
                    using="lexical_bm25",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if phonetic_sparse.indices:
            prefetches.append(
                models.Prefetch(
                    query=phonetic_sparse,
                    using="phonetic_ngram",
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if not prefetches:
            return []
        try:
            response = await self._async_client.query_points(
                collection_name=target,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return []
            raise
        max_rrf = 0.5 * len(prefetches)
        hits: list[VectorHit] = []
        for pt in response.points:
            if not isinstance(pt.id, int):
                continue
            norm_score = max(0.0, min(1.0, float(pt.score) / max_rrf)) if max_rrf > 0 else 0.0
            payload = dict(pt.payload) if isinstance(pt.payload, dict) else None
            hits.append(VectorHit(doctor_id=pt.id, score=norm_score, payload=payload))
        hits.sort(key=lambda h: -h.score)
        return hits

    async def resolve_alias_target(
        self,
        alias_name: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> str:
        """Resolve a Qdrant alias with bounded TTL so blue-green swaps propagate live (P1-A06)."""
        target = alias_name or self._collection_name
        now = time.monotonic()
        if not force_refresh and self._alias_ttl_seconds > 0:
            cached = self._alias_cache.get(target)
            if cached is not None and now < cached[0]:
                return cached[1]
        if self._sync_fallback is not None:
            resolved = await asyncio.to_thread(
                self._sync_fallback.resolve_collection_name, target
            )
            if self._alias_ttl_seconds > 0:
                self._alias_cache[target] = (now + self._alias_ttl_seconds, resolved)
            return resolved
        assert self._async_client is not None
        try:
            aliases_resp = await self._async_client.get_aliases()
            for entry in aliases_resp.aliases:
                if entry.alias_name == target:
                    if self._alias_ttl_seconds > 0:
                        self._alias_cache[target] = (
                            now + self._alias_ttl_seconds,
                            entry.collection_name,
                        )
                    return entry.collection_name
        except Exception:  # noqa: BLE001 — fall back to alias string cleanly
            return target
        if self._alias_ttl_seconds > 0:
            self._alias_cache[target] = (now + self._alias_ttl_seconds, target)
        return target

    async def count(self, *, collection_name: str | None = None) -> int:
        target = collection_name or self._collection_name
        if self._sync_fallback is not None:
            return await asyncio.to_thread(self._sync_fallback.count, collection_name=target)
        assert self._async_client is not None
        if not await self._async_client.collection_exists(target):
            return 0
        res = await self._async_client.count(collection_name=target, exact=True)
        return int(res.count)

    async def health_check(self) -> bool:
        try:
            if self._sync_fallback is not None:
                _ = await self.count()
                return True
            assert self._async_client is not None
            await self._async_client.get_collections()
            return True
        except Exception:  # noqa: BLE001
            return False

    async def aclose(self) -> None:
        if self._async_client is not None:
            await self._async_client.close()
        elif self._sync_fallback is not None:
            await asyncio.to_thread(self._sync_fallback.close)
