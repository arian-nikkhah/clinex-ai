"""Qdrant vector store client and collection management (Phase 2, Step 1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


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


@dataclass(frozen=True, slots=True)
class VectorHit:
    """Single semantic search hit returned by Qdrant."""

    doctor_id: int
    score: float


class QdrantVectorStore:
    """Thin wrapper over Qdrant supporting remote HTTP/gRPC, local disk, and `:memory:`."""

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
        if client is not None:
            self._client = client
        elif path is not None:
            self._is_local = True
            resolved = _resolve_qdrant_path(path)
            self._client = (
                QdrantClient(location=resolved)
                if resolved == ":memory:"
                else QdrantClient(path=resolved)
            )
        else:
            self._client = QdrantClient(url=url or "http://localhost:6333", api_key=api_key)

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def ensure_collection(
        self,
        vector_size: int,
        *,
        recreate_on_mismatch: bool = False,
    ) -> None:
        """Create the doctors collection idempotently and verify vector dimensions."""
        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            self._create_payload_indexes()
            return

        info = self._client.get_collection(self._collection_name)
        vectors_cfg = info.config.params.vectors
        if isinstance(vectors_cfg, models.VectorParams) and vectors_cfg.size != vector_size:
            if not recreate_on_mismatch:
                raise ValueError(
                    f"Qdrant collection '{self._collection_name}' expects dimension "
                    f"{vectors_cfg.size}, but active embedder produces {vector_size}."
                )
            self._client.delete_collection(self._collection_name)
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            self._create_payload_indexes()

    def _create_payload_indexes(self) -> None:
        """Register payload indexes when connected to a remote Qdrant server."""
        if self._is_local:
            return
        self._client.create_payload_index(
            collection_name=self._collection_name,
            field_name="specialty_slug",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    def upsert_points(self, points: Sequence[models.PointStruct]) -> None:
        """Upsert doctor vectors and metadata payloads idempotently by integer doctor_id."""
        if not points:
            return
        self._client.upsert(
            collection_name=self._collection_name,
            points=list(points),
            wait=True,
        )

    def list_point_ids(self) -> set[int]:
        """Return all integer doctor IDs currently stored in the collection."""
        if not self._client.collection_exists(self._collection_name):
            return set()
        ids: set[int] = set()
        next_offset: Any = None
        while True:
            records, next_offset = self._client.scroll(
                collection_name=self._collection_name,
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

    def delete_ids(self, point_ids: Sequence[int]) -> int:
        """Delete the specified integer doctor IDs from Qdrant without extra scrolling."""
        if not point_ids:
            return 0
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.PointIdsList(points=list(point_ids)),
            wait=True,
        )
        return len(point_ids)

    def prune_stale_ids(self, valid_ids: set[int]) -> int:
        """Remove Qdrant points whose doctor IDs no longer exist in SQL."""
        stale_ids = sorted(self.list_point_ids() - valid_ids)
        return self.delete_ids(stale_ids)

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        specialty_slug: str | None = None,
    ) -> list[VectorHit]:
        """Run semantic cosine similarity search with optional static specialty filter.

        Live operational filters (`is_available`, `min_rating`) are intentionally applied
        against SQL rather than Qdrant payloads so operational changes take effect immediately.
        """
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
                collection_name=self._collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=False,
            )
        except Exception as exc:
            if _is_missing_collection_error(exc):
                return []
            raise

        hits: list[VectorHit] = []
        for pt in response.points:
            if isinstance(pt.id, int):
                hits.append(VectorHit(doctor_id=pt.id, score=float(pt.score)))
        return hits

    def count(self) -> int:
        """Return total vectors currently indexed in the collection."""
        if not self._client.collection_exists(self._collection_name):
            return 0
        result = self._client.count(collection_name=self._collection_name, exact=True)
        return int(result.count)

    def close(self) -> None:
        """Close the underlying Qdrant client cleanly."""
        self._client.close()
