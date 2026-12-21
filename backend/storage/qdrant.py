"""Versioned Qdrant vector store adapter with workspace + generation isolation."""
from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from backend.config import Settings
from src.vietmedia.retrieval.engine import validate_and_normalize_embeddings

_POINT_NAMESPACE = uuid.UUID("7f3b5c1a-4c8d-4f3b-9b2a-9a1b2c3d4e5f")


def deterministic_point_id(
    segment_id: str,
    generation: str,
    vector_name: str = "visual_vi",
    *,
    fence_attempt: int | None = None,
) -> str:
    """Stable UUIDv5 point ID scoped by generation and optional monotonic fencing attempt.

    Scoping by `fence_attempt` gives each indexing attempt its own disjoint Qdrant point ID,
    preventing a stale worker from ever overwriting a newer worker's vector in ANY interleaving.
    """
    suffix = f":f{fence_attempt}" if fence_attempt is not None else ""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{generation}:{vector_name}:{segment_id}{suffix}"))


class QdrantStore:
    """Single-node Qdrant adapter enforcing named vectors, payload indexes, and tenant filtering."""

    VECTOR_NAME = "visual_vi"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key or None,
                timeout=30.0,
            )
        return self._client

    def collection_name(self, generation: str) -> str:
        safe_gen = generation.replace("/", "_").replace(":", "_")
        return f"{self.settings.qdrant_collection_prefix}_{safe_gen}"

    def ensure_collection(self, generation: str, embedding_dim: int) -> str:
        from qdrant_client import models

        name = self.collection_name(generation)
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config={
                    self.VECTOR_NAME: models.VectorParams(size=embedding_dim, distance=models.Distance.COSINE)
                },
            )
            for field in ("workspace_id", "asset_id", "generation", "kind"):
                self.client.create_payload_index(
                    collection_name=name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
        return name

    def upsert_segment_vector(
        self,
        *,
        generation: str,
        embedding_dim: int,
        segment_id: str,
        vector: np.ndarray,
        payload: dict[str, Any],
        fence_attempt: int | None = None,
    ) -> str:
        from qdrant_client import models

        name = self.ensure_collection(generation, embedding_dim)
        normed = validate_and_normalize_embeddings(vector.reshape(1, -1), expected_dim=embedding_dim)[0]
        pid = deterministic_point_id(segment_id, generation, self.VECTOR_NAME, fence_attempt=fence_attempt)
        full_payload = {**payload, "segment_id": segment_id, "generation": generation}
        if fence_attempt is not None:
            full_payload["fence_attempt"] = fence_attempt
        self.client.upsert(
            collection_name=name,
            wait=True,
            points=[
                models.PointStruct(
                    id=pid,
                    vector={self.VECTOR_NAME: normed.tolist()},
                    payload=full_payload,
                )
            ],
        )
        return pid

    def search_vectors(
        self,
        *,
        generation: str,
        workspace_id: str,
        query_vector: np.ndarray,
        embedding_dim: int,
        limit: int = 50,
        target_kind: str | None = None,
    ) -> list[dict[str, Any]]:
        from qdrant_client import models

        name = self.collection_name(generation)
        normed = validate_and_normalize_embeddings(query_vector.reshape(1, -1), expected_dim=embedding_dim)[0]
        must = [
            models.FieldCondition(key="workspace_id", match=models.MatchValue(value=workspace_id)),
            models.FieldCondition(key="generation", match=models.MatchValue(value=generation)),
        ]
        if target_kind in ("image", "video"):
            must.append(models.FieldCondition(key="kind", match=models.MatchValue(value=target_kind)))
        res = self.client.query_points(
            collection_name=name,
            query=normed.tolist(),
            using=self.VECTOR_NAME,
            query_filter=models.Filter(must=must),
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "point_id": str(pt.id),
                "score": float(pt.score),
                "payload": dict(pt.payload or {}),
            }
            for pt in res.points
        ]

    def delete_point_by_id(self, *, generation: str, point_id: str) -> None:
        """Delete one exact isolated point ID (never touches vectors owned by other attempts)."""
        from qdrant_client import models

        name = self.collection_name(generation)
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            return
        self.client.delete(
            collection_name=name,
            wait=True,
            points_selector=models.PointIdsList(points=[point_id]),
        )

    def delete_point_if_fence(
        self,
        *,
        generation: str,
        workspace_id: str,
        asset_id: str,
        segment_id: str,
        fence_attempt: int,
    ) -> None:
        """Delete a Qdrant point ONLY if its payload still matches this worker's fencing token.

        Prevents a stale worker's compensating cleanup from wiping a newer worker's valid vector.
        """
        from qdrant_client import models

        name = self.collection_name(generation)
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            return
        self.client.delete(
            collection_name=name,
            wait=True,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="workspace_id", match=models.MatchValue(value=workspace_id)),
                        models.FieldCondition(key="asset_id", match=models.MatchValue(value=asset_id)),
                        models.FieldCondition(key="segment_id", match=models.MatchValue(value=segment_id)),
                        models.FieldCondition(key="fence_attempt", match=models.MatchValue(value=fence_attempt)),
                    ]
                )
            ),
        )

    def delete_asset_points(self, *, generation: str, workspace_id: str, asset_id: str) -> None:
        from qdrant_client import models

        name = self.collection_name(generation)
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            return
        self.client.delete(
            collection_name=name,
            wait=True,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="workspace_id", match=models.MatchValue(value=workspace_id)),
                        models.FieldCondition(key="asset_id", match=models.MatchValue(value=asset_id)),
                    ]
                )
            ),
        )

    def healthcheck(self) -> bool:
        self.client.get_collections()
        return True
