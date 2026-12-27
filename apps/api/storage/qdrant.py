"""Versioned multi-vector Qdrant adapter with workspace and generation isolation."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from apps.api.config import Settings
from src.vietmedia.retrieval.engine import validate_and_normalize_embeddings

_POINT_NAMESPACE = uuid.UUID("7f3b5c1a-4c8d-4f3b-9b2a-9a1b2c3d4e5f")
VALID_TARGET_KINDS = ("image", "video", "audio")


def deterministic_point_id(
    segment_id: str,
    generation: str,
    vector_name: str = "visual_vi",
    *,
    owner_token: str | None = None,
) -> str:
    """Stable UUIDv5 point ID scoped by generation and globally unique job ownership token."""
    suffix = f":{owner_token}" if owner_token else ""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{generation}:{vector_name}:{segment_id}{suffix}"))


class QdrantStore:
    """Single-node Qdrant adapter supporting named vector spaces, batch upserts, and tenant filtering."""

    VECTOR_NAME_VISUAL = "visual_vi"
    VECTOR_NAME_AUDIO = "audio_clap"
    VECTOR_NAME = VECTOR_NAME_VISUAL
    AUDIO_EMBEDDING_DIM = 512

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

    def collection_name(self, generation: str, vector_name: str | None = None) -> str:
        safe_gen = generation.replace("/", "_").replace(":", "_")
        if vector_name and vector_name != self.VECTOR_NAME_VISUAL:
            return f"{self.settings.qdrant_collection_prefix}_{safe_gen}_{vector_name}"
        return f"{self.settings.qdrant_collection_prefix}_{safe_gen}"

    def ensure_collection(
        self,
        generation: str,
        embedding_dim: int,
        *,
        vector_name: str | None = None,
        extra_vectors: dict[str, int] | None = None,
    ) -> str:
        from qdrant_client import models

        vname = vector_name or self.VECTOR_NAME_VISUAL
        name = self.collection_name(generation, vname)
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            vectors_cfg: dict[str, Any] = {
                vname: models.VectorParams(size=int(embedding_dim), distance=models.Distance.COSINE)
            }
            for vec_name, dim in (extra_vectors or {}).items():
                if vec_name != vname:
                    vectors_cfg[vec_name] = models.VectorParams(size=int(dim), distance=models.Distance.COSINE)
            self.client.create_collection(collection_name=name, vectors_config=vectors_cfg)
            for field in ("workspace_id", "asset_id", "generation", "kind", "segment_kind"):
                self.client.create_payload_index(
                    collection_name=name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
        return name

    def _normalize_named_vectors(
        self,
        vectors: dict[str, np.ndarray],
        dim_map: dict[str, int],
    ) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for vec_name, raw in vectors.items():
            expected_dim = dim_map.get(vec_name)
            normed = validate_and_normalize_embeddings(np.asarray(raw).reshape(1, -1), expected_dim=expected_dim)[0]
            out[vec_name] = normed.tolist()
        return out

    def upsert_segment_vectors(
        self,
        *,
        generation: str,
        embedding_dim: int,
        points: list[dict[str, Any]],
        extra_vectors: dict[str, int] | None = None,
        vector_name: str | None = None,
    ) -> list[str]:
        """Atomically batch-upsert multiple segment points in their isolated named-vector collection."""
        from qdrant_client import models

        if not points:
            return []
        vname = vector_name or self.VECTOR_NAME_VISUAL
        name = self.ensure_collection(generation, embedding_dim, vector_name=vname, extra_vectors=extra_vectors)
        dim_map = {vname: embedding_dim, **(extra_vectors or {})}
        structs: list[Any] = []
        point_ids: list[str] = []
        for item in points:
            seg_id = str(item["segment_id"])
            owner_token = item.get("owner_token")
            named_vecs = self._normalize_named_vectors(item["vectors"], dim_map)
            vec_key = str(item.get("id_vector_name") or next(iter(named_vecs.keys())))
            pid = str(
                item.get("point_id") or deterministic_point_id(seg_id, generation, vec_key, owner_token=owner_token)
            )
            payload = {**dict(item.get("payload") or {}), "segment_id": seg_id, "generation": generation}
            if owner_token is not None:
                payload["owner_token"] = owner_token
            structs.append(models.PointStruct(id=pid, vector=named_vecs, payload=payload))
            point_ids.append(pid)
        self.client.upsert(collection_name=name, wait=True, points=structs)
        return point_ids

    def upsert_segment_vector(
        self,
        *,
        generation: str,
        embedding_dim: int,
        segment_id: str,
        vector: np.ndarray,
        payload: dict[str, Any],
        owner_token: str | None = None,
        vector_name: str | None = None,
    ) -> str:
        """Upsert a single segment vector delegating directly to batch upsert."""
        vname = vector_name or self.VECTOR_NAME_VISUAL
        dim = int(np.asarray(vector).size) if vname != self.VECTOR_NAME_VISUAL else embedding_dim
        ids = self.upsert_segment_vectors(
            generation=generation,
            embedding_dim=dim,
            vector_name=vname,
            points=[
                {
                    "segment_id": segment_id,
                    "vectors": {vname: vector},
                    "id_vector_name": vname,
                    "payload": payload,
                    "owner_token": owner_token,
                }
            ],
        )
        return ids[0]

    def search_vectors(
        self,
        *,
        generation: str,
        workspace_id: str,
        query_vector: np.ndarray,
        embedding_dim: int,
        limit: int = 50,
        target_kind: str | None = None,
        vector_name: str | None = None,
        segment_kinds: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        from qdrant_client import models

        use_vec = vector_name or self.VECTOR_NAME_VISUAL
        name = self.collection_name(generation, use_vec)
        normed = validate_and_normalize_embeddings(query_vector.reshape(1, -1), expected_dim=embedding_dim)[0]
        must: list[Any] = [
            models.FieldCondition(key="workspace_id", match=models.MatchValue(value=workspace_id)),
            models.FieldCondition(key="generation", match=models.MatchValue(value=generation)),
        ]
        if target_kind in VALID_TARGET_KINDS:
            must.append(models.FieldCondition(key="kind", match=models.MatchValue(value=target_kind)))
        if segment_kinds:
            must.append(models.FieldCondition(key="segment_kind", match=models.MatchAny(any=list(segment_kinds))))
        res = self.client.query_points(
            collection_name=name,
            query=normed.tolist(),
            using=use_vec,
            query_filter=models.Filter(must=must),
            limit=limit,
            with_payload=True,
        )
        return [
            {"point_id": str(pt.id), "score": float(pt.score), "payload": dict(pt.payload or {})} for pt in res.points
        ]

    def _asset_segment_filter(
        self, generation: str, workspace_id: str, asset_id: str, asset_version_id: str, segment_kind: str
    ) -> Any:
        from qdrant_client import models

        return models.Filter(
            must=[
                models.FieldCondition(key="workspace_id", match=models.MatchValue(value=workspace_id)),
                models.FieldCondition(key="generation", match=models.MatchValue(value=generation)),
                models.FieldCondition(key="asset_id", match=models.MatchValue(value=asset_id)),
                models.FieldCondition(key="asset_version_id", match=models.MatchValue(value=asset_version_id)),
                models.FieldCondition(key="segment_kind", match=models.MatchValue(value=segment_kind)),
            ]
        )

    def fetch_segment_vectors(
        self,
        *,
        generation: str,
        workspace_id: str,
        asset_id: str,
        asset_version_id: str,
        segment_kind: str = "keyframe",
        vector_name: str | None = None,
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        """Scroll all authorized segment vectors of one asset for full-timeline temporal scoring."""
        use_vec = vector_name or self.VECTOR_NAME_VISUAL
        name = self.collection_name(generation, use_vec)
        flt = self._asset_segment_filter(generation, workspace_id, asset_id, asset_version_id, segment_kind)
        out: list[dict[str, Any]] = []
        offset: Any = None
        while len(out) < limit:
            pts, offset = self.client.scroll(
                collection_name=name,
                scroll_filter=flt,
                limit=min(256, limit - len(out)),
                offset=offset,
                with_payload=True,
                with_vectors=[use_vec],
            )
            for pt in pts:
                vec = pt.vector.get(use_vec) if isinstance(pt.vector, dict) else pt.vector
                if vec is not None:
                    out.append({"point_id": str(pt.id), "payload": dict(pt.payload or {}), "vector": vec})
            if offset is None or not pts:
                break
        return out

    def delete_points_by_ids(self, *, generation: str, point_ids: list[str]) -> None:
        """Delete exact isolated point IDs across visual and audio collections."""
        from qdrant_client import models

        if not point_ids:
            return
        existing = {c.name for c in self.client.get_collections().collections}
        for vname in (self.VECTOR_NAME_VISUAL, self.VECTOR_NAME_AUDIO):
            name = self.collection_name(generation, vname)
            if name in existing:
                self.client.delete(
                    collection_name=name,
                    wait=True,
                    points_selector=models.PointIdsList(points=list(point_ids)),
                )

    def delete_point_by_id(self, *, generation: str, point_id: str) -> None:
        """Delete one exact isolated point ID."""
        self.delete_points_by_ids(generation=generation, point_ids=[point_id])

    def delete_asset_points(self, *, generation: str, workspace_id: str, asset_id: str) -> None:
        from qdrant_client import models

        existing = {c.name for c in self.client.get_collections().collections}
        flt = models.Filter(
            must=[
                models.FieldCondition(key="workspace_id", match=models.MatchValue(value=workspace_id)),
                models.FieldCondition(key="asset_id", match=models.MatchValue(value=asset_id)),
            ]
        )
        for vname in (self.VECTOR_NAME_VISUAL, self.VECTOR_NAME_AUDIO):
            name = self.collection_name(generation, vname)
            if name in existing:
                self.client.delete(collection_name=name, wait=True, points_selector=models.FilterSelector(filter=flt))

    def healthcheck(self) -> bool:
        self.client.get_collections()
        return True
