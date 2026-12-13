"""Local persistent on-disk Qdrant vector store (zero Docker required)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from backend.models.schemas import ChatFilter, ChunkRecord, RetrievedChunk
from backend.storage.sqlite_store import folder_prefixes_for_rel_path, normalize_rel_path


class QdrantStore:
    """Thread-safe local disk Qdrant wrapper supporting dimension-safe collections."""

    COLLECTION_PREFIX = "folderbrain_chunks"

    def __init__(self, qdrant_path: Path) -> None:
        self.qdrant_path = Path(qdrant_path)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._client: QdrantClient | None = None

    def _get_client(self) -> QdrantClient:
        with self._lock:
            if self._client is None:
                self._client = QdrantClient(path=str(self.qdrant_path))
            return self._client

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    @classmethod
    def collection_name_for_dim(cls, dim: int) -> str:
        return f"{cls.COLLECTION_PREFIX}_{dim}"

    def _existing_collections(self) -> list[str]:
        with self._lock:
            cols = self._get_client().get_collections().collections
            return [c.name for c in cols if c.name.startswith(self.COLLECTION_PREFIX)]

    def ensure_collection(self, dim: int) -> str:
        name = self.collection_name_for_dim(dim)
        with self._lock:
            client = self._get_client()
            existing = {c.name for c in client.get_collections().collections}
            if name not in existing:
                client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )
            return name

    def upsert_chunks(
        self,
        chunks: list[ChunkRecord],
        vectors: list[list[float]],
    ) -> int:
        if not chunks or not vectors:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("Mismatch between chunks and embedding vectors length.")
        dim = len(vectors[0])
        col_name = self.ensure_collection(dim)

        points: list[PointStruct] = []
        for chunk, vec in zip(chunks, vectors):
            rel_norm = normalize_rel_path(chunk.rel_path)
            payload: dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "file_path": chunk.file_path,
                "rel_path": rel_norm,
                "filename": Path(rel_norm).name,
                "folder_prefixes": folder_prefixes_for_rel_path(rel_norm),
                "file_type": chunk.file_type.lower(),
                "file_category": chunk.file_category,
                "chunk_index": chunk.chunk_index,
                "location": chunk.location,
                "breadcrumb": chunk.breadcrumb,
                "content": chunk.content,
                "image_path": chunk.image_path,
            }
            points.append(PointStruct(id=chunk.chunk_id, vector=vec, payload=payload))

        with self._lock:
            self._get_client().upsert(collection_name=col_name, points=points, wait=True)
        return dim

    def delete_file_vectors(self, file_path: str) -> None:
        flt = Filter(
            must=[FieldCondition(key="file_path", match=MatchValue(value=file_path))]
        )
        with self._lock:
            client = self._get_client()
            for col_name in self._existing_collections():
                try:
                    client.delete(
                        collection_name=col_name,
                        points_selector=flt,
                        wait=True,
                    )
                except Exception:
                    pass

    def clear_all_collections(self) -> None:
        with self._lock:
            client = self._get_client()
            for col_name in self._existing_collections():
                try:
                    client.delete_collection(collection_name=col_name)
                except Exception:
                    pass

    @staticmethod
    def _build_filter(filters: ChatFilter | None) -> Filter | None:
        if not filters:
            return None
        must: list[Any] = []
        if filters.subfolder:
            sub = normalize_rel_path(filters.subfolder).strip("/")
            if sub:
                must.append(
                    FieldCondition(key="folder_prefixes", match=MatchValue(value=sub))
                )
        if filters.file_types:
            ft = [t.lower() if t.startswith(".") else f".{t.lower()}" for t in filters.file_types]
            must.append(FieldCondition(key="file_type", match=MatchAny(any=ft)))
        if filters.file_paths:
            must.append(
                FieldCondition(key="file_path", match=MatchAny(any=filters.file_paths))
            )
        return Filter(must=must) if must else None

    def search_dense(
        self,
        query_vector: list[float],
        top_k: int = 25,
        filters: ChatFilter | None = None,
    ) -> list[RetrievedChunk]:
        dim = len(query_vector)
        col_name = self.collection_name_for_dim(dim)
        q_filter = self._build_filter(filters)

        with self._lock:
            existing = set(self._existing_collections())
            if col_name not in existing:
                return []
            response = self._get_client().query_points(
                collection_name=col_name,
                query=query_vector,
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )

        results: list[RetrievedChunk] = []
        for rank, pt in enumerate(response.points, start=1):
            payload = pt.payload or {}
            content = str(payload.get("content", ""))
            rel_path = str(payload.get("rel_path", ""))
            snippet = content[:360].strip() + ("..." if len(content) > 360 else "")
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", pt.id)),
                    file_path=str(payload.get("file_path", "")),
                    rel_path=rel_path,
                    filename=str(payload.get("filename") or Path(rel_path).name),
                    file_type=str(payload.get("file_type", "")),
                    file_category=str(payload.get("file_category", "")),
                    location=str(payload.get("location", "")),
                    breadcrumb=str(payload.get("breadcrumb", "")),
                    content=content,
                    snippet=snippet,
                    score=float(pt.score or 0.0),
                    dense_rank=rank,
                    image_path=payload.get("image_path"),
                )
            )
        return results
