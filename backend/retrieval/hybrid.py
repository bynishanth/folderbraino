"""Hybrid retrieval combining Qdrant dense search, SQLite FTS5 BM25, RRF, and reranking."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from urllib.parse import quote

from backend.config import Settings
from backend.models.schemas import ChatFilter, RetrievedChunk
from backend.providers.base import AIProvider
from backend.retrieval.reranker import LocalReranker
from backend.storage.qdrant_store import QdrantStore
from backend.storage.sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse dense and lexical results using Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        copy = item.model_copy()
        copy.dense_rank = rank
        merged[cid] = copy

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        if cid in merged:
            merged[cid].bm25_rank = rank
        else:
            copy = item.model_copy()
            copy.bm25_rank = rank
            merged[cid] = copy

    fused: list[RetrievedChunk] = []
    for cid, chunk in merged.items():
        chunk.rrf_score = round(scores[cid], 6)
        chunk.score = chunk.rrf_score
        fused.append(chunk)

    fused.sort(key=lambda c: c.rrf_score, reverse=True)
    return fused


class HybridRetriever:
    """Executes dense + BM25 search, RRF fusion (k=60), and local cross-encoder reranking."""

    def __init__(
        self,
        sqlite_store: SQLiteStore,
        qdrant_store: QdrantStore,
        reranker: LocalReranker,
        settings_getter: Callable[[], Settings],
        provider_getter: Callable[[], AIProvider],
    ) -> None:
        self.sqlite = sqlite_store
        self.qdrant = qdrant_store
        self.reranker = reranker
        self._get_settings = settings_getter
        self._get_provider = provider_getter

    async def _dense_search(
        self,
        query: str,
        top_k: int,
        filters: ChatFilter | None,
    ) -> list[RetrievedChunk]:
        try:
            provider = self._get_provider()
            q_vec = await provider.embed_query(query)
            return await asyncio.to_thread(
                self.qdrant.search_dense, q_vec, top_k, filters
            )
        except Exception as exc:
            logger.warning("Dense vector search unavailable, relying on BM25 fallback: %s", exc)
            return []

    async def retrieve(
        self,
        query: str,
        filters: ChatFilter | None = None,
        top_k_override: int | None = None,
    ) -> list[RetrievedChunk]:
        settings = self._get_settings()
        final_k = top_k_override or settings.final_top_k
        active_folder = self.sqlite.get_state("active_folder")

        dense_task = self._dense_search(query, settings.dense_top_k, filters)
        bm25_task = asyncio.to_thread(
            self.sqlite.search_bm25, query, settings.bm25_top_k, filters, active_folder
        )
        dense_results, bm25_results = await asyncio.gather(dense_task, bm25_task)

        # Strictly guard against stale vectors from a previously indexed folder
        valid_paths = {f.file_path for f in self.sqlite.list_files(status="indexed")}
        if valid_paths:
            dense_results = [c for c in dense_results if c.file_path in valid_paths]
            bm25_results = [c for c in bm25_results if c.file_path in valid_paths]

        fused = reciprocal_rank_fusion(dense_results, bm25_results, k=60)
        top_candidates = fused[: settings.rerank_top_n]
        reranked = await self.reranker.rerank(
            query=query,
            candidates=top_candidates,
            top_k=final_k,
            enabled=settings.enable_reranker,
        )

        # Populate safe localhost thumbnail URL for visual sources
        for chunk in reranked:
            if chunk.image_path:
                chunk.image_url = f"/api/media?path={quote(chunk.image_path, safe='')}"
        return reranked
