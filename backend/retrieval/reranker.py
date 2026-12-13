"""Local cross-encoder reranker via FlashRank with score blending & fallback."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from backend.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class LocalReranker:
    """Lazy-loaded local ONNX cross-encoder reranker powered by FlashRank."""

    def __init__(self, cache_dir: Path, model_name: str = "ms-marco-MiniLM-L-12-v2") -> None:
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name
        self._ranker = None
        self._unavailable = False

    def _get_ranker(self):
        if self._unavailable:
            return None
        if self._ranker is None:
            try:
                from flashrank import Ranker

                self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._ranker = Ranker(model_name=self.model_name, cache_dir=str(self.cache_dir))
            except Exception as exc:
                logger.warning("FlashRank unavailable, falling back to RRF scores: %s", exc)
                self._unavailable = True
                return None
        return self._ranker

    @staticmethod
    def _strip_breadcrumb(chunk: RetrievedChunk) -> str:
        body = chunk.content.replace(chunk.breadcrumb, "").strip()
        return body or chunk.content

    def _rerank_sync(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0
        ranker = self._get_ranker()
        if ranker is None:
            normalized = []
            for c in candidates[:top_k]:
                copy = c.model_copy()
                copy.score = round(c.rrf_score / max_rrf, 4)
                normalized.append(copy)
            return normalized

        from flashrank import RerankRequest

        passages = [
            {"id": idx, "text": self._strip_breadcrumb(c), "meta": {"chunk_id": c.chunk_id}}
            for idx, c in enumerate(candidates)
        ]
        try:
            ranked = ranker.rerank(RerankRequest(query=query, passages=passages))
        except Exception as exc:
            logger.warning("FlashRank rerank error, keeping RRF order: %s", exc)
            return candidates[:top_k]

        max_ce = max((float(item.get("score", 0.0)) for item in ranked), default=0.0)
        scored: list[RetrievedChunk] = []
        for item in ranked:
            idx = int(item["id"])
            chunk = candidates[idx].model_copy()
            ce_score = float(item.get("score", 0.0))
            norm_rrf = chunk.rrf_score / max_rrf
            chunk.rerank_score = ce_score

            # If FlashRank has meaningful confidence (>0.05), blend it with normalized RRF;
            # otherwise rely primarily on normalized RRF so tiny logits never zero out relevance.
            if max_ce >= 0.05:
                blended = 0.6 * (ce_score / max_ce) + 0.4 * norm_rrf
            else:
                blended = 0.85 * norm_rrf + 0.15 * (ce_score / max_ce if max_ce > 0 else 0.0)

            chunk.score = round(min(1.0, max(0.0, blended)), 4)
            scored.append(chunk)

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
        enabled: bool = True,
    ) -> list[RetrievedChunk]:
        if not enabled or len(candidates) <= 1:
            max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0
            out = []
            for c in candidates[:top_k]:
                copy = c.model_copy()
                if copy.rrf_score > 0:
                    copy.score = round(copy.rrf_score / max_rrf, 4)
                out.append(copy)
            return out
        return await asyncio.to_thread(self._rerank_sync, query, candidates, top_k)
