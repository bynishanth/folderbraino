"""Multimodal grounded RAG streaming pipeline."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from backend.config import Settings
from backend.models.schemas import ChatRequest, RetrievedChunk
from backend.providers.base import AIProvider
from backend.rag.prompts import SYSTEM_PROMPT
from backend.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)


def _select_multimodal_images(chunks: list[RetrievedChunk], max_images: int) -> list[Path]:
    """Select up to max_images unique raw image paths from top retrieved chunks."""
    if max_images <= 0:
        return []
    selected: list[Path] = []
    seen: set[str] = set()
    for chunk in chunks:
        if not chunk.image_path:
            continue
        norm = str(Path(chunk.image_path).resolve())
        if norm in seen:
            continue
        p = Path(norm)
        if p.exists() and p.is_file():
            seen.add(norm)
            selected.append(p)
            if len(selected) >= max_images:
                break
    return selected


def _format_context_block(
    chunks: list[RetrievedChunk],
    attached_images: list[Path],
    max_chars_per_chunk: int = 1100,
) -> str:
    if not chunks:
        return "NO RETRIEVED CONTEXT AVAILABLE."

    parts: list[str] = []
    attached_set = {str(p.resolve()) for p in attached_images}
    for idx, chunk in enumerate(chunks, start=1):
        img_note = ""
        if chunk.image_path and str(Path(chunk.image_path).resolve()) in attached_set:
            img_note = f"\n[Visual Image Attached: {Path(chunk.image_path).name}]"
        body = chunk.content
        if len(body) > max_chars_per_chunk:
            cut = body[:max_chars_per_chunk].rsplit(" ", 1)[0]
            body = f"{cut} ..."
        parts.append(
            f"--- SOURCE {idx} | File: {chunk.filename} | RelPath: {chunk.rel_path} | Location: {chunk.location} | Score: {chunk.score:.4f} ---"
            f"{img_note}\n{body}"
        )
    return "\n\n".join(parts)


class RagPipeline:
    """Orchestrates hybrid retrieval, multimodal image attachment, and grounded SSE streaming."""

    def __init__(
        self,
        retriever: HybridRetriever,
        settings_getter: Callable[[], Settings],
        provider_getter: Callable[[], AIProvider],
    ) -> None:
        self.retriever = retriever
        self._get_settings = settings_getter
        self._get_provider = provider_getter

    async def stream_answer(self, request: ChatRequest) -> AsyncIterator[str]:
        settings = self._get_settings()
        provider = self._get_provider()

        yield _sse("status", {"status": "Searching indexed files (hybrid vector + BM25)..."})

        chunks = await self.retriever.retrieve(
            query=request.query,
            filters=request.filters,
            top_k_override=request.top_k,
        )

        if not chunks:
            msg = (
                "I couldn't find any matching content in the indexed folder for your query. "
                "Make sure the target folder is scanned and indexed, or try broadening your search filters."
            )
            yield _sse("sources", {"sources": [], "attached_images": []})
            yield _sse("token", {"token": msg})
            yield _sse("done", {"ok": True})
            return

        vision_ready = await provider.supports_vision()
        attached_images = (
            _select_multimodal_images(chunks, settings.max_multimodal_images)
            if vision_ready
            else []
        )
        sources_payload = [c.model_dump() for c in chunks]
        yield _sse(
            "sources",
            {
                "sources": sources_payload,
                "attached_images": [p.name for p in attached_images],
            },
        )
        yield _sse(
            "status",
            {
                "status": f"Found {len(chunks)} evidence chunk(s). Generating grounded answer with {provider.chat_model}..."
            },
        )

        context_block = _format_context_block(chunks, attached_images)

        messages: list[dict[str, str]] = []
        # Include recent conversation turns (last 6 messages)
        for h in request.history[-6:]:
            messages.append({"role": h.role, "content": h.content})

        user_prompt = (
            f"RETRIEVED CONTEXT FROM LOCAL FOLDER:\n\n{context_block}\n\n"
            f"USER QUESTION: {request.query}\n\n"
            "Answer strictly from the retrieved context (and attached images if any) with inline citations:"
        )
        messages.append({"role": "user", "content": user_prompt})

        try:
            async for token in provider.chat_stream(
                system_prompt=SYSTEM_PROMPT,
                messages=messages,
                images=attached_images,
            ):
                yield _sse("token", {"token": token})
        except Exception as exc:
            logger.exception("Chat streaming error: %s", exc)
            yield _sse("error", {"message": str(exc)})

        yield _sse("done", {"ok": True})


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
