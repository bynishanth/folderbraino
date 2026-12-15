"""Abstract AI provider interface for FolderBraino."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from pathlib import Path

from backend.models.schemas import ProviderHealth, ProviderMode


class ProviderError(RuntimeError):
    """Raised when an AI provider call fails."""


class AIProvider(ABC):
    """Abstract interface supporting embeddings, vision captioning, and streaming chat."""

    mode: ProviderMode
    embed_model: str
    chat_model: str
    vision_model: str

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        vectors = await self.embed_texts([text])
        if not vectors:
            raise ProviderError("Embedding provider returned empty vector list.")
        return vectors[0]

    @abstractmethod
    async def caption_image(
        self,
        image_path: Path,
        prompt: str,
        context_hint: str = "",
    ) -> str:
        """Analyze an image with the configured Vision model."""

    @abstractmethod
    async def chat_stream(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        images: list[Path] | None = None,
    ) -> AsyncIterator[str]:
        """Stream chat response tokens, optionally attaching multimodal images."""
        if False:  # pragma: no cover
            yield ""

    async def supports_vision(self) -> bool:
        """Whether a multimodal vision model is currently active and ready."""
        return bool(self.vision_model)

    @abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Check connectivity and model availability for this provider."""
