"""Provider factory resolving active AIProvider from runtime settings."""

from __future__ import annotations

from backend.config import Settings
from backend.providers.base import AIProvider
from backend.providers.gemini_provider import GeminiProvider
from backend.providers.ollama_provider import OllamaProvider


def build_provider(settings: Settings) -> AIProvider:
    """Instantiate the configured AI provider (Ollama default or Gemini API)."""
    if settings.provider_mode == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            embed_model=settings.gemini_embed_model,
            chat_model=settings.gemini_chat_model,
            vision_model=settings.gemini_vision_model,
        )
    return OllamaProvider(
        base_url=settings.ollama_base_url,
        embed_model=settings.ollama_embed_model,
        chat_model=settings.ollama_chat_model,
        vision_model=settings.ollama_vision_model,
    )
