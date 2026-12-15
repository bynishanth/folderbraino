"""Google Gemini API provider implementation via google-genai SDK (opt-in Cloud Mode)."""

from __future__ import annotations

import mimetypes
from collections.abc import AsyncIterator
from pathlib import Path

from backend.models.schemas import ProviderHealth, ProviderMode
from backend.providers.base import AIProvider, ProviderError


class GeminiProvider(AIProvider):
    """Cloud Google Gemini provider for fast bulk embeddings, vision, and multimodal chat."""

    mode: ProviderMode = "gemini"

    def __init__(
        self,
        api_key: str,
        embed_model: str = "gemini-embedding-001",
        chat_model: str = "gemini-3.5-flash-lite",
        vision_model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.api_key = api_key.strip()
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.vision_model = vision_model
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise ProviderError(
                "Gemini API key is not configured. Add GEMINI_API_KEY in Settings or .env."
            )
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise ProviderError(
                    "google-genai package is not installed. Run pip install google-genai."
                ) from exc
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @staticmethod
    def _guess_mime(path: Path) -> str:
        mime, _ = mimetypes.guess_type(str(path))
        return mime or "image/png"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        vectors: list[list[float]] = []
        batch_size = 50
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                resp = await client.aio.models.embed_content(
                    model=self.embed_model,
                    contents=batch,
                )
                for emb in resp.embeddings or []:
                    vectors.append(list(emb.values))
            except Exception as exc:
                raise ProviderError(f"Gemini embedding failed: {exc}") from exc
        if len(vectors) != len(texts):
            raise ProviderError(
                f"Gemini returned {len(vectors)} embeddings for {len(texts)} texts."
            )
        return vectors

    async def caption_image(
        self,
        image_path: Path,
        prompt: str,
        context_hint: str = "",
    ) -> str:
        from google.genai import types

        client = self._get_client()
        full_prompt = prompt if not context_hint else f"{prompt}\n\nContext: {context_hint}"
        part = types.Part.from_bytes(
            data=image_path.read_bytes(),
            mime_type=self._guess_mime(image_path),
        )
        try:
            resp = await client.aio.models.generate_content(
                model=self.vision_model,
                contents=[part, full_prompt],
                config=types.GenerateContentConfig(temperature=0.1),
            )
            return (resp.text or "").strip()
        except Exception as exc:
            raise ProviderError(f"Gemini vision captioning failed: {exc}") from exc

    async def chat_stream(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        images: list[Path] | None = None,
    ) -> AsyncIterator[str]:
        from google.genai import types

        client = self._get_client()
        contents: list[types.Content] = []
        for idx, msg in enumerate(messages):
            role = "user" if msg["role"] == "user" else "model"
            parts: list[types.Part] = [types.Part.from_text(text=msg["content"])]
            if images and idx == len(messages) - 1 and role == "user":
                for img_path in images:
                    if img_path.exists():
                        parts.append(
                            types.Part.from_bytes(
                                data=img_path.read_bytes(),
                                mime_type=self._guess_mime(img_path),
                            )
                        )
            contents.append(types.Content(role=role, parts=parts))

        try:
            stream = await client.aio.models.generate_content_stream(
                model=self.chat_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.15,
                ),
            )
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            raise ProviderError(f"Gemini chat streaming failed: {exc}") from exc

    async def health_check(self) -> ProviderHealth:
        if not self.api_key:
            return ProviderHealth(
                ok=False,
                provider_mode="gemini",
                details="Gemini API key is missing.",
            )
        try:
            client = self._get_client()
            models: list[str] = []
            async for m in await client.aio.models.list():
                if getattr(m, "name", None):
                    models.append(m.name)
                if len(models) >= 20:
                    break
            return ProviderHealth(
                ok=True,
                provider_mode="gemini",
                details="Gemini API key verified.",
                models_available=models,
            )
        except Exception as exc:
            return ProviderHealth(
                ok=False,
                provider_mode="gemini",
                details=f"Gemini connection failed: {exc}",
            )
