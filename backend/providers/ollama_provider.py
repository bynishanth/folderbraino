"""Local Ollama AI provider implementation (100% localhost privacy default)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from backend.models.schemas import ProviderHealth, ProviderMode
from backend.providers.base import AIProvider, ProviderError
from backend.providers.fastembed_helper import embed_with_fastembed_sync, is_fastembed_model


class OllamaProvider(AIProvider):
    """Local Ollama REST provider (with fast in-process FastEmbed ONNX support)."""

    mode: ProviderMode = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        embed_model: str = "fastembed/bge-small-en-v1.5",
        chat_model: str = "llama3.2-vision",
        vision_model: str = "llama3.2-vision",
        timeout: float = 240.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.vision_model = vision_model
        self.timeout = timeout

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if is_fastembed_model(self.embed_model):
            try:
                return await asyncio.to_thread(
                    embed_with_fastembed_sync, texts, self.embed_model
                )
            except Exception as exc:
                raise ProviderError(
                    f"FastEmbed local embedding failed ({self.embed_model}): {exc}"
                ) from exc

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            # Prefer modern /api/embed batch endpoint
            try:
                resp = await client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.embed_model, "input": texts},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    embeddings = data.get("embeddings")
                    if isinstance(embeddings, list) and len(embeddings) == len(texts):
                        return embeddings
                elif resp.status_code != 404:
                    raise ProviderError(
                        f"Ollama /api/embed failed ({resp.status_code}): {resp.text}"
                    )
            except httpx.ConnectError as exc:
                raise ProviderError(
                    f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?"
                ) from exc
            except httpx.HTTPError as exc:
                raise ProviderError(f"Ollama embedding HTTP error: {exc}") from exc

            # Fallback for older Ollama versions using /api/embeddings
            results: list[list[float]] = []
            for text in texts:
                try:
                    resp = await client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.embed_model, "prompt": text},
                    )
                    if resp.status_code != 200:
                        raise ProviderError(
                            f"Ollama /api/embeddings failed ({resp.status_code}): {resp.text}"
                        )
                    vec = resp.json().get("embedding")
                    if not isinstance(vec, list):
                        raise ProviderError("Ollama returned invalid embedding payload.")
                    results.append(vec)
                except httpx.HTTPError as exc:
                    raise ProviderError(f"Ollama embedding request error: {exc}") from exc
            return results

    @staticmethod
    def _encode_image(image_path: Path) -> str:
        return base64.b64encode(image_path.read_bytes()).decode("ascii")

    async def caption_image(
        self,
        image_path: Path,
        prompt: str,
        context_hint: str = "",
    ) -> str:
        full_prompt = prompt if not context_hint else f"{prompt}\n\nContext: {context_hint}"
        b64 = self._encode_image(image_path)
        payload = {
            "model": self.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": full_prompt,
                    "images": [b64],
                }
            ],
            "stream": False,
            "options": {"temperature": 0.1},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            except httpx.ConnectError as exc:
                raise ProviderError(
                    f"Cannot connect to Ollama at {self.base_url} for vision captioning."
                ) from exc
            except httpx.HTTPError as exc:
                raise ProviderError(f"Ollama vision request error: {exc}") from exc

            if resp.status_code != 200:
                raise ProviderError(
                    f"Ollama vision model '{self.vision_model}' failed ({resp.status_code}): {resp.text}"
                )
            data = resp.json()
            return str(data.get("message", {}).get("content", "")).strip()

    async def chat_stream(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        images: list[Path] | None = None,
    ) -> AsyncIterator[str]:
        formatted: list[dict[str, object]] = [{"role": "system", "content": system_prompt}]
        for idx, msg in enumerate(messages):
            entry: dict[str, object] = {
                "role": msg["role"],
                "content": msg["content"],
            }
            if images and idx == len(messages) - 1 and msg["role"] == "user":
                encoded = [self._encode_image(p) for p in images if p.exists()]
                if encoded:
                    entry["images"] = encoded
            formatted.append(entry)

        # Use vision_model if images are attached, else chat_model
        has_images = bool(images and any(p.exists() for p in images))
        model_to_use = self.vision_model if has_images else self.chat_model

        async def _stream_once(target_model: str, include_images: bool) -> AsyncIterator[str]:
            msgs = formatted
            if not include_images and has_images:
                msgs = [
                    {k: v for k, v in m.items() if k != "images"}
                    for m in formatted
                ]
            cpu_threads = min(8, max(4, (os.cpu_count() or 8) // 2))
            payload = {
                "model": target_model,
                "messages": msgs,
                "stream": True,
                "keep_alive": "15m",
                "options": {
                    "temperature": 0.15,
                    "num_ctx": 3072,
                    "num_predict": 600,
                    "num_thread": cpu_threads,
                },
            }
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", json=payload
                ) as resp:
                    if resp.status_code == 404 and include_images and self.chat_model != target_model:
                        raise FileNotFoundError(
                            f"Vision model '{target_model}' not found; falling back to '{self.chat_model}'."
                        )
                    if resp.status_code != 200:
                        body = await resp.aread()
                        raise ProviderError(
                            f"Ollama chat failed ({resp.status_code}): {body.decode('utf-8', errors='replace')}"
                        )
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if "error" in chunk:
                            raise ProviderError(f"Ollama error: {chunk['error']}")
                        token = chunk.get("message", {}).get("content")
                        if token:
                            yield str(token)
                        if chunk.get("done"):
                            break

        try:
            async for token in _stream_once(model_to_use, has_images):
                yield token
        except FileNotFoundError:
            # Vision model unavailable -> gracefully fall back to text chat_model using OCR/text context
            async for token in _stream_once(self.chat_model, False):
                yield token
        except httpx.ConnectError as exc:
            raise ProviderError(
                f"Cannot connect to Ollama at {self.base_url}. Please start Ollama."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama streaming error: {exc}") from exc

    async def supports_vision(self) -> bool:
        if not self.vision_model:
            return False
        try:
            health = await self.health_check()
            if not health.ok:
                return False
            vis = self.vision_model
            return any(
                m == vis or m.startswith(f"{vis}:") or f"{m}:latest" == vis
                for m in health.models_available
            )
        except Exception:
            return False

    async def health_check(self) -> ProviderHealth:
        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                resp = await client.get(f"{self.base_url}/api/tags")
                if resp.status_code != 200:
                    return ProviderHealth(
                        ok=False,
                        provider_mode="ollama",
                        details=f"Ollama responded with HTTP {resp.status_code}",
                    )
                models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                required = {self.chat_model, self.vision_model}
                if not is_fastembed_model(self.embed_model):
                    required.add(self.embed_model)
                missing = [
                    req
                    for req in required
                    if not any(m == req or m.startswith(f"{req}:") for m in models)
                ]
                if missing:
                    return ProviderHealth(
                        ok=True,
                        provider_mode="ollama",
                        details=f"Ollama running, missing pulled model(s): {', '.join(sorted(missing))}",
                        models_available=models,
                    )
                return ProviderHealth(
                    ok=True,
                    provider_mode="ollama",
                    details="Ollama connected and configured models are ready.",
                    models_available=models,
                )
            except Exception as exc:
                return ProviderHealth(
                    ok=False,
                    provider_mode="ollama",
                    details=f"Ollama unreachable at {self.base_url}: {exc}",
                )
