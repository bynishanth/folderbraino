"""Model analyzer and Ollama pull streamer for inspecting local & cloud AI readiness."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from backend.config import Settings
from backend.models.schemas import (
    AnalyzedModel,
    ModelAnalysisResponse,
    RecommendedModel,
)
from backend.providers.fastembed_helper import is_fastembed_model

_EMBED_HINTS = ("embed", "nomic", "bge", "minilm", "e5-", "snowflake-arctic")
_VISION_HINTS = ("vision", "-vl", "vl:", "llava", "minicpm-v", "moondream", "gemma3", "pixtral")


def _model_matches(installed_name: str, configured: str) -> bool:
    if not configured:
        return False
    return installed_name == configured or installed_name.startswith(f"{configured}:") or (
        configured.endswith(":latest") and installed_name == configured
    ) or f"{installed_name}:latest" == configured


def _classify_model(name: str, info: dict[str, Any]) -> tuple[list[str], bool, bool, bool]:
    caps: list[str] = [str(c).lower() for c in (info.get("capabilities") or [])]
    low = name.lower()

    supports_embedding = "embedding" in caps or any(h in low for h in _EMBED_HINTS)
    supports_vision = "vision" in caps or any(h in low for h in _VISION_HINTS)
    # Embedding-only models are not chat models
    supports_chat = ("completion" in caps) or (not supports_embedding)

    if supports_embedding and "embedding" not in caps:
        caps.append("embedding")
    if supports_vision and "vision" not in caps:
        caps.append("vision")
    if supports_chat and "completion" not in caps:
        caps.append("completion")

    return caps, supports_embedding, supports_vision, supports_chat


async def analyze_models(settings: Settings) -> ModelAnalysisResponse:
    """Inspect installed Ollama models and/or Gemini readiness and return diagnostics."""
    if settings.provider_mode == "gemini":
        issues: list[str] = []
        suggestions: list[str] = []
        installed: list[AnalyzedModel] = []
        ready = bool(settings.gemini_api_key.strip())

        if not ready:
            issues.append("Gemini API key is not configured.")
            suggestions.append("Paste a Google AI Studio Gemini API key in Settings or switch to Local Ollama mode.")
        else:
            try:
                from google import genai

                client = genai.Client(api_key=settings.gemini_api_key.strip())
                async for m in await client.aio.models.list():
                    m_name = str(getattr(m, "name", "") or "").replace("models/", "")
                    if not m_name:
                        continue
                    low = m_name.lower()
                    is_emb = "embedding" in low
                    is_vis = "gemini-2" in low or "gemini-1.5" in low or "flash" in low or "pro" in low
                    installed.append(
                        AnalyzedModel(
                            name=m_name,
                            family="gemini",
                            capabilities=["embedding"] if is_emb else ["completion", "vision"],
                            supports_embedding=is_emb,
                            supports_vision=is_vis and not is_emb,
                            supports_chat=not is_emb,
                        )
                    )
                    if len(installed) >= 25:
                        break
            except Exception as exc:
                ready = False
                issues.append(f"Gemini API check failed: {exc}")

        recommended = [
            RecommendedModel(
                name="gemini-embedding-001",
                role="embedding",
                size_hint="Cloud API",
                reason="High-accuracy Gemini text embeddings.",
                installed=any(_model_matches(m.name, "gemini-embedding-001") for m in installed),
            ),
            RecommendedModel(
                name="gemini-3.5-flash-lite",
                role="vision",
                size_hint="Cloud API",
                reason="Fast multimodal chat + image/PDF figure OCR.",
                installed=any(_model_matches(m.name, "gemini-3.5-flash-lite") for m in installed),
            ),
        ]
        return ModelAnalysisResponse(
            provider_mode="gemini",
            ollama_running=False,
            ollama_base_url=settings.ollama_base_url,
            gemini_api_key_set=bool(settings.gemini_api_key.strip()),
            installed_models=installed,
            recommended_models=recommended,
            embedding_ready=ready,
            chat_ready=ready,
            vision_ready=ready,
            issues=issues,
            suggestions=suggestions,
            best_available_config={
                "gemini_embed_model": settings.gemini_embed_model,
                "gemini_chat_model": settings.gemini_chat_model,
                "gemini_vision_model": settings.gemini_vision_model,
            },
        )

    # Local Ollama inspection
    base_url = settings.ollama_base_url.rstrip("/")
    ollama_running = False
    installed_models: list[AnalyzedModel] = []
    issues = []
    suggestions = []

    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            resp = await client.get(f"{base_url}/api/tags")
            if resp.status_code == 200:
                ollama_running = True
                raw_models = resp.json().get("models", []) or []
                for entry in raw_models:
                    name = str(entry.get("name", ""))
                    if not name:
                        continue
                    size_bytes = int(entry.get("size", 0) or 0)
                    details = entry.get("details") or {}
                    show_data: dict[str, Any] = {}
                    try:
                        show_resp = await client.post(
                            f"{base_url}/api/show", json={"name": name}
                        )
                        if show_resp.status_code == 200:
                            show_data = show_resp.json()
                    except Exception:
                        pass

                    caps, is_emb, is_vis, is_chat = _classify_model(name, show_data)
                    show_details = show_data.get("details") or details
                    installed_models.append(
                        AnalyzedModel(
                            name=name,
                            size_bytes=size_bytes,
                            family=str(show_details.get("family", "")),
                            parameter_size=str(show_details.get("parameter_size", "")),
                            quantization=str(show_details.get("quantization_level", "")),
                            capabilities=caps,
                            supports_embedding=is_emb,
                            supports_vision=is_vis,
                            supports_chat=is_chat,
                        )
                    )
        except Exception as exc:
            issues.append(f"Ollama is not reachable at {base_url}: {exc}")
            suggestions.append("Start Ollama (`ollama serve`) or switch to Cloud Gemini mode in Settings.")

    # Include built-in fast ONNX embedder if fastembed is installed
    try:
        import fastembed  # noqa: F401

        installed_models.insert(
            0,
            AnalyzedModel(
                name="fastembed/bge-small-en-v1.5",
                size_bytes=33 * 1024 * 1024,
                family="bge-onnx",
                parameter_size="33M (INT8)",
                quantization="ONNX",
                capabilities=["embedding"],
                supports_embedding=True,
                supports_vision=False,
                supports_chat=False,
            ),
        )
    except ImportError:
        pass

    installed_names = [m.name for m in installed_models]
    embed_ready = is_fastembed_model(settings.ollama_embed_model) or any(
        _model_matches(n, settings.ollama_embed_model) for n in installed_names
    )
    chat_ready = any(_model_matches(n, settings.ollama_chat_model) for n in installed_names)
    vision_ready = any(_model_matches(n, settings.ollama_vision_model) for n in installed_names)

    if ollama_running:
        if not embed_ready:
            issues.append(
                f"Configured embedding model '{settings.ollama_embed_model}' is not pulled in Ollama (this causes file indexing to fail)."
            )
            suggestions.append("Pull 'nomic-embed-text' (~274 MB) using the button below.")
        if not chat_ready:
            fallback_chat = next((m.name for m in installed_models if m.supports_chat), None)
            issues.append(
                f"Configured chat model '{settings.ollama_chat_model}' is not pulled in Ollama."
            )
            if fallback_chat:
                suggestions.append(
                    f"Click 'Use Best Available Models' to switch chat to installed '{fallback_chat}'."
                )
        if not vision_ready:
            issues.append(
                f"Configured vision model '{settings.ollama_vision_model}' is not pulled (standalone images & PDF figure OCR will be skipped/limited)."
            )
            suggestions.append("Pull 'qwen2.5vl:3b' (~2.5 GB) or 'llama3.2-vision' (~7.9 GB) for full multimodal image/PDF figure OCR.")

    recommended_catalog = [
        RecommendedModel(
            name="fastembed/bge-small-en-v1.5",
            role="embedding",
            size_hint="33 MB (Built-in)",
            reason="Ultra-fast in-process CPU embeddings (~160x faster than Ollama HTTP).",
            installed=any(_model_matches(n, "fastembed/bge-small-en-v1.5") for n in installed_names),
        ),
        RecommendedModel(
            name="nomic-embed-text",
            role="embedding",
            size_hint="274 MB",
            reason="Ollama 768-dim local embeddings.",
            installed=any(_model_matches(n, "nomic-embed-text") for n in installed_names),
        ),
        RecommendedModel(
            name="qwen2.5vl:3b",
            role="vision",
            size_hint="2.5 GB",
            reason="Lightweight multimodal Vision + Chat model (great for 8 GB VRAM).",
            installed=any(_model_matches(n, "qwen2.5vl:3b") for n in installed_names),
        ),
        RecommendedModel(
            name="llama3.2-vision",
            role="vision",
            size_hint="7.9 GB",
            reason="High-accuracy multimodal Vision + Chat model.",
            installed=any(_model_matches(n, "llama3.2-vision") for n in installed_names),
        ),
        RecommendedModel(
            name="qwen2.5:1.5b",
            role="chat",
            size_hint="986 MB",
            reason="Ultra-fast laptop CPU chat model (ideal for 16 GB RAM + integrated GPU).",
            installed=any(_model_matches(n, "qwen2.5:1.5b") for n in installed_names),
        ),
        RecommendedModel(
            name="qwen2.5:3b",
            role="chat",
            size_hint="1.9 GB",
            reason="Balanced local text Q&A model.",
            installed=any(_model_matches(n, "qwen2.5:3b") for n in installed_names),
        ),
    ]

    best_embed = next((m.name for m in installed_models if m.supports_embedding), None)
    best_vision = next((m.name for m in installed_models if m.supports_vision), None)
    best_chat = (
        settings.ollama_chat_model
        if chat_ready
        else (best_vision or next((m.name for m in installed_models if m.supports_chat), settings.ollama_chat_model))
    )
    best_config = {
        "ollama_embed_model": best_embed or settings.ollama_embed_model,
        "ollama_chat_model": best_chat,
        "ollama_vision_model": best_vision or settings.ollama_vision_model,
    }

    return ModelAnalysisResponse(
        provider_mode="ollama",
        ollama_running=ollama_running,
        ollama_base_url=base_url,
        gemini_api_key_set=bool(settings.gemini_api_key.strip()),
        installed_models=installed_models,
        recommended_models=recommended_catalog,
        embedding_ready=embed_ready,
        chat_ready=chat_ready,
        vision_ready=vision_ready,
        issues=issues,
        suggestions=suggestions,
        best_available_config=best_config,
    )


async def stream_ollama_pull(base_url: str, model: str) -> AsyncIterator[str]:
    """Stream Ollama model pull progress as SSE events."""
    url = f"{base_url.rstrip('/')}/api/pull"
    async with httpx.AsyncClient(timeout=None) as client:
        try:
            async with client.stream(
                "POST", url, json={"name": model, "stream": True}
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    yield _sse("error", {"message": body.decode("utf-8", errors="replace")})
                    return
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in data:
                        yield _sse("error", {"message": data["error"]})
                        return
                    total = data.get("total") or 0
                    completed = data.get("completed") or 0
                    pct = int((completed / total) * 100) if total > 0 else None
                    yield _sse(
                        "progress",
                        {
                            "status": data.get("status", "pulling"),
                            "total": total,
                            "completed": completed,
                            "percent": pct,
                        },
                    )
                yield _sse("done", {"model": model, "ok": True})
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
