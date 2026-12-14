"""In-process local ONNX embeddings via FastEmbed (100% private, ~160x faster on CPU than HTTP)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_MODELS: dict[str, object] = {}


def normalize_fastembed_name(model_name: str) -> str:
    if model_name.startswith("fastembed/"):
        slug = model_name.split("/", 1)[1]
        if "/" not in slug:
            return f"BAAI/{slug}"
        return slug
    return model_name


def is_fastembed_model(model_name: str) -> bool:
    low = model_name.lower()
    return low.startswith("fastembed/") or low.startswith("baai/")


def embed_with_fastembed_sync(
    texts: list[str],
    model_name: str = "fastembed/bge-small-en-v1.5",
    cache_dir: Path | None = None,
) -> list[list[float]]:
    if not texts:
        return []
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    resolved = normalize_fastembed_name(model_name)

    with _LOCK:
        model = _MODELS.get(resolved)
        if model is None:
            from fastembed import TextEmbedding

            kwargs = {"model_name": resolved}
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = str(cache_dir)
            model = TextEmbedding(**kwargs)
            _MODELS[resolved] = model

    # Generate vectors as plain Python float lists
    return [vec.tolist() for vec in model.embed(texts, batch_size=64)]  # type: ignore[attr-defined]
