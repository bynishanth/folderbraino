"""Application configuration and runtime settings management."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE, override=False)


class Settings(BaseSettings):
    """FolderBraino backend configuration loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider_mode: Literal["ollama", "gemini"] = Field(default="ollama")

    # Local Ollama & FastEmbed Settings
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_embed_model: str = Field(default="fastembed/bge-small-en-v1.5")
    ollama_chat_model: str = Field(default="qwen2.5:1.5b")
    ollama_vision_model: str = Field(default="llama3.2-vision")

    # Cloud Gemini settings (explicit opt-in)
    gemini_api_key: str = Field(default="")
    gemini_embed_model: str = Field(default="gemini-embedding-001")
    gemini_chat_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_vision_model: str = Field(default="gemini-3.5-flash-lite")

    # Storage & ingestion settings
    data_dir: Path = Field(default=PROJECT_ROOT / ".folderbrain_data")
    chunk_target_tokens: int = Field(default=600, ge=150, le=2000)
    chunk_overlap_tokens: int = Field(default=80, ge=0, le=400)
    index_concurrency: int = Field(default=3, ge=1, le=16)

    # Retrieval settings
    dense_top_k: int = Field(default=25, ge=5, le=100)
    bm25_top_k: int = Field(default=25, ge=5, le=100)
    rerank_top_n: int = Field(default=20, ge=5, le=50)
    final_top_k: int = Field(default=6, ge=1, le=20)
    max_multimodal_images: int = Field(default=3, ge=0, le=6)
    enable_reranker: bool = Field(default=True)

    # Default folder
    default_target_folder: str = Field(default="")

    @property
    def resolved_data_dir(self) -> Path:
        p = Path(self.data_dir)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def sqlite_path(self) -> Path:
        return self.resolved_data_dir / "folderbrain.db"

    @property
    def qdrant_path(self) -> Path:
        path = self.resolved_data_dir / "qdrant"
        path.mkdir(parents=True, exist_ok=True)
        return path


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment."""
    return Settings()


def mask_secret(secret: str) -> str:
    """Mask an API key for safe display in API responses."""
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"
