"""Pydantic v2 schemas for FolderBraino API, manifest, retrieval, and chat."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

FileStatus = Literal["pending", "indexing", "indexed", "failed", "skipped"]
ProviderMode = Literal["ollama", "gemini"]


class FileRecord(BaseModel):
    file_path: str
    rel_path: str
    file_hash: str
    file_type: str
    file_category: str
    file_size: int
    last_modified: float
    chunk_count: int = 0
    status: FileStatus = "pending"
    error_message: str | None = None
    indexed_at: str | None = None


class ChunkRecord(BaseModel):
    chunk_id: str
    file_path: str
    rel_path: str
    file_type: str
    file_category: str
    chunk_index: int
    location: str
    breadcrumb: str
    content: str
    image_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    file_path: str
    rel_path: str
    filename: str
    file_type: str
    file_category: str
    location: str
    breadcrumb: str
    content: str
    snippet: str
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    image_path: str | None = None
    image_url: str | None = None


class ScanRequest(BaseModel):
    folder_path: str
    force_reindex: bool = False
    enable_watcher: bool | None = None


class WatcherToggleRequest(BaseModel):
    enabled: bool
    folder_path: str | None = None


class DeleteFilesRequest(BaseModel):
    file_paths: list[str] = Field(default_factory=list)
    delete_all: bool = False


class SyncProgressState(BaseModel):
    active_folder: str | None = None
    watcher_enabled: bool = False
    is_syncing: bool = False
    total_files: int = 0
    processed_files: int = 0
    indexed_files: int = 0
    failed_files: int = 0
    skipped_files: int = 0
    pending_files: int = 0
    current_file: str | None = None
    last_event: str | None = None


class ChatFilter(BaseModel):
    subfolder: str | None = None
    file_types: list[str] = Field(default_factory=list)
    file_paths: list[str] = Field(default_factory=list)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    filters: ChatFilter | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class SettingsPublic(BaseModel):
    provider_mode: ProviderMode
    ollama_base_url: str
    ollama_embed_model: str
    ollama_chat_model: str
    ollama_vision_model: str
    gemini_api_key_set: bool
    gemini_api_key_masked: str
    gemini_embed_model: str
    gemini_chat_model: str
    gemini_vision_model: str
    dense_top_k: int
    bm25_top_k: int
    rerank_top_n: int
    final_top_k: int
    max_multimodal_images: int
    enable_reranker: bool
    index_concurrency: int
    active_folder: str | None = None
    watcher_enabled: bool = False


class SettingsUpdateRequest(BaseModel):
    provider_mode: ProviderMode | None = None
    ollama_base_url: str | None = None
    ollama_embed_model: str | None = None
    ollama_chat_model: str | None = None
    ollama_vision_model: str | None = None
    gemini_api_key: str | None = None
    gemini_embed_model: str | None = None
    gemini_chat_model: str | None = None
    gemini_vision_model: str | None = None
    dense_top_k: int | None = Field(default=None, ge=5, le=100)
    bm25_top_k: int | None = Field(default=None, ge=5, le=100)
    rerank_top_n: int | None = Field(default=None, ge=5, le=50)
    final_top_k: int | None = Field(default=None, ge=1, le=20)
    max_multimodal_images: int | None = Field(default=None, ge=0, le=6)
    enable_reranker: bool | None = None


class IndexStats(BaseModel):
    active_folder: str | None
    total_files: int
    indexed_files: int
    failed_files: int
    skipped_files: int
    pending_files: int
    total_chunks: int
    sqlite_size_bytes: int
    qdrant_size_bytes: int
    cache_size_bytes: int
    total_storage_bytes: int
    embedding_model: str
    embedding_dimension: int | None
    provider_mode: ProviderMode
    reindex_recommended: bool = False


class ProviderHealth(BaseModel):
    ok: bool
    provider_mode: ProviderMode
    details: str
    models_available: list[str] = Field(default_factory=list)


class AnalyzedModel(BaseModel):
    name: str
    size_bytes: int = 0
    family: str = ""
    parameter_size: str = ""
    quantization: str = ""
    capabilities: list[str] = Field(default_factory=list)
    supports_embedding: bool = False
    supports_vision: bool = False
    supports_chat: bool = True


class RecommendedModel(BaseModel):
    name: str
    role: Literal["embedding", "vision", "chat"]
    size_hint: str
    reason: str
    installed: bool = False


class ModelAnalysisResponse(BaseModel):
    provider_mode: ProviderMode
    ollama_running: bool = False
    ollama_base_url: str = ""
    gemini_api_key_set: bool = False
    installed_models: list[AnalyzedModel] = Field(default_factory=list)
    recommended_models: list[RecommendedModel] = Field(default_factory=list)
    embedding_ready: bool = False
    chat_ready: bool = False
    vision_ready: bool = False
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    best_available_config: dict[str, str] = Field(default_factory=dict)


class OllamaPullRequest(BaseModel):
    model: str = Field(min_length=1)
