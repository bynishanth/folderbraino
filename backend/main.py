"""FastAPI entrypoint for FolderBraino localhost Universal Folder RAG."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from backend.config import Settings, get_settings, mask_secret
from backend.models.schemas import (
    ChatRequest,
    DeleteFilesRequest,
    FileRecord,
    FileStatus,
    IndexStats,
    ModelAnalysisResponse,
    OllamaPullRequest,
    ProviderHealth,
    RetrievedChunk,
    ScanRequest,
    SettingsPublic,
    SettingsUpdateRequest,
    SyncProgressState,
    WatcherToggleRequest,
)
from backend.providers.base import AIProvider
from backend.providers.factory import build_provider
from backend.providers.model_analyzer import analyze_models, stream_ollama_pull
from backend.rag.pipeline import RagPipeline
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.reranker import LocalReranker
from backend.storage.qdrant_store import QdrantStore
from backend.storage.sqlite_store import SQLiteStore
from backend.sync.watcher import FolderWatcher
from backend.sync.worker import IndexingEngine, format_sse_message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("folderbrain")


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


class AppContainer:
    """Holds application singletons and runtime configuration."""

    def __init__(self, base_settings: Settings | None = None) -> None:
        self._env_settings = base_settings or get_settings()
        self._provider_override: AIProvider | None = None
        self.sqlite = SQLiteStore(self._env_settings.sqlite_path)
        self.qdrant = QdrantStore(self._env_settings.qdrant_path)
        self.reranker = LocalReranker(
            cache_dir=self._env_settings.resolved_data_dir / "flashrank_cache"
        )
        self.engine = IndexingEngine(
            sqlite_store=self.sqlite,
            qdrant_store=self.qdrant,
            settings_getter=self.get_runtime_settings,
            provider_getter=self.get_provider,
        )
        self.watcher = FolderWatcher(self.engine)
        self.retriever = HybridRetriever(
            sqlite_store=self.sqlite,
            qdrant_store=self.qdrant,
            reranker=self.reranker,
            settings_getter=self.get_runtime_settings,
            provider_getter=self.get_provider,
        )
        self.rag = RagPipeline(
            retriever=self.retriever,
            settings_getter=self.get_runtime_settings,
            provider_getter=self.get_provider,
        )

    def get_runtime_settings(self) -> Settings:
        overrides: dict[str, Any] = self.sqlite.get_state("runtime_settings", {}) or {}
        if not overrides:
            return self._env_settings
        data = self._env_settings.model_dump()
        for key, val in overrides.items():
            if val is not None and key in data:
                data[key] = val
        return Settings(**data)

    def get_provider(self) -> AIProvider:
        if self._provider_override is not None:
            return self._provider_override
        return build_provider(self.get_runtime_settings())


def create_app(base_settings: Settings | None = None) -> FastAPI:
    container = AppContainer(base_settings=base_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await container.engine.start()
        loop = asyncio.get_running_loop()

        # Restore previously active folder & watcher if enabled
        settings = container.get_runtime_settings()
        if not container.engine.active_folder and settings.default_target_folder:
            p = Path(settings.default_target_folder).expanduser().resolve()
            if p.exists() and p.is_dir():
                container.engine.active_folder = p
                container.sqlite.set_state("active_folder", str(p))

        if (
            container.engine.active_folder
            and container.engine.active_folder.exists()
            and container.sqlite.get_state("watcher_enabled", False)
        ):
            try:
                container.watcher.start(container.engine.active_folder, loop)
            except Exception as exc:
                logger.warning("Could not restore folder watcher: %s", exc)

        try:
            yield
        finally:
            container.watcher.stop()
            await container.engine.stop()
            container.qdrant.close()
            container.sqlite.close()

    app = FastAPI(title="FolderBraino API", version="0.1.0", lifespan=lifespan)
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    # ------------------------------------------------------------------
    # Folder Browsing, Sync & Watcher Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/folders/browse")
    async def browse_folders(path: str | None = None) -> dict[str, Any]:
        """List directories on localhost for the folder selector modal."""
        if not path:
            target = Path.home()
        else:
            target = Path(path).expanduser().resolve()

        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a valid directory: {path}")

        dirs: list[dict[str, str]] = []
        try:
            for item in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if item.is_dir() and not item.name.startswith("."):
                    dirs.append({"name": item.name, "path": str(item.resolve())})
        except PermissionError:
            pass

        parent = str(target.parent) if target.parent != target else None
        return {
            "current": str(target),
            "parent": parent,
            "directories": dirs[:200],
        }

    @app.post("/api/sync/scan", response_model=SyncProgressState)
    async def scan_folder(req: ScanRequest) -> SyncProgressState:
        try:
            state = await container.engine.scan_folder(
                req.folder_path, force_reindex=req.force_reindex
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.enable_watcher is not None:
            loop = asyncio.get_running_loop()
            if req.enable_watcher and container.engine.active_folder:
                container.watcher.start(container.engine.active_folder, loop)
            else:
                container.watcher.stop()
            state = container.engine.get_progress_state()
        return state

    @app.post("/api/sync/watcher", response_model=SyncProgressState)
    async def toggle_watcher(req: WatcherToggleRequest) -> SyncProgressState:
        if req.enabled:
            target = (
                Path(req.folder_path).expanduser().resolve()
                if req.folder_path
                else container.engine.active_folder
            )
            if not target or not target.exists() or not target.is_dir():
                raise HTTPException(
                    status_code=400,
                    detail="Select and scan a valid folder before enabling the live watcher.",
                )
            container.engine.active_folder = target
            container.sqlite.set_state("active_folder", str(target))
            container.watcher.start(target, asyncio.get_running_loop())
        else:
            container.watcher.stop()
        return container.engine.get_progress_state()

    @app.get("/api/sync/status", response_model=SyncProgressState)
    async def sync_status() -> SyncProgressState:
        return container.engine.get_progress_state()

    @app.get("/api/sync/events")
    async def sync_events() -> StreamingResponse:
        queue = container.engine.subscribe()

        async def event_generator():
            try:
                # Send initial snapshot immediately
                initial = {
                    "event": "snapshot",
                    "state": container.engine.get_progress_state().model_dump(),
                }
                yield format_sse_message(initial)

                while True:
                    try:
                        payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield format_sse_message(payload)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                container.engine.unsubscribe(queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/files", response_model=list[FileRecord])
    async def list_files(
        status: FileStatus | None = None,
        file_type: str | None = None,
        search: str | None = None,
    ) -> list[FileRecord]:
        return container.sqlite.list_files(
            status=status, file_type=file_type, search=search
        )

    @app.post("/api/files/delete", response_model=SyncProgressState)
    async def delete_files(req: DeleteFilesRequest) -> SyncProgressState:
        return await container.engine.delete_files_from_index(
            file_paths=req.file_paths, delete_all=req.delete_all
        )

    # ------------------------------------------------------------------
    # Hybrid Retrieval & Multimodal Chat Endpoints
    # ------------------------------------------------------------------

    @app.post("/api/search", response_model=list[RetrievedChunk])
    async def hybrid_search(req: ChatRequest) -> list[RetrievedChunk]:
        return await container.retriever.retrieve(
            query=req.query,
            filters=req.filters,
            top_k_override=req.top_k,
        )

    @app.post("/api/chat")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        return StreamingResponse(
            container.rag.stream_answer(req),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/media")
    async def get_media(path: str = Query(..., description="Absolute path to indexed image")) -> FileResponse:
        active = container.engine.active_folder
        if not active:
            raise HTTPException(status_code=404, detail="No active folder.")
        resolved = Path(path).resolve()
        cache_dir = (container.get_runtime_settings().resolved_data_dir / "extracted_images").resolve()
        allowed_roots = [active.resolve(), cache_dir]
        if not any(resolved == r or r in resolved.parents for r in allowed_roots):
            raise HTTPException(status_code=403, detail="Access denied outside active folder.")
        if not resolved.exists() or not resolved.is_file():
            # Fallback for migrated extracted images moved out of attached folder cache
            migrated = cache_dir / resolved.name
            if ".folderbrain_cache" in path and migrated.exists() and migrated.is_file():
                return FileResponse(str(migrated))
            raise HTTPException(status_code=404, detail="Image not found.")
        return FileResponse(str(resolved))

    # ------------------------------------------------------------------
    # Settings & Stats Endpoints
    # ------------------------------------------------------------------

    def _to_public_settings(s: Settings) -> SettingsPublic:
        return SettingsPublic(
            provider_mode=s.provider_mode,
            ollama_base_url=s.ollama_base_url,
            ollama_embed_model=s.ollama_embed_model,
            ollama_chat_model=s.ollama_chat_model,
            ollama_vision_model=s.ollama_vision_model,
            gemini_api_key_set=bool(s.gemini_api_key),
            gemini_api_key_masked=mask_secret(s.gemini_api_key),
            gemini_embed_model=s.gemini_embed_model,
            gemini_chat_model=s.gemini_chat_model,
            gemini_vision_model=s.gemini_vision_model,
            dense_top_k=s.dense_top_k,
            bm25_top_k=s.bm25_top_k,
            rerank_top_n=s.rerank_top_n,
            final_top_k=s.final_top_k,
            max_multimodal_images=s.max_multimodal_images,
            enable_reranker=s.enable_reranker,
            index_concurrency=s.index_concurrency,
            active_folder=str(container.engine.active_folder)
            if container.engine.active_folder
            else None,
            watcher_enabled=container.watcher.is_running,
        )

    @app.get("/api/settings", response_model=SettingsPublic)
    async def get_settings_endpoint() -> SettingsPublic:
        return _to_public_settings(container.get_runtime_settings())

    @app.put("/api/settings", response_model=SettingsPublic)
    async def update_settings_endpoint(req: SettingsUpdateRequest) -> SettingsPublic:
        overrides: dict[str, Any] = container.sqlite.get_state("runtime_settings", {}) or {}
        updates = req.model_dump(exclude_none=True)
        # Do not overwrite existing API key with empty string unless explicitly desired
        if "gemini_api_key" in updates and updates["gemini_api_key"] == "":
            updates.pop("gemini_api_key")
        overrides.update(updates)
        container.sqlite.set_state("runtime_settings", overrides)
        return _to_public_settings(container.get_runtime_settings())

    @app.get("/api/settings/health", response_model=ProviderHealth)
    async def check_provider_health() -> ProviderHealth:
        provider = container.get_provider()
        return await provider.health_check()

    @app.get("/api/models/analyze", response_model=ModelAnalysisResponse)
    async def analyze_models_endpoint() -> ModelAnalysisResponse:
        return await analyze_models(container.get_runtime_settings())

    @app.post("/api/models/auto-configure", response_model=SettingsPublic)
    async def auto_configure_models() -> SettingsPublic:
        s = container.get_runtime_settings()
        analysis = await analyze_models(s)
        overrides: dict[str, Any] = container.sqlite.get_state("runtime_settings", {}) or {}
        overrides.update(analysis.best_available_config)
        container.sqlite.set_state("runtime_settings", overrides)
        return _to_public_settings(container.get_runtime_settings())

    @app.post("/api/ollama/pull")
    async def pull_ollama_model(req: OllamaPullRequest) -> StreamingResponse:
        s = container.get_runtime_settings()
        return StreamingResponse(
            stream_ollama_pull(s.ollama_base_url, req.model),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/stats", response_model=IndexStats)
    async def get_stats() -> IndexStats:
        s = container.get_runtime_settings()
        provider = container.get_provider()
        counts = container.sqlite.get_counts()

        sqlite_size = _dir_size_bytes(s.sqlite_path)
        qdrant_size = _dir_size_bytes(s.qdrant_path)
        cache_size = _dir_size_bytes(s.resolved_data_dir / "extracted_images")

        indexed_embed_model = container.sqlite.get_state("embedding_model")
        indexed_dim = container.sqlite.get_state("embedding_dimension")
        reindex_recommended = bool(
            indexed_embed_model
            and indexed_embed_model != provider.embed_model
            and counts["total_chunks"] > 0
        )

        return IndexStats(
            active_folder=str(container.engine.active_folder)
            if container.engine.active_folder
            else None,
            total_files=counts["total_files"],
            indexed_files=counts["indexed_files"],
            failed_files=counts["failed_files"],
            skipped_files=counts["skipped_files"],
            pending_files=counts["pending_files"] + counts["indexing_files"],
            total_chunks=counts["total_chunks"],
            sqlite_size_bytes=sqlite_size,
            qdrant_size_bytes=qdrant_size,
            cache_size_bytes=cache_size,
            total_storage_bytes=sqlite_size + qdrant_size + cache_size,
            embedding_model=provider.embed_model,
            embedding_dimension=indexed_dim,
            provider_mode=s.provider_mode,
            reindex_recommended=reindex_recommended,
        )

    return app


app = create_app()
