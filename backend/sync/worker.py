"""Async background indexing worker pool with SSE progress broadcasting."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.ingestion.chunker import chunk_sections
from backend.ingestion.registry import parse_file
from backend.ingestion.types import SkipFileError, categorize_extension
from backend.models.schemas import FileRecord, SyncProgressState
from backend.providers.base import AIProvider
from backend.storage.qdrant_store import QdrantStore
from backend.storage.sqlite_store import SQLiteStore, normalize_rel_path
from backend.sync.scanner import compute_sha256, scan_directory

logger = logging.getLogger(__name__)


class IndexingEngine:
    """Manages folder scanning, incremental SHA-256 sync, worker pool, and SSE updates."""

    def __init__(
        self,
        sqlite_store: SQLiteStore,
        qdrant_store: QdrantStore,
        settings_getter: Callable[[], Settings],
        provider_getter: Callable[[], AIProvider],
    ) -> None:
        self.sqlite = sqlite_store
        self.qdrant = qdrant_store
        self._get_settings = settings_getter
        self._get_provider = provider_getter

        self._queue: asyncio.Queue[tuple[str, Path, bool]] = asyncio.Queue()
        self._workers: list[asyncio.Task[Any]] = []
        self._running = False
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._active_jobs: int = 0
        self._session_total: int = 0
        self._session_processed: int = 0
        self._current_file: str | None = None
        self._last_event: str | None = None
        self._watcher_enabled: bool = bool(self.sqlite.get_state("watcher_enabled", False))
        self._scan_lock = asyncio.Lock()
        self._epoch: int = 0

        saved_folder = self.sqlite.get_state("active_folder")
        self.active_folder: Path | None = Path(saved_folder) if saved_folder else None

    async def start(self) -> None:
        if self._running:
            return
        # Recover interrupted files cleanly on startup
        for rec in self.sqlite.list_files():
            if rec.status in ("indexing", "pending"):
                if rec.chunk_count > 0:
                    self.sqlite.update_file_status(rec.file_path, "indexed")
                elif Path(rec.file_path).exists():
                    await self._queue.put(("index", Path(rec.file_path), False))
        self._running = True
        concurrency = max(2, self._get_settings().index_concurrency)
        for i in range(concurrency):
            task = asyncio.create_task(self._worker_loop(i), name=f"folderbrain-worker-{i}")
            self._workers.append(task)

    async def stop(self) -> None:
        self._running = False
        for w in self._workers:
            w.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def _emit(self, event_type: str, extra: dict[str, Any] | None = None) -> None:
        self._last_event = event_type
        payload = {
            "event": event_type,
            "state": self.get_progress_state().model_dump(),
        }
        if extra:
            payload.update(extra)
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self._subscribers:
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    def set_watcher_enabled(self, enabled: bool) -> None:
        self._watcher_enabled = enabled
        self.sqlite.set_state("watcher_enabled", enabled)
        self._emit("watcher_toggled", {"watcher_enabled": enabled})

    def get_progress_state(self) -> SyncProgressState:
        counts = self.sqlite.get_counts()
        is_syncing = self._active_jobs > 0 or not self._queue.empty()
        total = max(self._session_total, counts["total_files"]) if is_syncing else counts["total_files"]
        processed = (
            self._session_processed
            if is_syncing and self._session_total > 0
            else counts["indexed_files"] + counts["failed_files"] + counts["skipped_files"]
        )
        return SyncProgressState(
            active_folder=str(self.active_folder) if self.active_folder else None,
            watcher_enabled=self._watcher_enabled,
            is_syncing=is_syncing,
            total_files=total,
            processed_files=min(processed, total),
            indexed_files=counts["indexed_files"],
            failed_files=counts["failed_files"],
            skipped_files=counts["skipped_files"],
            pending_files=counts["pending_files"] + counts["indexing_files"],
            current_file=self._current_file,
            last_event=self._last_event,
        )

    @staticmethod
    def _delete_asset_files(asset_paths: list[str]) -> None:
        for raw in asset_paths:
            try:
                p = Path(raw)
                if p.exists() and p.is_file():
                    p.unlink()
            except Exception as exc:
                logger.debug("Could not delete cached asset %s: %s", raw, exc)

    async def scan_folder(self, folder_path: str, force_reindex: bool = False) -> SyncProgressState:
        """Scan target folder, purge removed files, and enqueue changed/new files."""
        async with self._scan_lock:
            target = Path(folder_path).expanduser().resolve()
            if not target.exists() or not target.is_dir():
                raise ValueError(f"Directory does not exist: {folder_path}")

            switching_folder = self.active_folder is not None and self.active_folder != target
            if switching_folder:
                self._epoch += 1
                # Drain pending queue before clearing old folder state
                while not self._queue.empty():
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except asyncio.QueueEmpty:
                        break
                old_assets = self.sqlite.clear_all_index_data()
                self._delete_asset_files(old_assets)
                self.qdrant.clear_all_collections()

            self.active_folder = target
            self.sqlite.set_state("active_folder", str(target))

            disk_files = await asyncio.to_thread(scan_directory, target)
            # Process smaller files first so progress bar advances immediately
            disk_files.sort(key=lambda p: p.stat().st_size if p.exists() else 0)
            disk_path_strs = {str(p) for p in disk_files}

            # Purge deleted files no longer on disk
            existing_records = self.sqlite.list_files()
            for rec in existing_records:
                if rec.file_path not in disk_path_strs:
                    await self._purge_file(Path(rec.file_path))

            queued_count = 0
            self._session_processed = 0
            self._session_total = len(disk_files)

            for path in disk_files:
                file_str = str(path)
                rel = normalize_rel_path(str(path.relative_to(target)))
                stat = path.stat()
                file_hash = await asyncio.to_thread(compute_sha256, path)
                existing = self.sqlite.get_file(file_str)

                if (
                    not force_reindex
                    and existing is not None
                    and existing.file_hash == file_hash
                    and existing.status in ("indexed", "skipped")
                ):
                    self._session_processed += 1
                    continue

                ext = path.suffix.lower()
                self.sqlite.upsert_file(
                    FileRecord(
                        file_path=file_str,
                        rel_path=rel,
                        file_hash=file_hash,
                        file_type=ext or "none",
                        file_category=categorize_extension(ext),
                        file_size=stat.st_size,
                        last_modified=stat.st_mtime,
                        chunk_count=existing.chunk_count if existing else 0,
                        status="pending",
                        error_message=None,
                    )
                )
                await self._queue.put(("index", path, force_reindex))
                queued_count += 1

            self._emit("scan_started", {"queued_files": queued_count})
            if queued_count == 0:
                self._emit("scan_completed", {"queued_files": 0})
            return self.get_progress_state()

    async def enqueue_upsert(self, file_path: Path) -> None:
        if not self.active_folder:
            return
        resolved = file_path.resolve()
        if not resolved.exists() or not resolved.is_file():
            return
        try:
            rel = normalize_rel_path(str(resolved.relative_to(self.active_folder)))
        except ValueError:
            return
        stat = resolved.stat()
        file_hash = await asyncio.to_thread(compute_sha256, resolved)
        existing = self.sqlite.get_file(str(resolved))
        if existing and existing.file_hash == file_hash and existing.status in ("indexed", "skipped"):
            return

        ext = resolved.suffix.lower()
        self.sqlite.upsert_file(
            FileRecord(
                file_path=str(resolved),
                rel_path=rel,
                file_hash=file_hash,
                file_type=ext or "none",
                file_category=categorize_extension(ext),
                file_size=stat.st_size,
                last_modified=stat.st_mtime,
                status="pending",
            )
        )
        if self._session_total == 0 or not self.get_progress_state().is_syncing:
            counts = self.sqlite.get_counts()
            self._session_total = counts["total_files"]
            self._session_processed = max(0, self._session_total - 1)
        else:
            self._session_total += 1
        await self._queue.put(("index", resolved, False))
        self._emit("file_queued", {"file": rel})

    async def enqueue_delete(self, file_path: Path) -> None:
        await self._queue.put(("delete", file_path.resolve(), False))

    async def delete_files_from_index(
        self, file_paths: list[str], delete_all: bool = False
    ) -> SyncProgressState:
        """Immediately purge selected files (or entire index) from SQLite, Qdrant, and cache."""
        if delete_all:
            self._epoch += 1
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except asyncio.QueueEmpty:
                    break
            old_assets = self.sqlite.clear_all_index_data()
            self._delete_asset_files(old_assets)
            self.qdrant.clear_all_collections()
            self._session_total = 0
            self._session_processed = 0
            self._emit("file_deleted", {"delete_all": True})
            return self.get_progress_state()

        for raw_path in file_paths:
            await self._purge_file(Path(raw_path))
        counts = self.sqlite.get_counts()
        self._session_total = counts["total_files"]
        self._session_processed = (
            counts["indexed_files"] + counts["failed_files"] + counts["skipped_files"]
        )
        return self.get_progress_state()

    async def wait_until_idle(self) -> None:
        await self._queue.join()

    async def _worker_loop(self, worker_idx: int) -> None:
        logger.debug("Started worker %d", worker_idx)
        while self._running:
            try:
                action, path, force = await self._queue.get()
            except asyncio.CancelledError:
                break

            self._active_jobs += 1
            try:
                if action == "delete":
                    await self._purge_file(path)
                else:
                    await self._process_file(path, force=force)
            except Exception as exc:
                logger.exception("Unhandled error in worker %d on %s: %s", worker_idx, path, exc)
            finally:
                self._active_jobs -= 1
                self._queue.task_done()
                if self._active_jobs == 0 and self._queue.empty():
                    self._current_file = None
                    self._emit("scan_completed")

    async def _purge_file(self, path: Path) -> None:
        file_str = str(path)
        self.qdrant.delete_file_vectors(file_str)
        assets = self.sqlite.delete_file(file_str)
        self._delete_asset_files(assets)
        self._emit("file_deleted", {"file_path": file_str})

    async def _process_file(self, path: Path, force: bool = False) -> None:
        del force
        if not self.active_folder or not path.exists():
            return

        job_epoch = self._epoch
        file_str = str(path)
        try:
            rel = normalize_rel_path(str(path.relative_to(self.active_folder)))
        except ValueError:
            return

        self._current_file = rel
        self.sqlite.update_file_status(file_str, "indexing", error_message=None)
        self._emit("file_started", {"file": rel})

        settings = self._get_settings()
        provider = self._get_provider()
        ext = path.suffix.lower() or "none"
        category = categorize_extension(ext)

        def _report_progress(label: str) -> None:
            if job_epoch == self._epoch:
                self._current_file = label
                self._emit("file_started", {"file": label})

        try:
            cache_dir = self._get_settings().resolved_data_dir / "extracted_images"
            parse_result = await parse_file(
                path,
                self.active_folder,
                provider,
                cache_dir=cache_dir,
                progress_cb=_report_progress,
            )
            chunks = chunk_sections(
                parse_result.sections,
                file_path=file_str,
                rel_path=rel,
                file_type=ext,
                file_category=category,
                target_tokens=settings.chunk_target_tokens,
                overlap_tokens=settings.chunk_overlap_tokens,
            )

            # Compute embeddings before committing chunks so failed embeddings don't leave orphan SQLite chunks
            vectors: list[list[float]] = []
            if chunks:
                batch_size = 64
                for i in range(0, len(chunks), batch_size):
                    batch_texts = [c.content for c in chunks[i : i + batch_size]]
                    batch_vecs = await provider.embed_texts(batch_texts)
                    vectors.extend(batch_vecs)

            # Abort cleanly if the user switched folders while this file was parsing/embedding
            if job_epoch != self._epoch:
                return

            # Remove old Qdrant vectors and replace SQLite chunks atomically after embedding succeeds
            self.qdrant.delete_file_vectors(file_str)
            stale_assets = self.sqlite.replace_file_chunks(
                file_str, chunks, parse_result.extracted_assets
            )
            self._delete_asset_files(stale_assets)

            if chunks:
                dim = self.qdrant.upsert_chunks(chunks, vectors)
                self.sqlite.set_state("embedding_dimension", dim)
                self.sqlite.set_state("embedding_model", provider.embed_model)
                self.sqlite.set_state("embedding_provider", provider.mode)

            self.sqlite.update_file_status(
                file_str, "indexed", chunk_count=len(chunks), error_message=None
            )
            self._session_processed += 1
            self._emit("file_completed", {"file": rel, "status": "indexed", "chunks": len(chunks)})

        except SkipFileError as exc:
            self.qdrant.delete_file_vectors(file_str)
            stale_assets = self.sqlite.replace_file_chunks(file_str, [], [])
            self._delete_asset_files(stale_assets)
            self.sqlite.update_file_status(
                file_str, "skipped", chunk_count=0, error_message=str(exc)
            )
            self._session_processed += 1
            self._emit("file_completed", {"file": rel, "status": "skipped", "reason": str(exc)})

        except Exception as exc:
            logger.warning("Failed to index %s: %s", rel, exc)
            self.sqlite.update_file_status(
                file_str, "failed", error_message=str(exc)[:500]
            )
            self._session_processed += 1
            self._emit("file_completed", {"file": rel, "status": "failed", "error": str(exc)})


def format_sse_message(payload: dict[str, Any]) -> str:
    return f"event: {payload.get('event', 'message')}\ndata: {json.dumps(payload)}\n\n"
