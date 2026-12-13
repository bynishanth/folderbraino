"""Watchdog live folder observer with debounced incremental re-indexing."""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from backend.ingestion.types import should_ignore_path
from backend.sync.worker import IndexingEngine

logger = logging.getLogger(__name__)


class _DebouncedEventHandler(FileSystemEventHandler):
    """Bridges Watchdog OS thread callbacks into the asyncio IndexingEngine."""

    def __init__(
        self,
        root_folder: Path,
        engine: IndexingEngine,
        loop: asyncio.AbstractEventLoop,
        debounce_seconds: float = 0.5,
    ) -> None:
        super().__init__()
        self.root_folder = root_folder.resolve()
        self.engine = engine
        self.loop = loop
        self.debounce_seconds = debounce_seconds
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def _schedule(self, key: str, fn) -> None:
        with self._lock:
            existing = self._timers.pop(key, None)
            if existing is not None:
                existing.cancel()
            timer = threading.Timer(self.debounce_seconds, fn)
            timer.daemon = True
            self._timers[key] = timer
            timer.start()

    def cancel_all(self) -> None:
        with self._lock:
            for t in self._timers.values():
                t.cancel()
            self._timers.clear()

    def _should_skip(self, raw_path: str) -> bool:
        return should_ignore_path(Path(raw_path).resolve(), self.root_folder)

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory or self._should_skip(event.src_path):
            return
        p = Path(event.src_path).resolve()
        self._schedule(
            f"upsert:{p}",
            lambda: asyncio.run_coroutine_threadsafe(self.engine.enqueue_upsert(p), self.loop),
        )

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory or self._should_skip(event.src_path):
            return
        p = Path(event.src_path).resolve()
        self._schedule(
            f"upsert:{p}",
            lambda: asyncio.run_coroutine_threadsafe(self.engine.enqueue_upsert(p), self.loop),
        )

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory or self._should_skip(event.src_path):
            return
        p = Path(event.src_path).resolve()
        self._schedule(
            f"delete:{p}",
            lambda: asyncio.run_coroutine_threadsafe(self.engine.enqueue_delete(p), self.loop),
        )

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        if not self._should_skip(event.src_path):
            src = Path(event.src_path).resolve()
            self._schedule(
                f"delete:{src}",
                lambda: asyncio.run_coroutine_threadsafe(self.engine.enqueue_delete(src), self.loop),
            )
        dest_path = getattr(event, "dest_path", None)
        if dest_path and not self._should_skip(dest_path):
            dest = Path(dest_path).resolve()
            self._schedule(
                f"upsert:{dest}",
                lambda: asyncio.run_coroutine_threadsafe(self.engine.enqueue_upsert(dest), self.loop),
            )


class FolderWatcher:
    """Lifecycle wrapper around Watchdog Observer."""

    def __init__(self, engine: IndexingEngine) -> None:
        self.engine = engine
        self._observer: Observer | None = None
        self._handler: _DebouncedEventHandler | None = None
        self._watched_folder: Path | None = None

    @property
    def is_running(self) -> bool:
        return self._observer is not None and self._observer.is_alive()

    def start(self, folder_path: Path, loop: asyncio.AbstractEventLoop) -> None:
        resolved = folder_path.resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise ValueError(f"Cannot watch invalid folder: {folder_path}")

        if self.is_running and self._watched_folder == resolved:
            return

        self.stop()
        handler = _DebouncedEventHandler(resolved, self.engine, loop)
        observer = Observer()
        observer.schedule(handler, str(resolved), recursive=True)
        observer.start()

        self._handler = handler
        self._observer = observer
        self._watched_folder = resolved
        self.engine.set_watcher_enabled(True)
        logger.info("Watchdog started watching %s", resolved)

    def stop(self) -> None:
        if self._handler:
            self._handler.cancel_all()
            self._handler = None
        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=3.0)
            self._observer = None
        self._watched_folder = None
        self.engine.set_watcher_enabled(False)
        logger.info("Watchdog stopped.")
