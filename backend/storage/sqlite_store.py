"""SQLite manifest, chunk store, FTS5 BM25 index, and runtime state persistence."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.models.schemas import ChatFilter, ChunkRecord, FileRecord, FileStatus, RetrievedChunk


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_rel_path(rel_path: str) -> str:
    """Normalize relative path separators to forward slashes."""
    return rel_path.replace("\\", "/").lstrip("./")


def folder_prefixes_for_rel_path(rel_path: str) -> list[str]:
    """Return all ancestor folder prefixes for a forward-slash relative path."""
    norm = normalize_rel_path(rel_path)
    parts = norm.split("/")[:-1]
    prefixes: list[str] = []
    acc: list[str] = []
    for part in parts:
        acc.append(part)
        prefixes.append("/".join(acc))
    return prefixes


class SQLiteStore:
    """Thread-safe SQLite storage for file manifest, chunks, FTS5 BM25, and app state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    file_path TEXT PRIMARY KEY,
                    rel_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_category TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    last_modified REAL NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    indexed_at TEXT
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_files_rel ON files(rel_path);")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_category TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    location TEXT NOT NULL,
                    breadcrumb TEXT NOT NULL,
                    content TEXT NOT NULL,
                    image_path TEXT,
                    metadata_json TEXT NOT NULL
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(file_type);")

            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    file_path UNINDEXED,
                    rel_path,
                    breadcrumb,
                    content,
                    tokenize='porter unicode61'
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS extracted_assets (
                    asset_path TEXT PRIMARY KEY,
                    source_file_path TEXT NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_assets_source ON extracted_assets(source_file_path);"
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # App State / Runtime Settings
    # ------------------------------------------------------------------

    def get_state(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM app_state WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return default
            try:
                return json.loads(row["value"])
            except json.JSONDecodeError:
                return row["value"]

    def set_state(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO app_state (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, json.dumps(value)),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # File Manifest CRUD
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_file_record(row: sqlite3.Row) -> FileRecord:
        return FileRecord(
            file_path=row["file_path"],
            rel_path=row["rel_path"],
            file_hash=row["file_hash"],
            file_type=row["file_type"],
            file_category=row["file_category"],
            file_size=row["file_size"],
            last_modified=row["last_modified"],
            chunk_count=row["chunk_count"],
            status=row["status"],
            error_message=row["error_message"],
            indexed_at=row["indexed_at"],
        )

    def get_file(self, file_path: str) -> FileRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM files WHERE file_path = ?", (file_path,)
            ).fetchone()
            return self._row_to_file_record(row) if row else None

    def list_files(
        self,
        status: FileStatus | None = None,
        file_type: str | None = None,
        search: str | None = None,
    ) -> list[FileRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if file_type:
            clauses.append("file_type = ?")
            params.append(file_type.lower())
        if search:
            clauses.append("LOWER(rel_path) LIKE ?")
            params.append(f"%{search.lower()}%")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM files {where} ORDER BY rel_path ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_file_record(r) for r in rows]

    def upsert_file(self, record: FileRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO files (
                    file_path, rel_path, file_hash, file_type, file_category,
                    file_size, last_modified, chunk_count, status, error_message, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    rel_path = excluded.rel_path,
                    file_hash = excluded.file_hash,
                    file_type = excluded.file_type,
                    file_category = excluded.file_category,
                    file_size = excluded.file_size,
                    last_modified = excluded.last_modified,
                    chunk_count = excluded.chunk_count,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    indexed_at = excluded.indexed_at
                """,
                (
                    record.file_path,
                    normalize_rel_path(record.rel_path),
                    record.file_hash,
                    record.file_type.lower(),
                    record.file_category,
                    record.file_size,
                    record.last_modified,
                    record.chunk_count,
                    record.status,
                    record.error_message,
                    record.indexed_at or (_utc_now_iso() if record.status == "indexed" else None),
                ),
            )
            self._conn.commit()

    def update_file_status(
        self,
        file_path: str,
        status: FileStatus,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        with self._lock:
            if chunk_count is not None:
                self._conn.execute(
                    """
                    UPDATE files
                    SET status = ?, chunk_count = ?, error_message = ?,
                        indexed_at = CASE WHEN ? = 'indexed' THEN ? ELSE indexed_at END
                    WHERE file_path = ?
                    """,
                    (status, chunk_count, error_message, status, _utc_now_iso(), file_path),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE files
                    SET status = ?, error_message = ?,
                        indexed_at = CASE WHEN ? = 'indexed' THEN ? ELSE indexed_at END
                    WHERE file_path = ?
                    """,
                    (status, error_message, status, _utc_now_iso(), file_path),
                )
            self._conn.commit()

    def delete_file(self, file_path: str) -> list[str]:
        """Delete file manifest, chunks, FTS rows, and return associated extracted asset paths."""
        with self._lock:
            assets = [
                r["asset_path"]
                for r in self._conn.execute(
                    "SELECT asset_path FROM extracted_assets WHERE source_file_path = ?",
                    (file_path,),
                ).fetchall()
            ]
            self._conn.execute("DELETE FROM extracted_assets WHERE source_file_path = ?", (file_path,))
            self._conn.execute("DELETE FROM chunks_fts WHERE file_path = ?", (file_path,))
            self._conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))
            self._conn.execute("DELETE FROM files WHERE file_path = ?", (file_path,))
            self._conn.commit()
            return assets

    def clear_all_index_data(self) -> list[str]:
        """Clear all files, chunks, FTS rows, and return all extracted asset paths."""
        with self._lock:
            assets = [
                r["asset_path"]
                for r in self._conn.execute("SELECT asset_path FROM extracted_assets").fetchall()
            ]
            self._conn.execute("DELETE FROM extracted_assets")
            self._conn.execute("DELETE FROM chunks_fts")
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM files")
            self._conn.commit()
            return assets

    # ------------------------------------------------------------------
    # Chunks & Extracted Assets
    # ------------------------------------------------------------------

    def replace_file_chunks(
        self,
        file_path: str,
        chunks: list[ChunkRecord],
        extracted_assets: list[str] | None = None,
    ) -> list[str]:
        """Replace all chunks and extracted asset records for a file; returns stale asset paths."""
        with self._lock:
            old_assets = [
                r["asset_path"]
                for r in self._conn.execute(
                    "SELECT asset_path FROM extracted_assets WHERE source_file_path = ?",
                    (file_path,),
                ).fetchall()
            ]
            new_set = set(extracted_assets or [])
            stale_assets = [a for a in old_assets if a not in new_set]

            self._conn.execute("DELETE FROM chunks_fts WHERE file_path = ?", (file_path,))
            self._conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))
            self._conn.execute("DELETE FROM extracted_assets WHERE source_file_path = ?", (file_path,))

            for chunk in chunks:
                rel_norm = normalize_rel_path(chunk.rel_path)
                self._conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, file_path, rel_path, file_type, file_category,
                        chunk_index, location, breadcrumb, content, image_path, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.file_path,
                        rel_norm,
                        chunk.file_type.lower(),
                        chunk.file_category,
                        chunk.chunk_index,
                        chunk.location,
                        chunk.breadcrumb,
                        chunk.content,
                        chunk.image_path,
                        json.dumps(chunk.metadata),
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, file_path, rel_path, breadcrumb, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.file_path,
                        rel_norm,
                        chunk.breadcrumb,
                        chunk.content,
                    ),
                )

            for asset in new_set:
                self._conn.execute(
                    "INSERT OR REPLACE INTO extracted_assets (asset_path, source_file_path) VALUES (?, ?)",
                    (asset, file_path),
                )
            self._conn.commit()
            return stale_assets

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            ).fetchall()
        result: dict[str, ChunkRecord] = {}
        for row in rows:
            meta = {}
            try:
                meta = json.loads(row["metadata_json"])
            except Exception:
                pass
            result[row["chunk_id"]] = ChunkRecord(
                chunk_id=row["chunk_id"],
                file_path=row["file_path"],
                rel_path=row["rel_path"],
                file_type=row["file_type"],
                file_category=row["file_category"],
                chunk_index=row["chunk_index"],
                location=row["location"],
                breadcrumb=row["breadcrumb"],
                content=row["content"],
                image_path=row["image_path"],
                metadata=meta,
            )
        return result

    # ------------------------------------------------------------------
    # FTS5 BM25 Search
    # ------------------------------------------------------------------

    _STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "between", "by", "can",
        "compare", "comparison", "define", "describe", "difference", "differences",
        "diffrent", "different", "distinguish", "do", "does", "explain", "for",
        "from", "give", "how", "i", "in", "is", "it", "kind", "kinds", "list",
        "me", "of", "on", "or", "please", "tell", "that", "the", "these",
        "this", "those", "to", "type", "types", "various", "versus", "vs",
        "what", "whats", "when", "where", "which", "who", "why", "with",
        "you", "your", "answer", "question", "about", "using", "summary",
        "summarize",
    }

    @classmethod
    def _build_fts_queries(cls, query: str) -> list[str]:
        """Return prioritized FTS5 match expressions (strict AND first, then OR fallback)."""
        tokens = re.findall(r"[A-Za-z0-9_]+", query)
        seen: set[str] = set()
        all_tokens: list[str] = []
        content_tokens: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if low in seen:
                continue
            seen.add(low)
            all_tokens.append(tok)
            if low not in cls._STOPWORDS and len(low) >= 2:
                content_tokens.append(tok)

        chosen = content_tokens if content_tokens else all_tokens
        if not chosen:
            return []

        queries: list[str] = []
        if len(chosen) >= 2 and len(chosen) <= 6:
            queries.append(" AND ".join(f'"{t}"' for t in chosen))
        queries.append(" OR ".join(f'"{t}"' for t in chosen[:20]))
        return queries

    def search_bm25(
        self,
        query: str,
        top_k: int = 25,
        filters: ChatFilter | None = None,
        active_folder: str | None = None,
    ) -> list[RetrievedChunk]:
        fts_exprs = self._build_fts_queries(query)
        if not fts_exprs:
            return []

        base_where: list[str] = []
        base_params: list[Any] = []

        if active_folder:
            norm_folder = active_folder.rstrip("/\\")
            base_where.append("(c.file_path LIKE ? OR c.file_path LIKE ?)")
            base_params.extend([f"{norm_folder}\\%", f"{norm_folder}/%"])

        if filters:
            if filters.subfolder:
                sub = normalize_rel_path(filters.subfolder).strip("/")
                if sub:
                    base_where.append("(c.rel_path = ? OR c.rel_path LIKE ?)")
                    base_params.extend([sub, f"{sub}/%"])
            if filters.file_types:
                ft = [t.lower() if t.startswith(".") else f".{t.lower()}" for t in filters.file_types]
                placeholders = ",".join("?" for _ in ft)
                base_where.append(f"c.file_type IN ({placeholders})")
                base_params.extend(ft)
            if filters.file_paths:
                placeholders = ",".join("?" for _ in filters.file_paths)
                base_where.append(f"c.file_path IN ({placeholders})")
                base_params.extend(filters.file_paths)

        seen_ids: set[str] = set()
        results: list[RetrievedChunk] = []

        with self._lock:
            for expr in fts_exprs:
                if len(results) >= top_k:
                    break
                where_parts = ["chunks_fts MATCH ?", *base_where]
                params = [expr, *base_params, top_k]
                sql = f"""
                    SELECT
                        c.*,
                        -bm25(chunks_fts, 1.0, 1.5, 2.0) AS bm25_score
                    FROM chunks_fts
                    JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                    WHERE {' AND '.join(where_parts)}
                    ORDER BY bm25(chunks_fts, 1.0, 1.5, 2.0) ASC
                    LIMIT ?
                """
                rows = self._conn.execute(sql, params).fetchall()
                for row in rows:
                    cid = row["chunk_id"]
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    content = row["content"]
                    snippet = content[:360].strip() + ("..." if len(content) > 360 else "")
                    results.append(
                        RetrievedChunk(
                            chunk_id=cid,
                            file_path=row["file_path"],
                            rel_path=row["rel_path"],
                            filename=Path(row["rel_path"]).name,
                            file_type=row["file_type"],
                            file_category=row["file_category"],
                            location=row["location"],
                            breadcrumb=row["breadcrumb"],
                            content=content,
                            snippet=snippet,
                            score=float(row["bm25_score"]),
                            bm25_rank=len(results) + 1,
                            image_path=row["image_path"],
                        )
                    )
                    if len(results) >= top_k:
                        break
        return results

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM files GROUP BY status"
            ).fetchall()
            counts = {
                "total_files": 0,
                "indexed_files": 0,
                "failed_files": 0,
                "skipped_files": 0,
                "pending_files": 0,
                "indexing_files": 0,
            }
            for r in rows:
                st = r["status"]
                cnt = int(r["cnt"])
                counts["total_files"] += cnt
                key = f"{st}_files"
                if key in counts:
                    counts[key] = cnt

            chunk_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            counts["total_chunks"] = int(chunk_row["cnt"]) if chunk_row else 0
            return counts
