"""Recursive folder scanner and SHA-256 file hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path

from backend.ingestion.types import should_ignore_path


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest streaming in chunks."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def scan_directory(root_folder: Path) -> list[Path]:
    """Recursively list all non-ignored files under root_folder."""
    files: list[Path] = []
    if not root_folder.exists() or not root_folder.is_dir():
        return files

    for item in root_folder.rglob("*"):
        if item.is_file() and not should_ignore_path(item, root_folder):
            files.append(item.resolve())
    files.sort()
    return files
