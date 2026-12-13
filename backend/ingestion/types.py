"""Shared parser types and file categorization rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

IGNORED_DIR_NAMES = {
    ".git",
    ".svn",
    ".hg",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".folderbrain_cache",
    ".folderbrain_data",
    ".idea",
    ".vscode",
    "dist",
    "build",
}

PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
OFFICE_EXTENSIONS = {".docx", ".pptx"}
SPREADSHEET_EXTENSIONS = {".xlsx", ".csv", ".tsv", ".json"}
CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".sql",
    ".yaml",
    ".yml",
}
TEXT_EXTENSIONS = {".txt", ".md", ".html", ".htm"}
MEDIA_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4", ".mov"}

SUPPORTED_EXTENSIONS = (
    PDF_EXTENSIONS
    | IMAGE_EXTENSIONS
    | OFFICE_EXTENSIONS
    | SPREADSHEET_EXTENSIONS
    | CODE_EXTENSIONS
    | TEXT_EXTENSIONS
    | MEDIA_EXTENSIONS
)


def categorize_extension(ext: str) -> str:
    ext = ext.lower()
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in OFFICE_EXTENSIONS:
        return "office"
    if ext in SPREADSHEET_EXTENSIONS:
        return "spreadsheet"
    if ext in CODE_EXTENSIONS:
        return "code"
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ext in MEDIA_EXTENSIONS:
        return "media"
    return "unknown"


def should_ignore_path(path: Path, root: Path) -> bool:
    """Return True if path or any ancestor inside root is hidden or ignored."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True
    for part in rel.parts:
        if part.startswith(".") or part in IGNORED_DIR_NAMES:
            return True
    return False


class SkipFileError(Exception):
    """Raised when a file should be cleanly recorded as skipped (not failed)."""


@dataclass
class ParsedSection:
    text: str
    location: str
    image_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParseResult:
    sections: list[ParsedSection]
    extracted_assets: list[str] = field(default_factory=list)
