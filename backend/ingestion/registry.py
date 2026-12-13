"""Modular parser registry routing supported extensions to specialized parsers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from backend.ingestion.parsers.image_parser import parse_image
from backend.ingestion.parsers.media_parser import parse_media
from backend.ingestion.parsers.office_parser import parse_office
from backend.ingestion.parsers.pdf_parser import parse_pdf
from backend.ingestion.parsers.tabular_parser import parse_tabular
from backend.ingestion.parsers.text_code_parser import parse_text_or_code
from backend.ingestion.types import (
    CODE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    MEDIA_EXTENSIONS,
    OFFICE_EXTENSIONS,
    PDF_EXTENSIONS,
    SPREADSHEET_EXTENSIONS,
    TEXT_EXTENSIONS,
    ParseResult,
    SkipFileError,
    categorize_extension,
)
from backend.providers.base import AIProvider


async def parse_file(
    file_path: Path,
    root_folder: Path,
    provider: AIProvider,
    cache_dir: Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> ParseResult:
    """Route a file by extension to the appropriate parser."""
    ext = file_path.suffix.lower()

    if ext in PDF_EXTENSIONS:
        img_cache = cache_dir or (root_folder / ".folderbrain_cache" / "extracted_images")
        return await parse_pdf(file_path, img_cache, provider, progress_cb=progress_cb)
    if ext in IMAGE_EXTENSIONS:
        return await parse_image(file_path, root_folder, provider)
    if ext in OFFICE_EXTENSIONS:
        return await parse_office(file_path)
    if ext in SPREADSHEET_EXTENSIONS:
        return await parse_tabular(file_path)
    if ext in CODE_EXTENSIONS or ext in TEXT_EXTENSIONS:
        return await parse_text_or_code(file_path)
    if ext in MEDIA_EXTENSIONS:
        return await parse_media(file_path)

    cat = categorize_extension(ext)
    raise SkipFileError(f"Unsupported file type '{ext or 'no-extension'}' ({cat}).")
