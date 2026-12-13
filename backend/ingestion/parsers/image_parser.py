"""Image & photo parser combining local RapidOCR with the configured Vision LLM."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from backend.ingestion.ocr import run_local_ocr_sync
from backend.ingestion.types import ParseResult, ParsedSection
from backend.providers.base import AIProvider

logger = logging.getLogger(__name__)

IMAGE_RETRIEVAL_PROMPT = (
    "You are indexing a local image/photo into a searchable knowledge base. "
    "Provide a comprehensive, retrieval-focused description:\n"
    "1. **Summary & Context**: What is shown (document screenshot, chart, photo, diagram, receipt, whiteboard, etc.) and key subjects/people/places.\n"
    "2. **All Visible Text (OCR)**: Transcribe ALL readable text, headings, labels, numbers, dates, prices, and annotations verbatim.\n"
    "3. **Charts, Tables & Objects**: Describe data trends, axis labels, values, objects, and relationships."
)


async def parse_image(
    file_path: Path,
    root_folder: Path,
    provider: AIProvider,
) -> ParseResult:
    """Extract OCR via RapidOCR and rich scene/chart description via Vision LLM."""
    del root_folder
    ocr_text = await asyncio.to_thread(run_local_ocr_sync, file_path)

    vision_text = ""
    vision_err: Exception | None = None
    try:
        vision_text = await provider.caption_image(
            file_path,
            IMAGE_RETRIEVAL_PROMPT,
            context_hint=f"Filename: {file_path.name}",
        )
    except Exception as exc:
        vision_err = exc
        logger.warning("Vision captioning unavailable for %s: %s", file_path.name, exc)

    parts: list[str] = []
    if vision_text:
        parts.append(vision_text)
    if ocr_text:
        parts.append(f"### Extracted OCR Text\n{ocr_text}")

    combined = "\n\n".join(parts).strip()
    if not combined:
        if vision_err:
            raise vision_err
        combined = f"Image file {file_path.name} (no text detected)."

    return ParseResult(
        sections=[
            ParsedSection(
                text=combined,
                location="Image",
                image_path=str(file_path),
                metadata={"filename": file_path.name, "ocr": bool(ocr_text)},
            )
        ]
    )
