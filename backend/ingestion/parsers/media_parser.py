"""Optional Audio & Video parser using faster-whisper with [MM:SS] timestamps."""

from __future__ import annotations

import asyncio
import importlib.util
import shutil
from pathlib import Path

from backend.ingestion.types import ParseResult, ParsedSection, SkipFileError

_WHISPER_MODEL = None


def _format_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _transcribe_sync(file_path: Path) -> list[ParsedSection]:
    global _WHISPER_MODEL
    if importlib.util.find_spec("faster_whisper") is None:
        raise SkipFileError(
            "Audio/video transcription skipped: 'faster-whisper' is not installed."
        )
    if shutil.which("ffmpeg") is None:
        raise SkipFileError(
            "Audio/video transcription skipped: 'ffmpeg' was not found on PATH."
        )

    from faster_whisper import WhisperModel  # type: ignore

    if _WHISPER_MODEL is None:
        _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")

    segments, _info = _WHISPER_MODEL.transcribe(str(file_path), vad_filter=True)
    sections: list[ParsedSection] = []
    bucket: list[str] = []
    bucket_start: float | None = None
    bucket_end: float = 0.0

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if bucket_start is None:
            bucket_start = float(seg.start)
        bucket_end = float(seg.end)
        bucket.append(f"[{_format_mmss(seg.start)}] {text}")

        if bucket_end - bucket_start >= 45.0:
            sections.append(
                ParsedSection(
                    text="\n".join(bucket),
                    location=f"Timestamp {_format_mmss(bucket_start)} - {_format_mmss(bucket_end)}",
                    metadata={"start_sec": bucket_start, "end_sec": bucket_end},
                )
            )
            bucket = []
            bucket_start = None

    if bucket and bucket_start is not None:
        sections.append(
            ParsedSection(
                text="\n".join(bucket),
                location=f"Timestamp {_format_mmss(bucket_start)} - {_format_mmss(bucket_end)}",
                metadata={"start_sec": bucket_start, "end_sec": bucket_end},
            )
        )
    return sections


async def parse_media(file_path: Path) -> ParseResult:
    sections = await asyncio.to_thread(_transcribe_sync, file_path)
    return ParseResult(sections=sections)
