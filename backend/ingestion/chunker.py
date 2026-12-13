"""Structure-aware chunker preserving Markdown tables and adding metadata breadcrumbs."""

from __future__ import annotations

import re
import uuid
from typing import Iterable

from backend.ingestion.types import ParsedSection
from backend.models.schemas import ChunkRecord
from backend.storage.sqlite_store import normalize_rel_path

_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _split_blocks_preserving_tables(text: str) -> list[tuple[str, bool]]:
    """Split text into (block_text, is_table) preserving Markdown tables as atomic blocks."""
    lines = text.splitlines()
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_table = False

    def flush() -> None:
        if buf:
            joined = "\n".join(buf).strip()
            if joined:
                blocks.append((joined, in_table))
            buf.clear()

    for line in lines:
        is_tbl_line = bool(_TABLE_LINE_RE.match(line))
        if is_tbl_line != in_table:
            flush()
            in_table = is_tbl_line
        if not line.strip() and not in_table:
            flush()
            continue
        buf.append(line)

    flush()
    return blocks


def _split_large_table(table_text: str, max_tokens: int) -> list[str]:
    """Split an oversized Markdown table at row boundaries, repeating the header."""
    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 2 or estimate_tokens(table_text) <= max_tokens:
        return [table_text]

    header = lines[:2] if len(lines) >= 2 and "---" in lines[1] else lines[:1]
    body = lines[len(header) :]
    header_tokens = estimate_tokens("\n".join(header))
    budget = max(120, max_tokens - header_tokens)

    chunks: list[str] = []
    current_rows: list[str] = []
    current_tokens = 0
    for row in body:
        rtok = estimate_tokens(row)
        if current_rows and current_tokens + rtok > budget:
            chunks.append("\n".join(header + current_rows))
            current_rows = [row]
            current_tokens = rtok
        else:
            current_rows.append(row)
            current_tokens += rtok
    if current_rows:
        chunks.append("\n".join(header + current_rows))
    return chunks


def _split_large_prose(text: str, target_tokens: int, overlap_tokens: int) -> list[str]:
    """Split large prose block on sentence/line boundaries with token overlap."""
    if estimate_tokens(text) <= target_tokens:
        return [text]

    target_chars = target_tokens * 4
    overlap_chars = overlap_tokens * 4
    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(length, start + target_chars)
        if end < length:
            # Prefer splitting on newline or sentence boundary near target
            split_pos = text.rfind("\n", start + target_chars // 2, end)
            if split_pos == -1:
                split_pos = text.rfind(". ", start + target_chars // 2, end)
                if split_pos != -1:
                    split_pos += 1
            if split_pos == -1:
                split_pos = text.rfind(" ", start + target_chars // 2, end)
            if split_pos > start:
                end = split_pos
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(start + 1, end - overlap_chars)
        start = next_start
    return chunks


def chunk_sections(
    sections: Iterable[ParsedSection],
    file_path: str,
    rel_path: str,
    file_type: str,
    file_category: str,
    target_tokens: int = 600,
    overlap_tokens: int = 80,
) -> list[ChunkRecord]:
    """Convert ParsedSections into breadcrumb-prefixed, structure-aware ChunkRecords."""
    norm_rel = normalize_rel_path(rel_path)
    records: list[ChunkRecord] = []
    chunk_idx = 0

    for section in sections:
        raw_text = section.text.strip()
        if not raw_text:
            continue

        breadcrumb = f"[File: {norm_rel} | Location: {section.location}]"
        bc_tokens = estimate_tokens(breadcrumb) + 4
        effective_target = max(160, target_tokens - bc_tokens)

        blocks = _split_blocks_preserving_tables(raw_text)
        section_pieces: list[str] = []
        current_buf: list[str] = []
        current_tokens = 0

        def flush_buf() -> None:
            nonlocal current_tokens
            if current_buf:
                joined = "\n\n".join(current_buf).strip()
                if joined:
                    section_pieces.append(joined)
                current_buf.clear()
                current_tokens = 0

        for block_text, is_table in blocks:
            btok = estimate_tokens(block_text)
            if is_table:
                if btok > effective_target:
                    flush_buf()
                    section_pieces.extend(_split_large_table(block_text, effective_target))
                elif current_tokens + btok > effective_target and current_buf:
                    flush_buf()
                    current_buf.append(block_text)
                    current_tokens = btok
                else:
                    current_buf.append(block_text)
                    current_tokens += btok
            else:
                if btok > effective_target:
                    flush_buf()
                    section_pieces.extend(
                        _split_large_prose(block_text, effective_target, overlap_tokens)
                    )
                elif current_tokens + btok > effective_target and current_buf:
                    flush_buf()
                    # Carry tail overlap from previous piece if it wasn't a table
                    if overlap_tokens > 0 and section_pieces:
                        tail = section_pieces[-1][-(overlap_tokens * 4) :].strip()
                        if tail and not _TABLE_LINE_RE.match(tail.splitlines()[-1]):
                            # Keep clean boundary at word/line
                            sp = tail.find(" ")
                            tail_clean = tail[sp + 1 :] if sp != -1 else tail
                            if tail_clean and estimate_tokens(tail_clean) + btok <= effective_target:
                                current_buf.append(tail_clean)
                                current_tokens = estimate_tokens(tail_clean)
                    current_buf.append(block_text)
                    current_tokens += btok
                else:
                    current_buf.append(block_text)
                    current_tokens += btok

        flush_buf()

        for piece in section_pieces:
            full_content = f"{breadcrumb}\n{piece}"
            chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_path}::{chunk_idx}"))
            records.append(
                ChunkRecord(
                    chunk_id=chunk_uuid,
                    file_path=file_path,
                    rel_path=norm_rel,
                    file_type=file_type.lower(),
                    file_category=file_category,
                    chunk_index=chunk_idx,
                    location=section.location,
                    breadcrumb=breadcrumb,
                    content=full_content,
                    image_path=section.image_path,
                    metadata=dict(section.metadata),
                )
            )
            chunk_idx += 1

    return records
