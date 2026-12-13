"""Office document parser (.docx, .pptx) preserving section and slide metadata."""

from __future__ import annotations

import asyncio
from pathlib import Path

from backend.ingestion.types import ParseResult, ParsedSection


def _parse_docx_sync(file_path: Path) -> list[ParsedSection]:
    # Try python-docx first for clean heading & table preservation
    try:
        from docx import Document

        doc = Document(str(file_path))
        sections: list[ParsedSection] = []
        current_heading = "Introduction"
        buf: list[str] = []

        def flush() -> None:
            if buf:
                joined = "\n\n".join(buf).strip()
                if joined:
                    sections.append(
                        ParsedSection(
                            text=joined,
                            location=f"Section: {current_heading}",
                            metadata={"section": current_heading},
                        )
                    )
                buf.clear()

        # Iterate body elements in document order (paragraphs + tables)
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                txt = para.text.strip()
                if not txt:
                    continue
                style_name = (para.style.name if para.style else "") or ""
                if style_name.startswith("Heading"):
                    flush()
                    current_heading = txt
                    level = style_name.replace("Heading", "").strip()
                    hashes = "#" * min(6, int(level) if level.isdigit() else 2)
                    buf.append(f"{hashes} {txt}")
                else:
                    buf.append(txt)
            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows_md: list[str] = []
                for r_idx, row in enumerate(table.rows):
                    cells = [c.text.replace("\n", " ").strip() for c in row.cells]
                    rows_md.append("| " + " | ".join(cells) + " |")
                    if r_idx == 0:
                        rows_md.append("| " + " | ".join("---" for _ in cells) + " |")
                if rows_md:
                    buf.append("\n".join(rows_md))

        flush()
        if sections:
            return sections
    except Exception:
        pass

    # Fallback to Docling or MarkItDown
    return _fallback_office_sync(file_path)


def _parse_pptx_sync(file_path: Path) -> list[ParsedSection]:
    try:
        from pptx import Presentation

        prs = Presentation(str(file_path))
        sections: list[ParsedSection] = []
        for idx, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            title_text = ""
            if slide.shapes.title and slide.shapes.title.text:
                title_text = slide.shapes.title.text.strip()
                parts.append(f"## Slide {idx}: {title_text}")

            for shape in slide.shapes:
                if shape.has_text_frame:
                    txt = shape.text_frame.text.strip()
                    if txt and txt != title_text:
                        parts.append(txt)
                if shape.has_table:
                    tbl = shape.table
                    rows_md: list[str] = []
                    for r_idx, row in enumerate(tbl.rows):
                        cells = [c.text.replace("\n", " ").strip() for c in row.cells]
                        rows_md.append("| " + " | ".join(cells) + " |")
                        if r_idx == 0:
                            rows_md.append("| " + " | ".join("---" for _ in cells) + " |")
                    if rows_md:
                        parts.append("\n".join(rows_md))

            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append(f"**Speaker Notes:** {notes}")

            combined = "\n\n".join(p for p in parts if p).strip()
            if combined:
                loc = f"Slide {idx}" + (f" ({title_text})" if title_text else "")
                sections.append(
                    ParsedSection(
                        text=combined,
                        location=loc,
                        metadata={"slide": idx, "title": title_text},
                    )
                )
        if sections:
            return sections
    except Exception:
        pass

    return _fallback_office_sync(file_path)


def _fallback_office_sync(file_path: Path) -> list[ParsedSection]:
    try:
        from docling.document_converter import DocumentConverter  # type: ignore

        res = DocumentConverter().convert(str(file_path))
        md = res.document.export_to_markdown().strip()
        if md:
            return [ParsedSection(text=md, location="Document", metadata={"parser": "docling"})]
    except Exception:
        pass

    from markitdown import MarkItDown

    res = MarkItDown().convert(str(file_path))
    txt = (res.text_content or "").strip()
    if txt:
        return [ParsedSection(text=txt, location="Document", metadata={"parser": "markitdown"})]
    return []


async def parse_office(file_path: Path) -> ParseResult:
    ext = file_path.suffix.lower()
    if ext == ".pptx":
        sections = await asyncio.to_thread(_parse_pptx_sync, file_path)
    else:
        sections = await asyncio.to_thread(_parse_docx_sync, file_path)
    return ParseResult(sections=sections)
