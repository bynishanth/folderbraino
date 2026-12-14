"""PDF parser using docling/pymupdf + fast local RapidOCR for scanned pages + Vision captioning."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from pathlib import Path

from backend.ingestion.ocr import run_local_ocr_sync
from backend.ingestion.types import ParseResult, ParsedSection
from backend.providers.base import AIProvider

logger = logging.getLogger(__name__)

IMAGE_CAPTION_PROMPT = (
    "You are indexing an embedded figure or scanned page from a PDF document for semantic retrieval. "
    "Describe any diagrams, charts, equations, tables, and visual relationships concisely."
)

_PUA_BULLETS_RE = re.compile(r"[\uf000-\uf8ff•●▪▫‣◦]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _clean_pdf_text(text: str) -> str:
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _PUA_BULLETS_RE.sub("- ", raw_line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        if "scanned by camscanner" in line.lower():
            continue
        line = re.sub(r"^(-\s*){2,}", "- ", line)
        cleaned_lines.append(line)
    out = "\n".join(cleaned_lines)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    return out.strip()


def _extract_pdf_text_and_images_sync(
    file_path: Path,
    cache_dir: Path,
) -> tuple[list[ParsedSection], list[tuple[int, Path, bool]]]:
    """Extract per-page text/tables and images needing OCR/Vision."""
    sections: list[ParsedSection] = []
    extracted_images: list[tuple[int, Path, bool]] = []

    docling_used = False
    try:
        from docling.document_converter import DocumentConverter  # type: ignore

        converter = DocumentConverter()
        conv_res = converter.convert(str(file_path))
        doc = conv_res.document
        num_pages = len(getattr(doc, "pages", {}) or {})
        if num_pages > 0:
            for page_no in sorted(doc.pages.keys()):
                md = _clean_pdf_text(doc.export_to_markdown(page_no=page_no))
                if md:
                    sections.append(
                        ParsedSection(
                            text=md,
                            location=f"Page {page_no}",
                            metadata={"page": page_no, "parser": "docling"},
                        )
                    )
        if not sections:
            full_md = _clean_pdf_text(doc.export_to_markdown())
            if full_md:
                sections.append(
                    ParsedSection(
                        text=full_md,
                        location="Document",
                        metadata={"parser": "docling"},
                    )
                )
        docling_used = bool(sections)
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("Docling failed on %s, falling back to PyMuPDF: %s", file_path.name, exc)

    try:
        import pymupdf

        doc = pymupdf.open(str(file_path))
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            seen_xrefs: set[int] = set()
            stem_safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", file_path.stem)[:40]

            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1
                raw_txt = _clean_pdf_text(page.get_text("text"))

                if not docling_used:
                    page_parts: list[str] = []
                    if raw_txt:
                        page_parts.append(raw_txt)
                    try:
                        if raw_txt and len(raw_txt) >= 20:
                            drawings = page.get_drawings()
                            if 6 <= len(drawings) <= 50:
                                line_cnt = sum(
                                    1
                                    for d in drawings
                                    if any(it[0] == "l" for it in d.get("items", ()))
                                )
                                if line_cnt >= 8:
                                    tables = page.find_tables(strategy="lines_strict")
                                    for t in tables.tables:
                                        rows = t.extract()
                                        if rows and len(rows) >= 1:
                                            header = [str(c or "").replace("\n", " ").strip() for c in rows[0]]
                                            md_lines = [
                                                "| " + " | ".join(header) + " |",
                                                "| " + " | ".join("---" for _ in header) + " |",
                                            ]
                                            for r in rows[1:]:
                                                cells = [str(c or "").replace("\n", " ").strip() for c in r]
                                                while len(cells) < len(header):
                                                    cells.append("")
                                                md_lines.append("| " + " | ".join(cells[: len(header)]) + " |")
                                            page_parts.append("\n".join(md_lines))
                    except Exception:
                        pass

                    combined = "\n\n".join(p for p in page_parts if p).strip()
                    if combined:
                        sections.append(
                            ParsedSection(
                                text=combined,
                                location=f"Page {page_num}",
                                metadata={"page": page_num, "parser": "pymupdf"},
                            )
                        )

                # Extract embedded raster images
                page_images_found = 0
                is_sparse_text_page = len(raw_txt) < 80
                for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                    xref = img_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    try:
                        base_img = doc.extract_image(xref)
                        width = int(base_img.get("width", 0))
                        height = int(base_img.get("height", 0))
                        if width < 96 or height < 96:
                            continue
                        if not is_sparse_text_page and (width < 220 or height < 180):
                            continue
                        ext = base_img.get("ext", "png")
                        out_name = f"{stem_safe}_p{page_num}_fig{img_idx}_{xref}.{ext}"
                        out_path = cache_dir / out_name
                        out_path.write_bytes(base_img["image"])
                        extracted_images.append((page_num, out_path, is_sparse_text_page))
                        page_images_found += 1
                    except Exception as exc:
                        logger.debug("Skipping PDF image xref %s: %s", xref, exc)

                if is_sparse_text_page and page_images_found == 0:
                    try:
                        pix = page.get_pixmap(dpi=120)
                        out_name = f"{stem_safe}_p{page_num}_render.png"
                        out_path = cache_dir / out_name
                        pix.save(str(out_path))
                        extracted_images.append((page_num, out_path, True))
                    except Exception as exc:
                        logger.debug("Page render failed for %s p%d: %s", file_path.name, page_num, exc)
        finally:
            doc.close()
    except Exception as exc:
        logger.warning("PyMuPDF failed on %s: %s", file_path.name, exc)

    if not sections and not extracted_images:
        try:
            from markitdown import MarkItDown

            md_conv = MarkItDown()
            res = md_conv.convert(str(file_path))
            txt = _clean_pdf_text(res.text_content or "")
            if txt:
                sections.append(
                    ParsedSection(
                        text=txt,
                        location="Document",
                        metadata={"parser": "markitdown"},
                    )
                )
        except Exception as exc:
            logger.warning("MarkItDown PDF fallback failed on %s: %s", file_path.name, exc)

    return sections, extracted_images


async def _is_vision_available(provider: AIProvider) -> bool:
    """Fast pre-check so we skip doomed Vision calls if Ollama vision model is not pulled."""
    try:
        health = await provider.health_check()
        if not health.ok:
            return False
        if provider.mode == "ollama":
            vis = provider.vision_model
            return any(
                m == vis or m.startswith(f"{vis}:") or f"{m}:latest" == vis
                for m in health.models_available
            )
        return True
    except Exception:
        return True


async def parse_pdf(
    file_path: Path,
    cache_dir: Path,
    provider: AIProvider,
    progress_cb: Callable[[str], None] | None = None,
) -> ParseResult:
    """Parse PDF text/tables, run RapidOCR on scanned pages, and optionally caption with Vision."""
    sections, extracted_images = await asyncio.to_thread(
        _extract_pdf_text_and_images_sync, file_path, cache_dir
    )

    vision_enabled = await _is_vision_available(provider)
    asset_paths: list[str] = []
    vision_disabled_reason: str | None = None if vision_enabled else "Vision model not installed"

    # Prioritize scanned pages first; only OCR/caption embedded figures on text-rich pages if Vision is enabled
    # or if we have relatively few images so text-rich PDFs index fast.
    scanned_count = sum(1 for _, _, is_sc in extracted_images if is_sc)
    process_list = [
        (pg, p, is_sc)
        for pg, p, is_sc in extracted_images
        if is_sc or vision_enabled or scanned_count == 0
    ]

    ocr_sem = asyncio.Semaphore(4)
    vision_sem = asyncio.Semaphore(2)
    vision_lock = asyncio.Lock()
    completed = 0
    total_imgs = len(process_list)

    async def _process_image(page_num: int, img_path: Path, is_scanned_page: bool) -> ParsedSection | None:
        nonlocal completed, vision_disabled_reason
        ocr_text = ""
        if is_scanned_page or not vision_enabled or total_imgs <= 20:
            async with ocr_sem:
                ocr_text = await asyncio.to_thread(run_local_ocr_sync, img_path)

        vision_caption = ""
        if vision_disabled_reason is None:
            async with vision_sem:
                if vision_disabled_reason is None:
                    try:
                        vision_caption = await provider.caption_image(
                            img_path,
                            IMAGE_CAPTION_PROMPT,
                            context_hint=f"Extracted from PDF '{file_path.name}' on Page {page_num}",
                        )
                    except Exception as exc:
                        err_str = str(exc)
                        lower_err = err_str.lower()
                        if "not found" in lower_err or "cannot connect" in lower_err or "missing" in lower_err:
                            async with vision_lock:
                                vision_disabled_reason = err_str
                        else:
                            logger.warning("Vision captioning failed for %s: %s", img_path.name, err_str)

        completed += 1
        if progress_cb and (completed == 1 or completed % 5 == 0 or completed == total_imgs):
            progress_cb(f"{file_path.name} (OCR {completed}/{total_imgs} · p.{page_num})")

        parts: list[str] = []
        if ocr_text:
            parts.append(ocr_text)
        if vision_caption:
            parts.append(f"**Visual Description:** {vision_caption}")

        combined = "\n\n".join(parts).strip()
        if not combined:
            return None

        loc = f"Page {page_num}" if is_scanned_page else f"Page {page_num} (Figure)"
        return ParsedSection(
            text=combined,
            location=loc,
            image_path=str(img_path),
            metadata={"page": page_num, "figure": img_path.name, "ocr": bool(ocr_text)},
        )

    asset_paths.extend(str(p) for _, p, _ in process_list)
    if process_list:
        results = await asyncio.gather(
            *(_process_image(pg, p, is_sc) for pg, p, is_sc in process_list)
        )
        sections.extend(sec for sec in results if sec is not None)

    if not sections:
        raise RuntimeError(
            f"No extractable text or OCR content found in '{file_path.name}'."
        )

    return ParseResult(sections=sections, extracted_assets=asset_paths)
