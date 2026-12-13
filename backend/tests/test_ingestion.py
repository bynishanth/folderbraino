"""Tests for universal file ingestion, structure-aware chunking, and incremental sync."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw

from backend.config import Settings
from backend.ingestion.chunker import chunk_sections
from backend.ingestion.types import ParsedSection
from backend.models.schemas import ProviderHealth
from backend.providers.base import AIProvider
from backend.storage.qdrant_store import QdrantStore
from backend.storage.sqlite_store import SQLiteStore
from backend.sync.worker import IndexingEngine


class MockProvider(AIProvider):
    """Deterministic local mock AIProvider for fast offline ingestion/sync tests."""

    mode = "ollama"
    embed_model = "mock-embed"
    chat_model = "mock-chat"
    vision_model = "mock-vision"

    def __init__(self) -> None:
        self.captioned_images: list[str] = []

    @staticmethod
    def _vec_for_text(text: str, dim: int = 16) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
        # Boost keyword dimensions for semantic similarity checks
        low = text.lower()
        if "revenue" in low or "q4" in low or "sales" in low:
            vals[0] += 3.0
        if "architecture" in low or "diagram" in low or "gateway" in low:
            vals[1] += 3.0
        if "solar" in low or "battery" in low:
            vals[2] += 3.0
        norm = sum(v * v for v in vals) ** 0.5 or 1.0
        return [v / norm for v in vals]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vec_for_text(t) for t in texts]

    async def caption_image(
        self, image_path: Path, prompt: str, context_hint: str = ""
    ) -> str:
        del prompt
        self.captioned_images.append(image_path.name)
        return (
            f"Summary: Technical architecture diagram from {image_path.name}. "
            f"Visible Text (OCR): API Gateway -> Worker Pool -> Local Qdrant (768-dim). {context_hint}"
        )

    async def chat_stream(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        images: list[Path] | None = None,
    ) -> AsyncIterator[str]:
        del system_prompt, messages
        img_names = [p.name for p in (images or [])]
        yield f"Mock grounded answer. Attached images: {img_names}"

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(ok=True, provider_mode="ollama", details="mock ok")


def _create_sample_image(path: Path) -> None:
    img = Image.new("RGB", (400, 220), color=(24, 24, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 380, 200], outline=(99, 102, 241), width=3)
    draw.text((40, 60), "FolderBrain Architecture", fill=(255, 255, 255))
    draw.text((40, 100), "API Gateway -> Qdrant + FTS5", fill=(165, 180, 252))
    img.save(path, format="PNG")


def _create_sample_pdf(path: Path, embedded_img_path: Path) -> None:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (50, 60),
        "Q4 Financial & Operations Report\n\n"
        "Total Q4 revenue reached $4.2M with 99.4% uptime across all clusters.\n"
        "Battery storage capacity expanded to 120 MWh in North Hub.",
        fontsize=12,
    )
    page1.insert_image(pymupdf.Rect(50, 180, 350, 340), filename=str(embedded_img_path))
    doc.save(str(path))
    doc.close()


def test_chunker_preserves_tables_and_breadcrumbs() -> None:
    table_md = "\n".join(
        [
            "| Quarter | Revenue | Margin |",
            "| --- | --- | --- |",
            "| Q1 | $3.1M | 22% |",
            "| Q2 | $3.5M | 24% |",
            "| Q3 | $3.8M | 25% |",
            "| Q4 | $4.2M | 27% |",
        ]
    )
    sections = [
        ParsedSection(text=f"Intro paragraph.\n\n{table_md}", location="Page 1")
    ]
    chunks = chunk_sections(
        sections,
        file_path="C:/docs/report.pdf",
        rel_path="docs/report.pdf",
        file_type=".pdf",
        file_category="pdf",
        target_tokens=600,
        overlap_tokens=80,
    )
    assert len(chunks) == 1
    assert chunks[0].content.startswith("[File: docs/report.pdf | Location: Page 1]")
    assert "| Q4 | $4.2M | 27% |" in chunks[0].content


@pytest.mark.asyncio
async def test_universal_ingestion_and_incremental_sync(tmp_path: Path) -> None:
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    data_dir = tmp_path / "data"

    img_path = target_dir / "diagram.png"
    _create_sample_image(img_path)

    pdf_path = target_dir / "report.pdf"
    _create_sample_pdf(pdf_path, img_path)

    csv_path = target_dir / "metrics.csv"
    csv_path.write_text(
        "region,quarter,revenue_usd\nNorth,Q4,4200000\nSouth,Q4,3100000\n",
        encoding="utf-8",
    )

    md_path = target_dir / "notes.md"
    md_path.write_text(
        "# Solar Project Notes\n\nSolar battery efficiency improved by 14%.\n",
        encoding="utf-8",
    )

    py_path = target_dir / "calc.py"
    py_path.write_text(
        "def compute_margin(rev: float, cost: float) -> float:\n    return (rev - cost) / rev\n",
        encoding="utf-8",
    )

    bin_path = target_dir / "archive.bin"
    bin_path.write_bytes(b"\x00\x01\x02\xff")

    # Ignored hidden file and node_modules
    (target_dir / ".secret.txt").write_text("should be ignored", encoding="utf-8")
    nm = target_dir / "node_modules"
    nm.mkdir()
    (nm / "pkg.js").write_text("console.log('ignore');", encoding="utf-8")

    settings = Settings(data_dir=data_dir, enable_reranker=False)
    sqlite = SQLiteStore(settings.sqlite_path)
    qdrant = QdrantStore(settings.qdrant_path)
    provider = MockProvider()
    engine = IndexingEngine(sqlite, qdrant, lambda: settings, lambda: provider)
    await engine.start()

    try:
        await engine.scan_folder(str(target_dir))
        await engine.wait_until_idle()

        files = {f.rel_path: f for f in sqlite.list_files()}
        assert ".secret.txt" not in files
        assert "node_modules/pkg.js" not in files
        assert files["archive.bin"].status == "skipped"
        assert files["report.pdf"].status == "indexed"
        assert files["diagram.png"].status == "indexed"
        assert files["metrics.csv"].status == "indexed"
        assert files["notes.md"].status == "indexed"
        assert files["calc.py"].status == "indexed"

        # Extracted PDF image should exist inside FolderBrain's own data_dir (never polluting target_dir)
        cache_dir = data_dir / "extracted_images"
        assert cache_dir.exists()
        assert not (target_dir / ".folderbrain_cache").exists()
        extracted_imgs = list(cache_dir.glob("*"))
        assert len(extracted_imgs) >= 1

        # Second scan without changes should skip unchanged files (no new vision calls)
        prev_captions = len(provider.captioned_images)
        await engine.scan_folder(str(target_dir))
        await engine.wait_until_idle()
        assert len(provider.captioned_images) == prev_captions

        # Edit markdown file -> re-indexes cleanly
        md_path.write_text(
            "# Solar Project Notes\n\nSolar battery efficiency improved by 19% after firmware update.\n",
            encoding="utf-8",
        )
        await engine.scan_folder(str(target_dir))
        await engine.wait_until_idle()
        bm25_hits = sqlite.search_bm25("firmware", top_k=5)
        assert len(bm25_hits) == 1
        assert "19%" in bm25_hits[0].content

        # Delete PDF -> purges manifest, chunks, FTS, and cached extracted images
        pdf_path.unlink()
        await engine.scan_folder(str(target_dir))
        await engine.wait_until_idle()
        files_after = {f.rel_path: f for f in sqlite.list_files()}
        assert "report.pdf" not in files_after
        assert list(cache_dir.glob("*")) == []
    finally:
        await engine.stop()
        qdrant.close()
        sqlite.close()


@pytest.mark.asyncio
async def test_office_xlsx_html_and_media_parsers(tmp_path: Path) -> None:
    import pandas as pd
    from docx import Document
    from pptx import Presentation

    from backend.ingestion.registry import parse_file
    from backend.ingestion.types import SkipFileError

    provider = MockProvider()

    # DOCX
    docx_path = tmp_path / "memo.docx"
    doc = Document()
    doc.add_heading("Project Alpha", level=1)
    doc.add_paragraph("Alpha target launch is Q1.")
    doc.save(str(docx_path))
    docx_res = await parse_file(docx_path, tmp_path, provider)
    assert any("Alpha target launch is Q1" in s.text for s in docx_res.sections)

    # PPTX
    pptx_path = tmp_path / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Roadmap"
    slide.placeholders[1].text = "Phase 1: Local RAG"
    prs.save(str(pptx_path))
    pptx_res = await parse_file(pptx_path, tmp_path, provider)
    assert any("Slide 1" in s.location and "Local RAG" in s.text for s in pptx_res.sections)

    # XLSX
    xlsx_path = tmp_path / "budget.xlsx"
    pd.DataFrame({"dept": ["Eng", "Ops"], "spend": [120000, 80000]}).to_excel(
        xlsx_path, index=False
    )
    xlsx_res = await parse_file(xlsx_path, tmp_path, provider)
    assert any("Schema Overview" in s.location for s in xlsx_res.sections)
    assert any("120000" in s.text for s in xlsx_res.sections)

    # HTML
    html_path = tmp_path / "page.html"
    html_path.write_text("<html><body><h1>Title</h1><p>Hello world</p></body></html>", encoding="utf-8")
    html_res = await parse_file(html_path, tmp_path, provider)
    assert any("Hello world" in s.text for s in html_res.sections)

    # Media graceful degradation when faster-whisper/ffmpeg missing
    mp3_path = tmp_path / "clip.mp3"
    mp3_path.write_bytes(b"ID3dummy")
    with pytest.raises(SkipFileError):
        await parse_file(mp3_path, tmp_path, provider)
