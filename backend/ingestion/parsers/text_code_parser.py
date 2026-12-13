"""Native text, Markdown, HTML, and code parser with structure-aware splitting."""

from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path

from bs4 import BeautifulSoup

from backend.ingestion.types import CODE_EXTENSIONS, ParseResult, ParsedSection

_MD_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_CODE_BOUNDARY_RE = re.compile(
    r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|const|def|public|private|protected|CREATE|SELECT|WITH)\b"
)


def _parse_markdown(text: str) -> list[ParsedSection]:
    sections: list[ParsedSection] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    current_loc = "Document Top"

    def flush() -> None:
        content = "\n".join(buf).strip()
        if content:
            sections.append(ParsedSection(text=content, location=current_loc))
        buf.clear()

    in_code_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
        if not in_code_fence:
            m = _MD_HEADER_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                heading_stack.append((level, title))
                current_loc = " > ".join(t for _, t in heading_stack)
                buf.append(line)
                continue
        buf.append(line)

    flush()
    return sections


def _parse_html(text: str) -> list[ParsedSection]:
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else "HTML Document"
    sections: list[ParsedSection] = []
    current_loc = title
    buf: list[str] = []

    def flush() -> None:
        joined = "\n\n".join(buf).strip()
        if joined:
            sections.append(ParsedSection(text=joined, location=current_loc))
        buf.clear()

    body = soup.body or soup
    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "table"], recursive=True):
        if el.name in {"h1", "h2", "h3", "h4"}:
            flush()
            current_loc = el.get_text(" ", strip=True) or current_loc
            level = int(el.name[1])
            buf.append(f"{'#' * level} {current_loc}")
        elif el.name == "table":
            rows_md: list[str] = []
            for r_idx, tr in enumerate(el.find_all("tr")):
                cells = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
                if cells:
                    rows_md.append("| " + " | ".join(cells) + " |")
                    if r_idx == 0:
                        rows_md.append("| " + " | ".join("---" for _ in cells) + " |")
            if rows_md:
                buf.append("\n".join(rows_md))
        elif el.name == "pre":
            code = el.get_text()
            if code.strip():
                buf.append(f"```\n{code.strip()}\n```")
        else:
            txt = el.get_text(" ", strip=True)
            if txt:
                buf.append(f"- {txt}" if el.name == "li" else txt)

    flush()
    if not sections:
        plain = soup.get_text("\n", strip=True)
        if plain:
            sections.append(ParsedSection(text=plain, location=title))
    return sections


def _parse_python_ast(text: str) -> list[ParsedSection]:
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _parse_generic_code(text, "python")

    sections: list[ParsedSection] = []
    covered_ranges: list[tuple[int, int]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            end = getattr(node, "end_lineno", start) or start
            covered_ranges.append((start, end))
            snippet = "\n".join(lines[start - 1 : end])
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            sections.append(
                ParsedSection(
                    text=f"```python\n{snippet}\n```",
                    location=f"Lines {start}-{end} ({kind} {node.name})",
                    metadata={"symbol": node.name, "start_line": start, "end_line": end},
                )
            )

    # Capture top-level imports / constants
    top_lines: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if not any(s <= idx <= e for s, e in covered_ranges):
            top_lines.append(line)
    top_text = "\n".join(top_lines).strip()
    if top_text:
        sections.insert(
            0,
            ParsedSection(
                text=f"```python\n{top_text}\n```",
                location="Module Top-Level / Imports",
            ),
        )
    return sections


def _parse_generic_code(text: str, lang: str) -> list[ParsedSection]:
    lines = text.splitlines()
    sections: list[ParsedSection] = []
    buf: list[str] = []
    block_start = 1
    current_label = "Top-Level"

    def flush(end_line: int) -> None:
        snippet = "\n".join(buf).strip()
        if snippet:
            sections.append(
                ParsedSection(
                    text=f"```{lang}\n{snippet}\n```",
                    location=f"Lines {block_start}-{end_line} ({current_label})",
                )
            )
        buf.clear()

    for idx, line in enumerate(lines, start=1):
        if buf and _CODE_BOUNDARY_RE.match(line) and len(buf) >= 12:
            flush(idx - 1)
            block_start = idx
            current_label = line.strip()[:50]
        buf.append(line)

    flush(len(lines))
    return sections


def _parse_text_or_code_sync(file_path: Path) -> list[ParsedSection]:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return []

    ext = file_path.suffix.lower()
    if ext == ".md":
        return _parse_markdown(text)
    if ext in {".html", ".htm"}:
        return _parse_html(text)
    if ext == ".py":
        return _parse_python_ast(text)
    if ext in CODE_EXTENSIONS:
        return _parse_generic_code(text, ext.lstrip("."))
    return [ParsedSection(text=text.strip(), location="Text Document")]


async def parse_text_or_code(file_path: Path) -> ParseResult:
    sections = await asyncio.to_thread(_parse_text_or_code_sync, file_path)
    return ParseResult(sections=sections)
