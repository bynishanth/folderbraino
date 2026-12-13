"""Spreadsheets & structured data parser (.xlsx, .csv, .tsv, .json)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pandas as pd

from backend.ingestion.types import ParseResult, ParsedSection


def _df_to_sections(df: pd.DataFrame, label: str, rows_per_group: int = 30) -> list[ParsedSection]:
    sections: list[ParsedSection] = []
    total_rows, total_cols = df.shape

    # 1. Dataset schema overview chunk
    col_lines: list[str] = []
    for col in df.columns:
        series = df[col]
        nulls = int(series.isna().sum())
        non_null = series.dropna()
        samples = [str(v)[:60] for v in non_null.head(3).tolist()]
        extra = ""
        if pd.api.types.is_numeric_dtype(series) and not non_null.empty:
            extra = f" | min={non_null.min()}, max={non_null.max()}, mean={non_null.mean():.2f}"
        col_lines.append(
            f"- `{col}` ({series.dtype}, nulls={nulls}{extra}): examples={samples}"
        )

    schema_md = (
        f"### Dataset Schema Overview ({label})\n"
        f"- **Rows**: {total_rows}\n"
        f"- **Columns**: {total_cols} ({', '.join(str(c) for c in df.columns)})\n\n"
        + "\n".join(col_lines)
    )
    sections.append(
        ParsedSection(
            text=schema_md,
            location=f"{label} | Schema Overview",
            metadata={"sheet": label, "rows": total_rows, "cols": total_cols},
        )
    )

    if total_rows == 0:
        return sections

    # 2. Readable row-group Markdown chunks
    headers = [str(c).replace("|", "\\|").replace("\n", " ") for c in df.columns]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"

    for start in range(0, total_rows, rows_per_group):
        end = min(total_rows, start + rows_per_group)
        subset = df.iloc[start:end]
        lines = [header_line, sep_line]
        for _, row in subset.iterrows():
            vals = [
                ("" if pd.isna(v) else str(v)).replace("|", "\\|").replace("\n", " ")[:180]
                for v in row.tolist()
            ]
            lines.append("| " + " | ".join(vals) + " |")
        sections.append(
            ParsedSection(
                text="\n".join(lines),
                location=f"{label} | Rows {start + 1}-{end}",
                metadata={"sheet": label, "row_start": start + 1, "row_end": end},
            )
        )

    return sections


def _parse_tabular_sync(file_path: Path) -> list[ParsedSection]:
    ext = file_path.suffix.lower()
    if ext == ".xlsx":
        sheets: dict[str, pd.DataFrame] = pd.read_excel(
            file_path, sheet_name=None, engine="openpyxl"
        )
        sections: list[ParsedSection] = []
        for sheet_name, df in sheets.items():
            sections.extend(_df_to_sections(df, f"Sheet: {sheet_name}"))
        return sections

    if ext in {".csv", ".tsv"}:
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(file_path, sep=sep)
        return _df_to_sections(df, file_path.name)

    if ext == ".json":
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        data: Any = json.loads(raw_text)
        if isinstance(data, list) and data and all(isinstance(x, dict) for x in data[:20]):
            df = pd.json_normalize(data)
            return _df_to_sections(df, file_path.name)
        if isinstance(data, dict):
            sections = []
            overview_keys = list(data.keys())
            sections.append(
                ParsedSection(
                    text=f"### JSON Schema Overview ({file_path.name})\nTop-level keys: {', '.join(map(str, overview_keys))}",
                    location="JSON Overview",
                )
            )
            for k, v in data.items():
                pretty = json.dumps({k: v}, indent=2, ensure_ascii=False)
                sections.append(
                    ParsedSection(
                        text=f"```json\n{pretty}\n```",
                        location=f"Key: {k}",
                    )
                )
            return sections
        return [
            ParsedSection(
                text=f"```json\n{json.dumps(data, indent=2, ensure_ascii=False)}\n```",
                location="JSON Document",
            )
        ]

    return []


async def parse_tabular(file_path: Path) -> ParseResult:
    sections = await asyncio.to_thread(_parse_tabular_sync, file_path)
    return ParseResult(sections=sections)
