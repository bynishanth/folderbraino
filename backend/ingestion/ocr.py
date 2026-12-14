"""Fast local CPU OCR: Windows native OCR (winocr, ~0.1s/page) with RapidOCR fallback."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

_OCR_INIT_LOCK = threading.Lock()
_OCR_RUN_LOCK = threading.Lock()
_OCR_ENGINE = None
_OCR_UNAVAILABLE = False


def _run_winocr_sync(image_path: Path) -> str | None:
    """Use Windows 10/11 built-in Media.Ocr (~0.1s/page) if available."""
    if os.name != "nt":
        return None
    try:
        import winocr
    except ImportError:
        return None

    try:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            # Downscale huge scans slightly while keeping crisp text
            w, h = rgb.size
            if max(w, h) > 1600:
                scale = 1600 / float(max(w, h))
                rgb = rgb.resize(
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    Image.Resampling.BILINEAR,
                )
            res = winocr.recognize_pil_sync(rgb, lang="en")
        raw = str((res or {}).get("text", "") or "").strip()
        if not raw:
            return ""
        lines = [
            ln.strip()
            for ln in raw.splitlines()
            if ln.strip() and "camscanner" not in ln.lower()
        ]
        return "\n".join(lines).strip()
    except Exception as exc:
        logger.debug("WinOCR fallback to RapidOCR on %s: %s", image_path.name, exc)
        return None


def _get_rapid_ocr():
    global _OCR_ENGINE, _OCR_UNAVAILABLE
    if _OCR_UNAVAILABLE:
        return None
    with _OCR_INIT_LOCK:
        if _OCR_ENGINE is None and not _OCR_UNAVAILABLE:
            try:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_ENGINE = RapidOCR(use_cls=False)
            except Exception as exc:
                logger.warning("RapidOCR unavailable: %s", exc)
                _OCR_UNAVAILABLE = True
                return None
        return _OCR_ENGINE


def run_local_ocr_sync(image_path: Path, max_dim: int = 1024) -> str:
    """Extract readable text lines from an image using WinOCR (primary) or RapidOCR (fallback)."""
    win_txt = _run_winocr_sync(image_path)
    if win_txt is not None:
        return win_txt

    engine = _get_rapid_ocr()
    if engine is None:
        return ""
    try:
        img_input: str | object = str(image_path)
        try:
            with Image.open(image_path) as im:
                w, h = im.size
                if max(w, h) > max_dim:
                    scale = max_dim / float(max(w, h))
                    resized = im.convert("RGB").resize(
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        Image.Resampling.BILINEAR,
                    )
                    import numpy as np

                    img_input = np.array(resized)
        except Exception:
            img_input = str(image_path)

        with _OCR_RUN_LOCK:
            result, _ = engine(img_input)

        if not result:
            return ""
        lines: list[str] = []
        for item in result:
            if len(item) >= 2 and isinstance(item[1], str):
                txt = item[1].strip()
                if txt and "camscanner" not in txt.lower():
                    lines.append(txt)
        return "\n".join(lines).strip()
    except Exception as exc:
        logger.debug("RapidOCR failed on %s: %s", image_path.name, exc)
        return ""
