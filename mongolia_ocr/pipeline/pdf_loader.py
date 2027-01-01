"""PDF-to-image rendering utility backed by pypdfium2 (zero external Poppler dependency)."""

from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


def _render_pdf_doc(
    pdf: pdfium.PdfDocument,
    *,
    dpi: int = 220,
    start_page: int = 1,
    max_pages: int | None = None,
) -> list[Image.Image]:
    total = len(pdf)
    first_idx = max(0, start_page - 1)
    last_idx = total if max_pages is None else min(total, first_idx + max_pages)
    scale = dpi / 72.0

    images: list[Image.Image] = []
    for idx in range(first_idx, last_idx):
        page = pdf[idx]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil().convert("RGB")
        images.append(pil_img)
    return images


def pdf_path_to_images(
    pdf_path: str | Path,
    *,
    dpi: int = 220,
    start_page: int = 1,
    max_pages: int | None = None,
) -> list[Image.Image]:
    """Render pages of a PDF file into high-resolution RGB PIL Images."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        return _render_pdf_doc(pdf, dpi=dpi, start_page=start_page, max_pages=max_pages)
    finally:
        pdf.close()


def pdf_bytes_to_images(
    pdf_bytes: bytes,
    *,
    dpi: int = 220,
    start_page: int = 1,
    max_pages: int | None = None,
) -> list[Image.Image]:
    """Render pages from in-memory PDF bytes (for FastAPI uploads)."""
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        return _render_pdf_doc(pdf, dpi=dpi, start_page=start_page, max_pages=max_pages)
    finally:
        pdf.close()
