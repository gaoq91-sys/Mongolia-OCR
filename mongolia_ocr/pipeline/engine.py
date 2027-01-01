"""End-to-end full-page Traditional Mongolian OCR engine (Image/PDF -> Strict Unicode)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from mongolia_ocr.data.dataset import preprocess_strip_image
from mongolia_ocr.models import DecodeMode, HybridOCRConfig, MongolianHybridOCR, OnnxMongolianOCR
from mongolia_ocr.postprocess import MongolianPostProcessor, PostProcessedLine, WordFlag
from mongolia_ocr.synth.renderer import rotate_vertical_to_horizontal_strip
from mongolia_ocr.unicode_utils import NNBSP, MongolianCharset, restore_wrapped_column_suffix_nnbsp


def suppress_crop_bleed_through(
    crop: Image.Image,
    *,
    min_contrast: float = 48.0,
    core_ratio: float = 0.36,
    suppress_ratio: float = 0.28,
) -> Image.Image:
    """Softly suppress reverse-side bleed-through ghost strokes while preserving real ink edges.

    Why: Scanned old Mongolian books often have mirrored reverse-side print bleed-through
    (10-30% of foreground ink contrast) crossing inter-word whitespace and column margins.
    Hard binarization destroys anti-aliased stroke edges and thin Mongolian hairlines, whereas
    core-ink-protected soft suppression keeps every pixel within 1-3px of genuine dark ink
    100% intact while smoothly blending detached low-contrast ghost strokes back to paper color.
    """
    arr = np.asarray(crop.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    if w < 6 or h < 12:
        return crop

    # Perceptual luminance handles yellowed paper + sepia bleed-through more cleanly than RGB mean
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    global_bg = float(np.percentile(gray, 90))
    global_ink = float(np.percentile(gray, 2))
    contrast = global_bg - global_ink
    if contrast < min_contrast:
        return crop

    # Smooth vertical paper-brightness curve (robust to uneven book-spine shading)
    row_p90 = np.percentile(gray, 90, axis=1).astype(np.float32)
    row_p90 = np.clip(row_p90, global_bg - contrast * 0.25, 255.0)
    k_len = max(15, min(h // 2, 101)) | 1
    pad_k = k_len // 2
    row_padded = np.pad(row_p90, (pad_k, pad_k), mode="edge")
    kernel_1d = np.ones(k_len, dtype=np.float32) / float(k_len)
    local_bg = np.convolve(row_padded, kernel_1d, mode="valid")[:, None]

    darkness = np.clip(local_bg - gray, 0.0, 255.0)
    core_thresh = max(30.0, contrast * core_ratio)
    core_mask = (darkness >= core_thresh).astype(np.uint8)
    if int(core_mask.sum()) < 16:
        return crop

    # Protect a 1-3px halo around genuine dark ink so anti-aliased edges & hairlines stay untouched
    radius = max(1, min(3, round(w / 18.0)))
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    near_ink = cv2.dilate(core_mask, dil_k)
    protect = cv2.GaussianBlur(near_ink.astype(np.float32), (0, 0), sigmaX=1.0)

    suppress_cut = max(20.0, contrast * suppress_ratio)
    ink_keep = np.clip(
        (darkness - suppress_cut) / max(1.0, core_thresh - suppress_cut),
        0.0,
        1.0,
    )
    keep = np.maximum(protect, ink_keep)

    bg_mask = gray >= global_bg
    if bg_mask.any():
        paper_rgb = np.array(
            [float(np.median(arr[:, :, c][bg_mask])) for c in range(3)],
            dtype=np.float32,
        )
    else:
        paper_rgb = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    cleaned = arr * keep[:, :, None] + paper_rgb[None, None, :] * (1.0 - keep[:, :, None])
    return Image.fromarray(np.clip(cleaned, 0.0, 255.0).astype(np.uint8), mode="RGB")


def pad_vertical_crop_to_training_margin(
    crop: Image.Image,
    *,
    target_ink_ratio: float = 0.52,
    min_trigger_ratio: float = 0.62,
) -> Image.Image:
    """Pad a tight detected vertical column crop with its own median paper color.

    Why this is critical for real scanned books:
    The recognizer is trained on vertical strips where Mongolian ink occupies ~50-55% of
    the 48px strip height (leaving ~22-25% clean paper margin on top and bottom after 90 deg
    CCW rotation). Tight bounding boxes from a page detector (ink filling 75-92% of width)
    stretch characters 1.7-2.0x taller and wider than the CNN ever saw during training!
    Padding isolated crops with their own background color matches the exact training margin
    scale-invariantly across all DPIs without bleeding into neighboring columns.
    """
    arr = np.asarray(crop.convert("RGB"))
    h, w = arr.shape[:2]
    if w < 6 or h < 12:
        return crop

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    bg_thresh = float(np.percentile(gray, 92))
    min_val = float(np.percentile(gray, 2))
    if (bg_thresh - min_val) < 12.0:
        return crop

    bg_mask = gray >= bg_thresh
    bg_rgb = (
        tuple(int(np.median(arr[:, :, c][bg_mask])) for c in range(3))
        if bg_mask.any()
        else (255, 255, 255)
    )
    # Use a stricter foreground threshold (36% of ink drop) so faint bleed-through near
    # column edges cannot widen ink_x0..ink_x1 and distort vertical-to-horizontal scaling.
    ink_thresh = bg_thresh - max(28.0, (bg_thresh - min_val) * 0.36)
    ink_mask = gray < ink_thresh
    col_ink = ink_mask.sum(axis=0)
    xs = np.where(col_ink > 0)[0]
    if len(xs) < 2:
        return crop

    ink_x0, ink_x1 = int(xs[0]), int(xs[-1]) + 1
    ink_w = max(6, ink_x1 - ink_x0)
    if (ink_w / float(w)) <= min_trigger_ratio:
        return crop

    # Also trim faint non-ink shadow/border padding at the very top/bottom of the crop
    row_ink = ink_mask[:, ink_x0:ink_x1].sum(axis=1)
    ys = np.where(row_ink > 0)[0]
    ink_y0 = int(ys[0]) if len(ys) >= 2 else 0
    ink_y1 = int(ys[-1]) + 1 if len(ys) >= 2 else h

    tight = crop.crop((ink_x0, ink_y0, ink_x1, ink_y1))
    desired_w = max(ink_w + 4, round(ink_w / target_ink_ratio))
    pad_lr = max(2, (desired_w - ink_w) // 2)
    pad_tb = max(4, round(ink_w * 0.28))
    return ImageOps.expand(tight, border=(pad_lr, pad_tb, pad_lr, pad_tb), fill=bg_rgb)


def split_long_vertical_crop(
    crop: Image.Image,
    *,
    target_height: int = 48,
    max_chunk_strip_width: int = 640,
    min_chunk_strip_width: int = 260,
    pad_y: int = 6,
) -> list[Image.Image]:
    """Split an extra-long vertical Mongolian column at clean inter-word whitespace gaps.

    Why: When a model is trained on ~68-char lines (~650px strip width) and encounters a
    120-char full-height novel column (~1300px strip width), splitting at the widest
    inter-word whitespace valleys keeps every chunk inside the Decoder's highest-accuracy
    length regime without ever slicing through a word or NNBSP suffix!
    """
    w_v, h_v = crop.size
    if w_v <= 0 or h_v <= 0:
        return [crop]
    est_strip_w = h_v * (target_height / float(w_v))
    if est_strip_w <= max_chunk_strip_width:
        return [crop]

    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    # Estimate paper background per crop (85th percentile handles yellowed/shaded scans cleanly)
    bg_level = float(np.percentile(gray, 85))
    ink_row = np.maximum(0.0, bg_level - gray).mean(axis=1)  # (h_v,)
    peak = float(np.max(ink_row))
    if peak < 4.0:
        return [crop]

    # Identify clean whitespace valleys (rows with near-zero ink)
    is_space = ink_row < max(1.5, peak * 0.08)
    gaps: list[tuple[int, int, int]] = []  # (center_y, gap_len, start_y)
    g_start: int | None = None
    for y, sp in enumerate(is_space):
        if sp and g_start is None:
            g_start = y
        elif (not sp) and g_start is not None:
            g_len = y - g_start
            if g_len >= 3:
                gaps.append(((g_start + y) // 2, g_len, g_start))
            g_start = None

    px_per_strip_px = w_v / float(target_height)
    max_chunk_h = max(60, round(max_chunk_strip_width * px_per_strip_px))
    min_chunk_h = max(30, round(min_chunk_strip_width * px_per_strip_px))

    chunks: list[Image.Image] = []
    cur_y = 0
    while (h_v - cur_y) > max_chunk_h:
        lo = cur_y + min_chunk_h
        hi = min(h_v - min_chunk_h // 2, cur_y + max_chunk_h)
        candidates = [g for g in gaps if lo <= g[0] <= hi]
        if candidates:
            # Prefer the widest inter-word space (avoids cutting at narrow NNBSP gaps!)
            # with a slight bias toward later positions to minimize total chunk count.
            best_center = max(candidates, key=lambda g: (g[1], g[0]))[0]
        else:
            # Fallback: minimum ink density row inside the search window
            win_lo = max(cur_y + 20, lo)
            win_hi = max(win_lo + 1, hi)
            best_center = win_lo + int(np.argmin(ink_row[win_lo:win_hi]))

        y0 = max(0, cur_y - pad_y)
        y1 = min(h_v, best_center + pad_y)
        chunks.append(crop.crop((0, y0, w_v, y1)))
        cur_y = best_center

    if cur_y < h_v - 4:
        y0 = max(0, cur_y - pad_y)
        chunks.append(crop.crop((0, y0, w_v, h_v)))

    return chunks if chunks else [crop]


def _merge_chunk_results(chunk_results: list[PostProcessedLine]) -> PostProcessedLine:
    """Stitch ordered chunk PostProcessedLines back into one cohesive column result."""
    if len(chunk_results) == 1:
        return chunk_results[0]

    texts = [r.text for r in chunk_results if r.text]
    merged_text = " ".join(texts)
    merged_words: list[WordFlag] = [wf for r in chunk_results for wf in r.word_flags]

    total_w = sum(max(1, len(r.word_flags)) for r in chunk_results if r.text)
    if total_w > 0:
        avg_conf = (
            sum(r.confidence * max(1, len(r.word_flags)) for r in chunk_results if r.text)
            / total_w
        )
    else:
        avg_conf = 0.0

    warnings: list[str] = []
    for r in chunk_results:
        for w in r.warnings:
            if w not in warnings:
                warnings.append(w)

    return PostProcessedLine(
        text=merged_text,
        confidence=round(float(avg_conf), 4),
        alternatives=[],
        word_flags=merged_words,
        warnings=warnings,
    )

from .detector import MorphProjectionDetector
from .pdf_loader import pdf_bytes_to_images, pdf_path_to_images


@dataclass
class WordCandidate:
    """Single recognized word with confidence and optional alternative hypotheses for Web UI."""

    word: str
    confidence: float
    flagged: bool
    reason: str = ""
    alternatives: list[str] = field(default_factory=list)


@dataclass
class LineOCRResult:
    """OCR result for one vertical Mongolian line on a page."""

    reading_order: int
    band_index: int
    bbox: tuple[int, int, int, int]
    text: str
    confidence: float
    alternatives: list[str]
    words: list[WordCandidate]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageOCRResult:
    """Complete structured OCR output for one book/newspaper page."""

    page_index: int
    width: int
    height: int
    skew_angle: float
    lines: list[LineOCRResult]
    full_text: str
    model_loaded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": self.page_index,
            "width": self.width,
            "height": self.height,
            "skew_angle": round(self.skew_angle, 2),
            "model_loaded": self.model_loaded,
            "full_text": self.full_text,
            "lines": [ln.to_dict() for ln in self.lines],
        }


class MongoliaOCRPipeline:
    """Unified full-page Traditional Mongolian OCR pipeline (detection + recognition + post-processing)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        onnx_dir: str | Path | None = None,
        use_int8: bool = True,
        decode_mode: DecodeMode = "hybrid_fast",
        charset_path: str | Path | None = None,
        lm_path: str | Path | None = None,
        device: str = "auto",
        beam_size: int = 5,
        confidence_threshold: float = 0.90,
        detector: MorphProjectionDetector | None = None,
    ) -> None:
        self.charset = (
            MongolianCharset.from_yaml(charset_path)
            if charset_path is not None
            else MongolianCharset.from_yaml()
        )
        self.detector = detector or MorphProjectionDetector()
        self.postprocessor = MongolianPostProcessor(
            lm_path=lm_path,
            confidence_threshold=confidence_threshold,
        )
        self.beam_size = beam_size
        self.decode_mode: DecodeMode = decode_mode
        self.device = self._resolve_device(device)

        self.model: MongolianHybridOCR | None = None
        self.onnx_model: OnnxMongolianOCR | None = None
        self.backend_name: str = "layout_only"
        self.img_height = 48
        self.max_img_width = 1792

        if onnx_dir is not None and Path(onnx_dir).exists():
            self.load_onnx(onnx_dir, use_int8=use_int8)
        elif checkpoint_path is not None and Path(checkpoint_path).exists():
            p = Path(checkpoint_path)
            if p.is_dir() and (p / "model_meta.json").exists():
                self.load_onnx(p, use_int8=use_int8)
            else:
                self.load_checkpoint(p)

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device != "auto":
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def load_onnx(self, onnx_dir: str | Path, *, use_int8: bool = True) -> None:
        """Load exported ONNX (FP32 or INT8 quantized) recognizer."""
        self.onnx_model = OnnxMongolianOCR(onnx_dir, charset=self.charset, use_int8=use_int8)
        self.model = None
        self.img_height = self.onnx_model.cfg.img_height
        self.max_img_width = 2048 if self.img_height >= 64 else 1792
        self.backend_name = self.onnx_model.backend_name

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Load trained MongolianHybridOCR weights from a `.pt` checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_cfg = HybridOCRConfig.from_dict(ckpt["model_config"])
        self.img_height = model_cfg.img_height
        self.max_img_width = 2048 if self.img_height >= 64 else 1792
        model = MongolianHybridOCR(model_cfg).to(self.device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        self.model = model
        self.onnx_model = None
        self.backend_name = f"pytorch_{self.device.type}"

    @property
    def is_model_loaded(self) -> bool:
        return (self.onnx_model is not None) or (self.model is not None)

    @torch.no_grad()
    def recognize_vertical_crops(
        self,
        crops: list[Image.Image],
        *,
        batch_size: int = 16,
        decode_mode: DecodeMode | None = None,
        max_chunk_strip_width: int = 1280,
    ) -> list[PostProcessedLine]:
        """Recognize vertical Mongolian line crops into strict Unicode 12.1+ lines.

        Automatically splits extra-long vertical book columns at inter-word whitespace gaps
        when using Decoder/Hybrid modes so every chunk stays inside the Decoder's optimal
        length regime without repetition loops!
        """
        if not crops:
            return []
        if not self.is_model_loaded:
            return [
                PostProcessedLine(
                    text="",
                    confidence=0.0,
                    alternatives=[],
                    word_flags=[],
                    warnings=["Recognition model checkpoint not loaded (layout-only preview mode)."],
                )
                for _ in crops
            ]

        active_mode = decode_mode or self.decode_mode
        use_chunking = active_mode != "ctc" and max_chunk_strip_width > 0
        eff_chunk_w = round(max_chunk_strip_width * (self.img_height / 48.0))

        # Flatten chunks while remembering parent column index
        flat_crops: list[Image.Image] = []
        chunk_spans: list[tuple[int, int]] = []
        for raw_crop in crops:
            cleaned_crop = suppress_crop_bleed_through(raw_crop)
            crop = pad_vertical_crop_to_training_margin(cleaned_crop)
            start_i = len(flat_crops)
            if use_chunking:
                sub = split_long_vertical_crop(
                    crop,
                    target_height=self.img_height,
                    max_chunk_strip_width=eff_chunk_w,
                )
            else:
                sub = [crop]
            flat_crops.extend(sub)
            chunk_spans.append((start_i, len(flat_crops)))

        flat_results: list[PostProcessedLine] = []
        for start in range(0, len(flat_crops), batch_size):
            batch_crops = flat_crops[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            widths: list[int] = []
            for crop in batch_crops:
                strip = rotate_vertical_to_horizontal_strip(
                    crop, target_height=self.img_height, max_width=self.max_img_width
                )
                t, w = preprocess_strip_image(
                    strip,
                    target_height=self.img_height,
                    max_width=self.max_img_width,
                    augment=False,
                )
                tensors.append(t)
                widths.append(w)

            max_w = max(widths)
            pad_w = max(16, ((max_w + 15) // 16) * 16)
            imgs = torch.ones((len(tensors), 3, self.img_height, pad_w), dtype=torch.float32)
            for i, (t, w) in enumerate(zip(tensors, widths)):
                imgs[i, :, :, :w] = t

            if self.onnx_model is not None:
                batch_hyps = self.onnx_model.decode_batch(
                    imgs.numpy(),
                    np.array(widths, dtype=np.int64),
                    mode=active_mode,
                    beam_size=self.beam_size,
                    max_len=192,
                )
                for hyps in batch_hyps:
                    decoded_cands = [
                        (self.charset.decode(h.token_ids), h.log_prob, h.token_probs)
                        for h in hyps
                    ]
                    flat_results.append(self.postprocessor.rerank_and_validate(decoded_cands))
                continue

            assert self.model is not None
            imgs = imgs.to(self.device)
            w_tensor = torch.tensor(widths, dtype=torch.long, device=self.device)

            if self.beam_size > 1:
                beam_hyps = self.model.beam_search_decode(
                    imgs, w_tensor, beam_size=self.beam_size, max_len=192
                )
                for hyps in beam_hyps:
                    decoded_cands = [
                        (self.charset.decode(h.token_ids), h.log_prob, h.token_probs)
                        for h in hyps
                    ]
                    flat_results.append(self.postprocessor.rerank_and_validate(decoded_cands))
            else:
                greedy_hyps = self.model.greedy_decode(imgs, w_tensor, max_len=192)
                for h in greedy_hyps:
                    decoded_cands = [(self.charset.decode(h.token_ids), h.log_prob, h.token_probs)]
                    flat_results.append(self.postprocessor.rerank_and_validate(decoded_cands))

        return [_merge_chunk_results(flat_results[s:e]) for s, e in chunk_spans]

    def process_image(
        self,
        image: Image.Image,
        *,
        page_index: int = 1,
        decode_mode: DecodeMode | None = None,
    ) -> tuple[Image.Image, PageOCRResult]:
        """Run full-page detection, reading-order sorting, recognition, and post-processing."""
        deskewed, detected, skew = self.detector.detect(image)
        crops = [deskewed.crop(ln.bbox) for ln in detected]
        rec_lines = self.recognize_vertical_crops(crops, decode_mode=decode_mode)

        line_results: list[LineOCRResult] = []
        prev_text = ""
        prev_band = -1
        for det, rec in zip(detected, rec_lines):
            line_text = rec.text
            words = [
                WordCandidate(
                    word=wf.word,
                    confidence=wf.confidence,
                    flagged=wf.flagged,
                    reason=wf.reason,
                    alternatives=wf.alternatives,
                )
                for wf in rec.word_flags
            ]
            if prev_text and det.band_index == prev_band:
                fixed_text = restore_wrapped_column_suffix_nnbsp(prev_text, line_text)
                if fixed_text != line_text:
                    line_text = fixed_text
                    if words and not words[0].word.startswith(NNBSP):
                        words[0].word = NNBSP + words[0].word
            if line_text:
                prev_text = line_text
                prev_band = det.band_index
            line_results.append(
                LineOCRResult(
                    reading_order=det.reading_order,
                    band_index=det.band_index,
                    bbox=det.bbox,
                    text=line_text,
                    confidence=rec.confidence,
                    alternatives=rec.alternatives,
                    words=words,
                    warnings=rec.warnings,
                )
            )

        full_text = "\n".join(ln.text for ln in line_results if ln.text)
        page_result = PageOCRResult(
            page_index=page_index,
            width=deskewed.width,
            height=deskewed.height,
            skew_angle=skew,
            lines=line_results,
            full_text=full_text,
            model_loaded=self.is_model_loaded,
        )
        return deskewed, page_result

    def process_pdf_path(
        self,
        pdf_path: str | Path,
        *,
        dpi: int = 220,
        start_page: int = 1,
        max_pages: int | None = None,
    ) -> list[PageOCRResult]:
        """Run OCR across a PDF book file."""
        pages = pdf_path_to_images(pdf_path, dpi=dpi, start_page=start_page, max_pages=max_pages)
        return [
            self.process_image(img, page_index=start_page + i)[1]
            for i, img in enumerate(pages)
        ]

    def process_pdf_bytes(
        self,
        pdf_bytes: bytes,
        *,
        dpi: int = 220,
        start_page: int = 1,
        max_pages: int | None = None,
    ) -> list[PageOCRResult]:
        """Run OCR across uploaded PDF bytes."""
        pages = pdf_bytes_to_images(pdf_bytes, dpi=dpi, start_page=start_page, max_pages=max_pages)
        return [
            self.process_image(img, page_index=start_page + i)[1]
            for i, img in enumerate(pages)
        ]
