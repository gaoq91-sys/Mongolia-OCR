"""FastAPI backend for Mongolia-OCR (Image & PDF upload -> Vertical Detection -> Strict Unicode OCR).

Run locally:
    uvicorn web.app:app --host 0.0.0.0 --port 8000 --reload
Or with a trained checkpoint:
    MONGOLIA_OCR_CHECKPOINT=checkpoints/rec_hybrid_v1/best.pt \
    MONGOLIA_OCR_LM=outputs/lm_5gram.json.gz \
    uvicorn web.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from PIL import Image

from mongolia_ocr.models import DecodeMode
from mongolia_ocr.pipeline import (
    LineOCRResult,
    MongoliaOCRPipeline,
    WordCandidate,
    pdf_bytes_to_images,
)
from mongolia_ocr.unicode_utils import (
    NNBSP,
    EncodingStandard,
    convert_mongolian_standard,
    normalize_mongolian,
    restore_wrapped_column_suffix_nnbsp,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Curated diverse local Mongolian fonts (friendly display labels) for hot-switching in Web UI.
# Fonts using Inner Mongolia `180E` suffix shaping are flagged so the browser preview maps
# `\u202f -> \u180e` purely for visual display while Copy / Export ALWAYS remain strict Unicode 12.1+!
_CURATED_FONT_LABELS: dict[str, str] = {
    "MQG8200": "MQG8200（蒙科立白体 · 完整塑形推荐）",
    "GLTQaganTig": "GLTQaganTig（经典白体 · 完整塑形）",
    "OyunSoninTig": "OyunSoninTig（奥云报刊白体）",
    "MSN8200": "MSN8200（蒙科立报刊体）",
    "MMB8200": "MMB8200（蒙科立木刻体）",
    "MER8200": "MER8200（蒙科立书刊体）",
    "MTR8200": "MTR8200（蒙科立标题体）",
    "MVY8200": "MVY8200（蒙科立书法体）",
    "MLU8200": "MLU8200（蒙科立粗黑体）",
    "GLTQaganNarinTig": "GLTQaganNarinTig（细白体）",
    "GLTQaganBuduunTig": "GLTQaganBuduunTig（粗白体）",
    "GLTSoninaiharNarin": "GLTSoninaiharNarin（报刊细体）",
    "GLTSoninaiharBuduun": "GLTSoninaiharBuduun（报刊粗体）",
    "GLTBianSungTig": "GLTBianSungTig（扁宋体）",
    "GLTGanjvvrTig": "GLTGanjvvrTig（甘珠尔古籍体）",
    "GLTGarqagTig": "GLTGarqagTig（标题体）",
    "OnonSoninSans": "OnonSoninSans（标准 202F · 注意: 部分阴性词尾未塑形）",
    "NotoSansMongolian-Regular": "Noto Sans Mongolian（系统等线 · 202F）",
}

_FALLBACK_FONT_CANDIDATES: list[tuple[str, str, str, list[Path]]] = [
    (
        "OnonSoninSans",
        "OnonSoninSans（印刷报刊 · 标准 202F）",
        "202F",
        [
            Path.home() / "Library" / "Fonts" / "OnonSoninSans.ttf",
            Path("fonts") / "OnonSoninSans.ttf",
        ],
    ),
    (
        "NotoSansMongolian-Regular",
        "Noto Sans Mongolian（等线参考 · 标准 202F）",
        "202F",
        [
            Path("/System/Library/Fonts/Supplemental/NotoSansMongolian-Regular.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSansMongolian-Regular.ttf"),
            Path("fonts") / "NotoSansMongolian-Regular.ttf",
        ],
    ),
]


def _discover_web_fonts() -> dict[str, tuple[str, Path, str]]:
    """Discover curated local verified Mongolian fonts -> `{id: (label, path, suffix_sep)}`."""
    found: dict[str, tuple[str, Path, str]] = {}

    # 1. Read verified_fonts.json if present (gives exact HarfBuzz-audited suffix_separator!)
    manifest_candidates = [
        Path(os.environ.get("MONGOLIA_OCR_FONTS_JSON", "outputs/verified_fonts.json")),
        Path("outputs/cloud_pack/fonts_manifest.json"),
    ]
    by_name: dict[str, tuple[Path, str]] = {}
    for mf in manifest_candidates:
        if not mf.exists():
            continue
        try:
            records = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        base_dir = mf.resolve().parent
        for rec in records:
            if rec.get("status") not in {"PASS", "PARTIAL"}:
                continue
            name = str(rec.get("name", ""))
            raw_p = Path(str(rec.get("path", "")))
            p = (base_dir / raw_p).resolve() if not raw_p.is_absolute() else raw_p.resolve()
            if p.exists() and name not in by_name:
                by_name[name] = (p, str(rec.get("suffix_separator", "202F")))
        if by_name:
            break

    # Add curated fonts in deliberate priority order (native 202F first, then diverse book/newspaper styles)
    for name, label in _CURATED_FONT_LABELS.items():
        if name in by_name:
            p, sep = by_name[name]
            found[name] = (label, p, sep)

    # 2. Fallback system discovery if verified_fonts.json wasn't generated yet
    for fid, label, sep, paths in _FALLBACK_FONT_CANDIDATES:
        if fid in found:
            continue
        for p in paths:
            if p.exists():
                found[fid] = (label, p, sep)
                break

    return found


def _pil_to_data_url(img: Image.Image, *, max_side: int = 1600) -> str:
    """Encode page image as compressed JPEG data URL for fast browser rendering."""
    copy = img.convert("RGB")
    if max(copy.size) > max_side:
        copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    copy.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def create_app(pipeline: MongoliaOCRPipeline | None = None) -> FastAPI:
    """Create configured FastAPI app (supports dependency injection for tests)."""
    app = FastAPI(
        title="Mongolia-OCR",
        description="Traditional Mongolian OCR with strict GB/T 25914-2023 / Unicode 14.0+ output",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if pipeline is None:
        ckpt = os.environ.get("MONGOLIA_OCR_CHECKPOINT") or None
        onnx_dir = os.environ.get("MONGOLIA_OCR_ONNX_DIR") or None
        lm = os.environ.get("MONGOLIA_OCR_LM") or None
        # Auto-discover best local exported model (prefer v3 -> v2 -> v1 ONNX INT8 + latest LM)
        if onnx_dir is None and ckpt is None:
            for cand_onnx in (Path("outputs/onnx_v3"), Path("outputs/onnx_v2"), Path("outputs/onnx_v1")):
                if (cand_onnx / "model_meta.json").exists():
                    onnx_dir = str(cand_onnx)
                    break
        if onnx_dir is None and ckpt is None:
            for cand_pt in (
                Path("checkpoints/rec_hybrid_v3/best.pt"),
                Path("checkpoints/rec_hybrid_v2/best.pt"),
                Path("checkpoints/rec_hybrid_v1/best.pt"),
            ):
                if cand_pt.exists():
                    ckpt = str(cand_pt)
                    break
        if lm is None:
            for cand_lm in (
                Path("checkpoints/lm_5gram_v3.json.gz"),
                Path("checkpoints/lm_5gram_v2.json.gz"),
                Path("checkpoints/lm_5gram.json.gz"),
            ):
                if cand_lm.exists():
                    lm = str(cand_lm)
                    break
        dev = os.environ.get("MONGOLIA_OCR_DEVICE", "auto")
        decode_mode = os.environ.get("MONGOLIA_OCR_DECODE_MODE", "hybrid_fast")
        use_int8 = os.environ.get("MONGOLIA_OCR_USE_INT8", "1").lower() not in {"0", "false"}
        pipeline = MongoliaOCRPipeline(
            checkpoint_path=ckpt,
            onnx_dir=onnx_dir,
            use_int8=use_int8,
            decode_mode=decode_mode,  # type: ignore[arg-type]
            lm_path=lm,
            device=dev,
        )

    app.state.pipeline = pipeline
    web_fonts = _discover_web_fonts()
    app.state.web_fonts = web_fonts
    # Cache last deskewed full-resolution page images by (filename, page_index) so
    # `/api/save-correction` saves lossless cropped column PNGs ready for v3 fine-tuning!
    app.state.recent_pages: dict[tuple[str, int], Image.Image] = {}

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/fonts")
    async def list_fonts() -> list[dict[str, str]]:
        return [
            {
                "id": fid,
                "label": label,
                "url": f"/api/fonts/{fid}",
                "suffix_separator": sep,
            }
            for fid, (label, _path, sep) in app.state.web_fonts.items()
        ]

    @app.get("/api/fonts/{font_id}")
    async def get_font(font_id: str) -> FileResponse:
        entry = app.state.web_fonts.get(font_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Font not found.")
        _, path, _ = entry
        ctype = "font/otf" if path.suffix.lower() == ".otf" else "font/ttf"
        return FileResponse(
            path,
            media_type=ctype,
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        pipe: MongoliaOCRPipeline = app.state.pipeline
        model_name = (
            pipe.onnx_model.onnx_dir.name
            if pipe.onnx_model is not None
            else ("pytorch" if pipe.model is not None else "none")
        )
        return {
            "status": "ok",
            "standard": "GB/T 25914-2023 / Unicode 14.0+",
            "model_loaded": pipe.is_model_loaded,
            "model_name": model_name,
            "img_height": pipe.img_height,
            "backend": pipe.backend_name,
            "decode_mode": pipe.decode_mode,
            "device": str(pipe.device),
            "vocab_size": pipe.charset.vocab_size,
        }

    @app.post("/api/ocr")
    async def run_ocr(
        file: Annotated[UploadFile, File(...)],
        start_page: Annotated[int, Form()] = 1,
        max_pages: Annotated[int, Form()] = 5,
        dpi: Annotated[int, Form()] = 200,
        decode_mode: Annotated[str, Form()] = "",
    ) -> dict[str, Any]:
        """Accept an uploaded image or PDF book and return structured strict-Unicode OCR results."""
        pipe: MongoliaOCRPipeline = app.state.pipeline
        req_mode: DecodeMode | None = (
            decode_mode  # type: ignore[assignment]
            if decode_mode in {"decoder", "hybrid_fast", "ctc"}
            else None
        )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        filename = (file.filename or "upload").lower()
        is_pdf = filename.endswith(".pdf") or (file.content_type == "application/pdf")

        try:
            if is_pdf:
                clamped_pages = max(1, min(int(max_pages), 20))
                clamped_dpi = max(120, min(int(dpi), 300))
                images = pdf_bytes_to_images(
                    raw_bytes,
                    dpi=clamped_dpi,
                    start_page=max(1, int(start_page)),
                    max_pages=clamped_pages,
                )
            else:
                images = [Image.open(BytesIO(raw_bytes)).convert("RGB")]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode file: {exc}") from exc

        pages_payload: list[dict[str, Any]] = []
        full_doc_texts: list[str] = []

        for idx, page_img in enumerate(images):
            page_num = (max(1, int(start_page)) + idx) if is_pdf else 1
            deskewed, page_res = pipe.process_image(
                page_img, page_index=page_num, decode_mode=req_mode
            )
            app.state.recent_pages[(str(file.filename or "page"), page_num)] = deskewed
            d = page_res.to_dict()
            d["image_data_url"] = _pil_to_data_url(deskewed)
            pages_payload.append(d)
            if page_res.full_text:
                full_doc_texts.append(page_res.full_text)

        return {
            "filename": file.filename,
            "is_pdf": is_pdf,
            "num_pages": len(pages_payload),
            "model_loaded": pipe.is_model_loaded,
            "decode_mode": req_mode or pipe.decode_mode,
            "full_text": "\n\n".join(full_doc_texts),
            "pages": pages_payload,
        }

    @app.post("/api/ocr/stream")
    async def run_ocr_stream(
        file: Annotated[UploadFile, File(...)],
        start_page: Annotated[int, Form()] = 1,
        max_pages: Annotated[int, Form()] = 5,
        dpi: Annotated[int, Form()] = 200,
        decode_mode: Annotated[str, Form()] = "",
    ) -> StreamingResponse:
        """Stream vertical column OCR results in real time via Server-Sent Events (SSE).

        Events emitted (JSON after `data: `):
        - `meta`: document metadata (`filename`, `num_pages`, `decode_mode`)
        - `page_detected`: deskewed image + all detected bboxes + `detect_ms` (arrives in ~150ms!)
        - `line`: single recognized vertical column + `line_ms` + `elapsed_ms` (streamed live!)
        - `page_done`: completed page summary
        - `done`: total millisecond breakdown (`detect_ms`, `recognize_ms`, `total_ms`)
        """
        pipe: MongoliaOCRPipeline = app.state.pipeline
        req_mode: DecodeMode | None = (
            decode_mode  # type: ignore[assignment]
            if decode_mode in {"decoder", "hybrid_fast", "ctc"}
            else None
        )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        filename = (file.filename or "upload").lower()
        is_pdf = filename.endswith(".pdf") or (file.content_type == "application/pdf")

        try:
            if is_pdf:
                clamped_pages = max(1, min(int(max_pages), 20))
                clamped_dpi = max(120, min(int(dpi), 300))
                images = pdf_bytes_to_images(
                    raw_bytes,
                    dpi=clamped_dpi,
                    start_page=max(1, int(start_page)),
                    max_pages=clamped_pages,
                )
            else:
                images = [Image.open(BytesIO(raw_bytes)).convert("RGB")]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode file: {exc}") from exc

        def _sse(obj: dict[str, Any]) -> str:
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        async def event_generator() -> AsyncIterator[str]:
            t_start = time.perf_counter()
            total_detect_ms = 0
            total_rec_ms = 0
            total_lines_done = 0

            yield _sse(
                {
                    "type": "meta",
                    "filename": file.filename,
                    "is_pdf": is_pdf,
                    "num_pages": len(images),
                    "model_loaded": pipe.is_model_loaded,
                    "decode_mode": req_mode or pipe.decode_mode,
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000),
                }
            )

            for p_idx, page_img in enumerate(images):
                page_num = (max(1, int(start_page)) + p_idx) if is_pdf else 1
                t_det0 = time.perf_counter()
                deskewed, detected, skew = await asyncio.to_thread(pipe.detector.detect, page_img)
                app.state.recent_pages[(str(file.filename or "page"), page_num)] = deskewed
                det_ms = round((time.perf_counter() - t_det0) * 1000)
                total_detect_ms += det_ms

                img_url = await asyncio.to_thread(_pil_to_data_url, deskewed)
                yield _sse(
                    {
                        "type": "page_detected",
                        "page_idx": p_idx,
                        "page_index": page_num,
                        "width": deskewed.width,
                        "height": deskewed.height,
                        "skew_angle": round(skew, 2),
                        "total_lines": len(detected),
                        "bboxes": [list(ln.bbox) for ln in detected],
                        "image_data_url": img_url,
                        "detect_ms": det_ms,
                        "elapsed_ms": round((time.perf_counter() - t_start) * 1000),
                    }
                )

                page_texts: list[str] = []
                prev_text = ""
                prev_band = -1
                for l_idx, det in enumerate(detected):
                    t_l0 = time.perf_counter()
                    crop = deskewed.crop(det.bbox)
                    rec_list = await asyncio.to_thread(
                        pipe.recognize_vertical_crops,
                        [crop],
                        batch_size=1,
                        decode_mode=req_mode,
                    )
                    rec = rec_list[0]
                    line_ms = round((time.perf_counter() - t_l0) * 1000)
                    total_rec_ms += line_ms
                    total_lines_done += 1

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

                    line_obj = LineOCRResult(
                        reading_order=det.reading_order,
                        band_index=det.band_index,
                        bbox=det.bbox,
                        text=line_text,
                        confidence=rec.confidence,
                        alternatives=rec.alternatives,
                        words=words,
                        warnings=rec.warnings,
                    )
                    if line_text:
                        page_texts.append(line_text)

                    yield _sse(
                        {
                            "type": "line",
                            "page_idx": p_idx,
                            "line_idx": l_idx,
                            "total_lines": len(detected),
                            "line": line_obj.to_dict(),
                            "line_ms": line_ms,
                            "elapsed_ms": round((time.perf_counter() - t_start) * 1000),
                        }
                    )

                yield _sse(
                    {
                        "type": "page_done",
                        "page_idx": p_idx,
                        "full_text": "\n".join(page_texts),
                        "elapsed_ms": round((time.perf_counter() - t_start) * 1000),
                    }
                )

            total_ms = round((time.perf_counter() - t_start) * 1000)
            yield _sse(
                {
                    "type": "done",
                    "total_lines": total_lines_done,
                    "detect_ms": total_detect_ms,
                    "recognize_ms": total_rec_ms,
                    "total_ms": total_ms,
                }
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/convert")
    async def convert_encoding(payload: dict[str, Any] = Body(...)) -> dict[str, str]:  # noqa: B008
        """Losslessly convert Traditional Mongolian text between Unicode 12.1+ and MW GB/T 26226."""
        raw_text = str(payload.get("text") or "")
        target_raw = str(payload.get("target") or "unicode_12_1")
        target: EncodingStandard = "mw_gb26226" if target_raw == "mw_gb26226" else "unicode_12_1"
        return {
            "target": target,
            "text": convert_mongolian_standard(raw_text, target=target),
        }

    @app.post("/api/save-correction")
    async def save_correction(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
        """Save user-proofread vertical lines (lossless cropped PNG + strict Unicode 12.1+ text)
        to `data/real_corrections/` ready for v3 real-book fine-tuning!
        """
        lines = payload.get("lines") or []
        filename = str(payload.get("filename") or "page")
        page_index = int(payload.get("page_index") or 1)
        if not isinstance(lines, list) or not lines:
            raise HTTPException(status_code=400, detail="No corrected lines provided.")

        out_dir = Path("data/real_corrections")
        crops_dir = out_dir / "crops"
        pages_dir = out_dir / "pages"
        crops_dir.mkdir(parents=True, exist_ok=True)
        pages_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "corrections.jsonl"

        stamp = int(time.time() * 1000)
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(filename).stem)[:32]
        page_img: Image.Image | None = app.state.recent_pages.get((filename, page_index))
        page_rel = ""
        if page_img is not None:
            page_path = pages_dir / f"{stamp}_{safe_stem}_p{page_index}.png"
            page_img.save(page_path, format="PNG")
            page_rel = page_path.as_posix()

        saved = 0
        saved_images = 0
        with out_file.open("a", encoding="utf-8") as f:
            for item in lines:
                txt = normalize_mongolian(str(item.get("text", "")))
                if not txt:
                    continue
                bbox = item.get("bbox")
                crop_rel = ""
                if (
                    page_img is not None
                    and isinstance(bbox, list)
                    and len(bbox) == 4
                ):
                    x0, y0, x1, y1 = (int(v) for v in bbox)
                    x0 = max(0, min(x0, page_img.width - 1))
                    y0 = max(0, min(y0, page_img.height - 1))
                    x1 = max(x0 + 1, min(x1, page_img.width))
                    y1 = max(y0 + 1, min(y1, page_img.height))
                    crop_path = crops_dir / f"{stamp}_{safe_stem}_p{page_index}_c{saved:03d}.png"
                    page_img.crop((x0, y0, x1, y1)).save(crop_path, format="PNG")
                    crop_rel = crop_path.as_posix()
                    saved_images += 1

                rec = {
                    "filename": filename,
                    "page_index": page_index,
                    "reading_order": int(item.get("reading_order", saved)),
                    "bbox": bbox,
                    "text": txt,
                    "crop_path": crop_rel,
                    "page_path": page_rel,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                saved += 1

        total_samples = sum(1 for _ in out_file.open("r", encoding="utf-8")) if out_file.exists() else saved
        return {
            "status": "ok",
            "saved_lines": saved,
            "saved_images": saved_images,
            "total_samples": total_samples,
            "path": str(out_file),
        }

    return app


app = create_app()
