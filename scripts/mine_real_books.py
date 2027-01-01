#!/usr/bin/env python3
"""Self-Training Real-Book Miner: harvest high-confidence Hudum Mongolian book lines from raw PDFs.

Automatically filters out Todo script (TOD usog), Tibetan, Cyrillic, Chinese, covers, and degraded
unreadable pages using a fast book-level Hudum probe + Triple-Gate per-column verification:
  1. Dual-Head Exact Agreement: `CTC` and `Decoder + 1M LM` produce 100% identical strict Unicode.
  2. High Confidence Gate: both heads >= `--min-conf` (default 0.95) with zero flagged words.
  3. Strict GB/T 25914-2023 / Unicode 14.0+ Compliance: 0 errors, 0 vowel-harmony warnings,
     valid positional FVS1-4, pure Mongolian punctuation, and deduplicated across the archive.

Saves:
  - `{output_dir}/shards/real-*.tar`: 64px high-res WebDataset shards ready directly for v3 training!
  - `{output_dir}/hard_cases/`: Top uncertain/disagreed real columns for optional quick proofreading.
  - `{output_dir}/detector_audit/`: Green-bbox preview images across sampled books.
  - `{output_dir}/manifest.json` & `processed_books.txt`: resumable progress & book-level report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image, ImageDraw

from mongolia_ocr.pipeline import MongoliaOCRPipeline
from mongolia_ocr.pipeline.engine import pad_vertical_crop_to_training_margin
from mongolia_ocr.synth import WebDatasetShardWriter, rotate_vertical_to_horizontal_strip
from mongolia_ocr.unicode_utils import MongolianCharset, normalize_mongolian, validate_mongolian


def _render_pdf_page(pdf_doc: pdfium.PdfDocument, page_idx_0: int, dpi: int = 200) -> Image.Image:
    scale = dpi / 72.0
    page = pdf_doc[page_idx_0]
    try:
        bitmap = page.render(scale=scale, rotation=0)
        return bitmap.to_pil().convert("RGB")
    finally:
        page.close()


def _save_audit_image(img: Image.Image, bboxes: list[tuple[int, int, int, int]], out_path: Path) -> None:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    for i, (x0, y0, x1, y1) in enumerate(bboxes, 1):
        draw.rectangle([x0, y0, x1, y1], outline=(15, 118, 110), width=2)
        draw.text((x0 + 3, max(2, y0 + 2)), str(i), fill=(220, 38, 38))
    vis.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path, format="JPEG", quality=82)


def _pick_interior_pages(num_pages: int, pages_per_book: int, rng: random.Random) -> list[int]:
    """Pick interior body pages (15%..85% of book) to skip covers, blank flyleaves, and TOC."""
    if num_pages <= 0:
        return []
    if num_pages <= 4:
        return list(range(num_pages))[:pages_per_book]
    lo = max(2, int(num_pages * 0.15))
    hi = max(lo + 1, min(num_pages - 2, int(num_pages * 0.85)))
    pool = list(range(lo, hi))
    rng.shuffle(pool)
    return sorted(pool[:pages_per_book])


def _is_hudum_mongolian_page(
    pipe: MongoliaOCRPipeline,
    crops: list[Image.Image],
    *,
    probe_min_conf: float = 0.82,
) -> tuple[bool, float]:
    """Fast CTC probe on up to 4 middle columns to reject Todo script / non-Hudum / unreadable books."""
    if len(crops) < 4:
        return False, 0.0
    mid = len(crops) // 2
    probe_crops = crops[max(0, mid - 2) : min(len(crops), mid + 2)]
    res = pipe.recognize_vertical_crops(probe_crops, decode_mode="ctc")
    confs = [r.confidence for r in res if len(r.text) >= 12]
    ratios = [
        validate_mongolian(r.text, check_harmony=False).mongolian_ratio
        for r in res
        if len(r.text) >= 12
    ]
    if len(confs) < 2:
        return False, 0.0
    mean_conf = sum(confs) / len(confs)
    mean_ratio = sum(ratios) / len(ratios)
    return (mean_conf >= probe_min_conf and mean_ratio >= 0.80), mean_conf


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mine high-confidence real Hudum Mongolian book columns from scanned PDFs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing scanned Mongolian PDF books (searched recursively).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/mined_real_books"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("outputs/onnx_v2"))
    parser.add_argument("--lm", type=Path, default=Path("checkpoints/lm_5gram_v2.json.gz"))
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--max-books", type=int, default=300, help="Max number of distinct PDFs to sample.")
    parser.add_argument("--pages-per-book", type=int, default=3, help="Interior pages sampled per accepted book.")
    parser.add_argument("--target-samples", type=int, default=15000, help="Stop after mining this many gold lines.")
    parser.add_argument("--min-conf", type=float, default=0.95, help="Triple-gate minimum confidence for both heads.")
    parser.add_argument("--probe-min-conf", type=float, default=0.83, help="Fast book-level Hudum probe threshold.")
    parser.add_argument("--min-chars", type=int, default=14)
    parser.add_argument("--max-chars", type=int, default=145)
    parser.add_argument("--strip-height", type=int, default=64, help="Saved strip height (64px for v3!).")
    parser.add_argument("--max-strip-width", type=int, default=2048)
    parser.add_argument("--max-hard-cases", type=int, default=200)
    parser.add_argument("--max-audit-images", type=int, default=25)
    parser.add_argument(
        "--exclude-dirs",
        type=str,
        default="9 军事,军事",
        help="Comma-separated directory/path keywords to strictly exclude (default: military books excluded).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise SystemExit(f"ERROR: input directory does not exist: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    processed_log = args.output_dir / "processed_books.txt"
    hard_dir = args.output_dir / "hard_cases"
    audit_dir = args.output_dir / "detector_audit"
    hard_jsonl = hard_dir / "hard_cases.jsonl"
    seen_books: set[str] = set()
    if processed_log.exists():
        seen_books = {ln.strip() for ln in processed_log.read_text(encoding="utf-8").splitlines() if ln.strip()}

    exclude_terms = [t.strip() for t in args.exclude_dirs.split(",") if t.strip()]
    print(f"Scanning PDFs under {args.input_dir} (excluding: {exclude_terms}) ...")
    all_pdfs = sorted(
        p for p in args.input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() == ".pdf"
        and not p.name.startswith("._")
        and not any(term in p.relative_to(args.input_dir).as_posix() for term in exclude_terms)
    )
    rng = random.Random(args.seed)
    rng.shuffle(all_pdfs)
    print(f"Found {len(all_pdfs)} PDF files ({len(seen_books)} already processed).")

    charset = MongolianCharset.from_yaml()
    pipe = MongoliaOCRPipeline(
        onnx_dir=args.onnx_dir,
        use_int8=True,
        decode_mode="decoder",
        lm_path=args.lm if args.lm.exists() else None,
    )

    stats: dict[str, Any] = {
        "books_visited": 0,
        "books_accepted_hudum": 0,
        "books_skipped_non_hudum_or_todo": 0,
        "books_failed_open": 0,
        "pages_processed": 0,
        "columns_seen": 0,
        "gold_written": 0,
        "rejected_disagree": 0,
        "rejected_low_conf": 0,
        "rejected_validation": 0,
        "rejected_duplicate": 0,
        "hard_cases_saved": 0,
        "audit_images_saved": 0,
    }
    seen_text_hashes: set[str] = set()
    t0 = time.perf_counter()

    hard_dir.mkdir(parents=True, exist_ok=True)
    with (
        WebDatasetShardWriter(
            args.output_dir / "shards",
            prefix="real",
            samples_per_shard=5000,
            image_format="png",
        ) as writer,
        processed_log.open("a", encoding="utf-8") as proc_f,
        hard_jsonl.open("a", encoding="utf-8") as hard_f,
    ):
        for pdf_path in all_pdfs:
            if stats["books_visited"] >= args.max_books or stats["gold_written"] >= args.target_samples:
                break
            rel_key = pdf_path.relative_to(args.input_dir).as_posix()
            if rel_key in seen_books:
                continue

            stats["books_visited"] += 1
            try:
                doc = pdfium.PdfDocument(str(pdf_path))
                num_pages = len(doc)
            except (pdfium.PdfiumError, OSError, ValueError) as exc:
                stats["books_failed_open"] += 1
                proc_f.write(rel_key + "\n")
                proc_f.flush()
                print(f"[SKIP-ERR] {pdf_path.name}: {exc}")
                continue

            try:
                page_indices = _pick_interior_pages(num_pages, args.pages_per_book, rng)
                if not page_indices:
                    stats["books_skipped_non_hudum_or_todo"] += 1
                    continue

                # Book-level Hudum probe on the first sampled interior page
                first_img = _render_pdf_page(doc, page_indices[0], dpi=args.dpi)
                first_deskew, first_lines, first_skew = pipe.detector.detect(first_img)
                first_crops = [first_deskew.crop(ln.bbox) for ln in first_lines]
                is_hudum, probe_conf = _is_hudum_mongolian_page(
                    pipe, first_crops, probe_min_conf=args.probe_min_conf
                )
                if not is_hudum:
                    stats["books_skipped_non_hudum_or_todo"] += 1
                    print(
                        f"[{stats['books_visited']:3d}] SKIP non-Hudum/Todo/blur ({probe_conf:.2f}, "
                        f"{len(first_lines)} cols): {pdf_path.name}"
                    )
                    continue

                stats["books_accepted_hudum"] += 1
                book_gold = 0

                if stats["audit_images_saved"] < args.max_audit_images:
                    audit_name = f"audit_{stats['audit_images_saved']:03d}_{pdf_path.stem[:28]}.jpg"
                    _save_audit_image(
                        first_deskew, [ln.bbox for ln in first_lines], audit_dir / audit_name
                    )
                    stats["audit_images_saved"] += 1

                for p_pos, p_idx in enumerate(page_indices):
                    if stats["gold_written"] >= args.target_samples:
                        break
                    if p_pos == 0:
                        deskew, det_lines, skew = first_deskew, first_lines, first_skew
                        crops = first_crops
                    else:
                        p_img = _render_pdf_page(doc, p_idx, dpi=args.dpi)
                        deskew, det_lines, skew = pipe.detector.detect(p_img)
                        crops = [deskew.crop(ln.bbox) for ln in det_lines]

                    if len(crops) < 3:
                        continue
                    stats["pages_processed"] += 1
                    stats["columns_seen"] += len(crops)

                    # Fast CTC pass on all columns of the page first
                    ctc_results = pipe.recognize_vertical_crops(crops, decode_mode="ctc")

                    # Only run heavier Decoder+LM on columns that look promising (saves 60% time!)
                    cand_idxs = [
                        i
                        for i, r in enumerate(ctc_results)
                        if args.min_chars <= len(r.text) <= args.max_chars
                        and r.confidence >= (args.min_conf - 0.12)
                    ]
                    if not cand_idxs:
                        continue

                    cand_crops = [crops[i] for i in cand_idxs]
                    dec_results = pipe.recognize_vertical_crops(cand_crops, decode_mode="decoder")

                    for orig_i, r_dec in zip(cand_idxs, dec_results):
                        if stats["gold_written"] >= args.target_samples:
                            break
                        r_ctc = ctc_results[orig_i]
                        txt_dec = normalize_mongolian(r_dec.text)
                        txt_ctc = normalize_mongolian(r_ctc.text)
                        if not txt_dec or not (args.min_chars <= len(txt_dec) <= args.max_chars):
                            continue

                        # Gate 1: Exact dual-head agreement
                        if txt_dec != txt_ctc:
                            stats["rejected_disagree"] += 1
                            # Save high-value hard case for optional human proofreading
                            if (
                                stats["hard_cases_saved"] < args.max_hard_cases
                                and 0.84 <= r_dec.confidence <= 0.95
                                and abs(len(txt_dec) - len(txt_ctc)) <= 4
                            ):
                                h_idx = stats["hard_cases_saved"]
                                h_crop_path = hard_dir / f"hard_{h_idx:04d}.png"
                                crops[orig_i].save(h_crop_path, format="PNG")
                                hard_f.write(
                                    json.dumps(
                                        {
                                            "id": h_idx,
                                            "book": pdf_path.name,
                                            "page": p_idx + 1,
                                            "crop_path": h_crop_path.as_posix(),
                                            "dec_text": txt_dec,
                                            "ctc_text": txt_ctc,
                                            "dec_conf": r_dec.confidence,
                                            "ctc_conf": r_ctc.confidence,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                                stats["hard_cases_saved"] += 1
                            continue

                        # Gate 2: High confidence on BOTH heads & zero flagged words
                        has_flagged = any(wf.flagged for wf in r_dec.word_flags)
                        if r_dec.confidence < args.min_conf or r_ctc.confidence < args.min_conf or has_flagged:
                            stats["rejected_low_conf"] += 1
                            continue

                        # Gate 3: Strict GB/T 25914-2023 / Unicode 14.0+ & zero vowel-harmony warnings
                        rep = validate_mongolian(
                            txt_dec,
                            check_harmony=True,
                            allowed_charset=charset.charset_set,
                        )
                        if (not rep.is_strict_valid) or rep.warnings or rep.mongolian_ratio < 0.78:
                            stats["rejected_validation"] += 1
                            continue

                        # Deduplicate by text hash
                        h_key = hashlib.md5(txt_dec.encode("utf-8"), usedforsecurity=False).hexdigest()
                        if h_key in seen_text_hashes:
                            stats["rejected_duplicate"] += 1
                            continue
                        seen_text_hashes.add(h_key)

                        # Save 64px high-res strip (margin-normalized!) directly to WebDataset shard
                        padded = pad_vertical_crop_to_training_margin(crops[orig_i])
                        strip = rotate_vertical_to_horizontal_strip(
                            padded,
                            target_height=args.strip_height,
                            max_width=args.max_strip_width,
                        )
                        writer.write(
                            strip,
                            txt_dec,
                            metadata={
                                "source": "real_book_pseudo_gold",
                                "book": pdf_path.name,
                                "page": p_idx + 1,
                                "skew": round(skew, 2),
                                "dec_conf": round(r_dec.confidence, 4),
                                "ctc_conf": round(r_ctc.confidence, 4),
                            },
                        )
                        stats["gold_written"] += 1
                        book_gold += 1

                elapsed = time.perf_counter() - t0
                print(
                    f"[{stats['books_visited']:3d}] HUDUM OK (+{book_gold:2d} gold | "
                    f"total={stats['gold_written']:5d} | probe={probe_conf:.2f} | {elapsed:.0f}s): {pdf_path.name}"
                )
            finally:
                doc.close()
                proc_f.write(rel_key + "\n")
                proc_f.flush()

    stats["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Real-Book Mining Summary ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
