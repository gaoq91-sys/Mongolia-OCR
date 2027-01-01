#!/usr/bin/env python3
"""Generate synthetic Traditional Mongolian old-book/newspaper WebDataset shards & previews.

Supports multi-process parallel Chromium synthesis (`--workers N`) for 4–6x throughput on Colab / Cloud CPUs!

Usage:
    # 1. Quick visual preview right on Mac:
    python scripts/generate_dataset.py --corpus data/corpus/demo.txt \
        --fonts-json outputs/verified_fonts.json \
        --output-dir outputs/synth_preview \
        --num-samples 20 --preview

    # 2. Fast parallel v2 shard generation on Colab / Cloud CPU (4 workers):
    python scripts/generate_dataset.py --corpus data/corpus/train_v2.txt \
        --fonts-json cloud_pack/fonts_manifest.json \
        --output-dir data/shards/train_v2 \
        --num-samples 200000 --prefix train --workers 4
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from mongolia_ocr.synth import (
    BookDegradationConfig,
    BookDegrader,
    PreviewGalleryWriter,
    VerticalLineRenderer,
    WebDatasetShardWriter,
    rotate_vertical_to_horizontal_strip,
)
from mongolia_ocr.unicode_utils import MongolianCharset, normalize_mongolian, validate_mongolian


def load_verified_fonts(
    fonts_json: Path | None,
    font_dir: Path | None,
    prefer_patterns: list[str] | None = None,
    *,
    include_decorative: bool = False,
) -> tuple[list[Path], dict[Path, str], list[float]]:
    """Load PASS-verified fonts with suffix-separator metadata and book/newspaper style weights."""
    fonts: list[Path] = []
    suffix_seps: dict[Path, str] = {}
    weights: list[float] = []

    if fonts_json is not None and fonts_json.exists():
        base_dir = fonts_json.resolve().parent
        records = json.loads(fonts_json.read_text(encoding="utf-8"))
        for rec in records:
            if rec.get("status") != "PASS":
                continue
            tier = rec.get("style_tier", "book_body")
            if tier == "decorative" and not include_decorative:
                continue
            raw_p = Path(rec["path"])
            p = (base_dir / raw_p).resolve() if not raw_p.is_absolute() else raw_p.resolve()
            if not p.exists():
                continue
            fonts.append(p)
            suffix_seps[p] = str(rec.get("suffix_separator", "202F"))
            weights.append(5.0 if tier == "book_body" else 1.0)
    elif font_dir is not None and font_dir.exists():
        for p in sorted(font_dir.rglob("*")):
            if p.suffix.lower() in {".ttf", ".otf"}:
                rp = p.resolve()
                fonts.append(rp)
                suffix_seps[rp] = "202F"
                weights.append(1.0)

    if prefer_patterns:
        filtered_idx = [
            i
            for i, p in enumerate(fonts)
            if any(pat.lower() in p.stem.lower() for pat in prefer_patterns)
        ]
        if filtered_idx:
            fonts = [fonts[i] for i in filtered_idx]
            weights = [weights[i] for i in filtered_idx]

    if not fonts:
        raise ValueError(
            "No verified fonts found. Run `python scripts/verify_fonts.py --json-out outputs/verified_fonts.json` first."
        )
    return fonts, suffix_seps, weights


def _run_worker(
    worker_id: int,
    sampled_texts: list[str],
    fonts: list[Path],
    suffix_seps: dict[Path, str],
    font_weights: list[float],
    cfg: dict[str, Any],
    output_dir: Path,
    prefix: str,
    seed: int,
    preview: bool,
    force_degrade: bool,
    show_pbar: bool,
) -> tuple[int, int]:
    """Single synthesis worker: owns one Chromium instance & writes non-overlapping `.tar` shards."""
    r_cfg = cfg["renderer"]
    d_cfg = BookDegradationConfig.from_dict(cfg["degradation"])
    w_cfg = cfg["webdataset"]

    degrader = BookDegrader(d_cfg, seed=seed)
    batch_size = int(r_cfg.get("batch_size", 32))
    target_h = int(r_cfg.get("target_strip_height", 48))
    max_w = int(r_cfg.get("max_strip_width", 1792))

    preview_vertical: list[tuple[object, str]] = []
    preview_strips: list[tuple[object, str]] = []
    preview_manifest: list[dict[str, object]] = []

    with (
        VerticalLineRenderer(
            fonts,
            font_suffix_separators=suffix_seps,
            font_weights=font_weights,
            font_size_range=tuple(r_cfg["font_size_range"]),
            padding_x=int(r_cfg["padding_x"]),
            padding_y=int(r_cfg["padding_y"]),
            device_scale_factor=float(r_cfg["device_scale_factor"]),
            seed=seed,
        ) as renderer,
        WebDatasetShardWriter(
            output_dir / "shards",
            prefix=prefix,
            samples_per_shard=int(w_cfg["samples_per_shard"]),
            image_format=str(w_cfg["image_format"]),
        ) as writer,
    ):
        pbar = (
            tqdm(total=len(sampled_texts), desc=f"Worker {worker_id}", position=worker_id)
            if show_pbar
            else None
        )
        for start in range(0, len(sampled_texts), batch_size):
            batch_texts = sampled_texts[start : start + batch_size]
            rendered_batch = renderer.render_batch(batch_texts)
            n = len(rendered_batch)

            for idx, item in enumerate(rendered_batch):
                ghost = rendered_batch[(idx + 1) % n].vertical_image if n > 1 else None
                degraded_vert = degrader.degrade(
                    item.vertical_image,
                    ghost_image=ghost,
                    force_degrade=force_degrade,
                )
                strip = rotate_vertical_to_horizontal_strip(
                    degraded_vert,
                    target_height=target_h,
                    max_width=max_w,
                )

                key = writer.write(
                    strip,
                    item.text,
                    metadata={
                        "font_name": item.font_name,
                        "font_size": item.font_size,
                        "orig_vert_w": degraded_vert.width,
                        "orig_vert_h": degraded_vert.height,
                    },
                )
                if preview and len(preview_vertical) < 12:
                    preview_vertical.append((degraded_vert, item.font_name))
                    preview_strips.append((strip, item.font_name))
                    preview_manifest.append(
                        {
                            "index": len(preview_vertical),
                            "key": key,
                            "font": item.font_name,
                            "text": item.text,
                        }
                    )
            if pbar is not None:
                pbar.update(len(batch_texts))
        if pbar is not None:
            pbar.close()

        written = writer.total_written
        n_shards = len(writer.shard_paths)

    if preview and preview_vertical:
        vert_path = PreviewGalleryWriter.save_vertical_book_sheet(
            preview_vertical, output_dir / "preview_vertical.png"  # type: ignore[arg-type]
        )
        strip_path = PreviewGalleryWriter.save_horizontal_strip_sheet(
            preview_strips, output_dir / "preview_strips.png"  # type: ignore[arg-type]
        )
        manifest_path = output_dir / "preview_labels.json"
        manifest_path.write_text(
            json.dumps(preview_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved preview vertical sheet: {vert_path}")
        print(f"Saved preview model strips:   {strip_path}")
        print(f"Saved preview labels JSON:    {manifest_path}")

    return written, n_shards


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate old-book/newspaper synthetic Traditional Mongolian OCR datasets."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/synth_book.yaml"))
    parser.add_argument("--corpus", type=Path, required=True, help="Cleaned line-per-row corpus .txt")
    parser.add_argument(
        "--fonts-json",
        type=Path,
        default=Path("outputs/verified_fonts.json"),
        help="JSON output from scripts/verify_fonts.py (uses only PASS fonts).",
    )
    parser.add_argument("--font-dir", type=Path, default=None, help="Optional fallback font directory.")
    parser.add_argument(
        "--prefer-font",
        action="append",
        default=[],
        help="Optional substring filter on font names (repeatable).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synth_preview"))
    parser.add_argument("--prefix", type=str, default="train")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1, help="Parallel Chromium worker processes (e.g. 4 on Colab).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", action="store_true", help="Also save visual contact sheets.")
    parser.add_argument("--force-degrade", action="store_true", help="Force aging on every preview sample.")
    parser.add_argument(
        "--include-decorative",
        action="store_true",
        help="Also include decorative/seal/hollow art fonts (excluded by default for book OCR).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    charset = MongolianCharset.from_yaml()
    fonts, suffix_seps, font_weights = load_verified_fonts(
        args.fonts_json,
        args.font_dir,
        args.prefer_font or None,
        include_decorative=args.include_decorative,
    )

    raw_lines = [
        normalize_mongolian(line)
        for line in args.corpus.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid_lines = [
        ln
        for ln in raw_lines
        if validate_mongolian(ln, check_harmony=False, allowed_charset=charset.charset_set).is_strict_valid
    ]
    if not valid_lines:
        raise SystemExit("ERROR: Zero strict Unicode 12.1+ lines found in corpus.")

    rng = random.Random(args.seed)
    sampled_texts = [rng.choice(valid_lines) for _ in range(args.num_samples)]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    num_workers = max(1, min(int(args.workers), len(sampled_texts)))
    if num_workers == 1:
        total_written, total_shards = _run_worker(
            0,
            sampled_texts,
            fonts,
            suffix_seps,
            font_weights,
            cfg,
            args.output_dir,
            args.prefix,
            args.seed,
            args.preview,
            args.force_degrade,
            True,
        )
    else:
        chunk_size = (len(sampled_texts) + num_workers - 1) // num_workers
        total_written = 0
        total_shards = 0
        print(f"Launching {num_workers} parallel Chromium synthesis workers for {len(sampled_texts):,} lines...")
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            futs = []
            for wid in range(num_workers):
                slice_texts = sampled_texts[wid * chunk_size : (wid + 1) * chunk_size]
                if not slice_texts:
                    continue
                futs.append(
                    pool.submit(
                        _run_worker,
                        wid,
                        slice_texts,
                        fonts,
                        suffix_seps,
                        font_weights,
                        cfg,
                        args.output_dir,
                        f"{args.prefix}-w{wid:02d}",
                        args.seed + wid * 1009,
                        args.preview and wid == 0,
                        args.force_degrade,
                        True,
                    )
                )
            for fut in as_completed(futs):
                w_cnt, s_cnt = fut.result()
                total_written += w_cnt
                total_shards += s_cnt

    print(f"Done! Wrote {total_written:,} samples across {total_shards} WebDataset shard(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
