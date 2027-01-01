#!/usr/bin/env python3
"""Capture pixel-aligned (image, strict_unicode_text) pairs from Traditional Mongolian webpages.

How it works:
1. Opens each URL in headless Chromium (Playwright) so web fonts (`@font-face`) and
   `writing-mode: vertical-lr` render authentically.
2. Uses a DOM `TreeWalker` + `Range.getBoundingClientRect()` to extract exact screen coordinates
   of every rendered Mongolian text line alongside its raw DOM `textContent`.
3. Runs every extracted string through `normalize_mongolian()` + `validate_mongolian()`,
   **automatically rejecting legacy Menksoft PUA or Cyrillic pages** so training labels stay
   100% strict Unicode 12.1+.
4. Crops pixel-aligned vertical line images (and optional 90°-CCW horizontal strips),
   writes them into WebDataset `.tar` shards and an annotated debug screenshot.

Note for open-source distribution:
Run this utility only on permitted/open-licensed pages (e.g. Wikimedia or your own HTML pages).
Do not commit third-party copyrighted webpage screenshots into the public repository.
"""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from mongolia_ocr.synth.degrade import BookDegrader
from mongolia_ocr.synth.renderer import (
    _detect_chromium_executable,
    rotate_vertical_to_horizontal_strip,
)
from mongolia_ocr.synth.writer import PreviewGalleryWriter, WebDatasetShardWriter
from mongolia_ocr.unicode_utils import MongolianCharset, normalize_mongolian, validate_mongolian

# JS executed inside Chromium to extract exact rendered line rects + DOM text
_EXTRACT_DOM_LINES_JS = r"""
() => {
  const results = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null);
  const mongRe = /[\u1800-\u18AF\uE200-\uE3FF]/;

  let node;
  while ((node = walker.nextNode())) {
    const raw = node.nodeValue || "";
    if (!mongRe.test(raw)) continue;

    const parent = node.parentElement;
    if (!parent) continue;
    const style = window.getComputedStyle(parent);
    if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) === 0) {
      continue;
    }

    const range = document.createRange();
    range.selectNodeContents(node);
    const rects = range.getClientRects();
    if (!rects || rects.length === 0) continue;

    // Single-line text nodes map 1:1 to a single tight bounding box
    if (rects.length === 1) {
      const r = rects[0];
      if (r.width >= 6 && r.height >= 16) {
        results.push({
          text: raw,
          x: r.x + window.scrollX,
          y: r.y + window.scrollY,
          width: r.width,
          height: r.height,
          writingMode: style.writingMode || "",
          fontFamily: style.fontFamily || "",
          fontSize: style.fontSize || ""
        });
      }
      continue;
    }

    // Multi-line wrapped text nodes: split by character range into exact per-line boxes!
    let start = 0;
    let curRect = null;
    const isVertical = (style.writingMode || "").includes("vertical");

    for (let i = 0; i < raw.length; i++) {
      range.setStart(node, i);
      range.setEnd(node, i + 1);
      const cr = range.getBoundingClientRect();
      if (cr.width === 0 && cr.height === 0) continue;

      if (curRect === null) {
        start = i;
        curRect = {
          left: cr.left, top: cr.top, right: cr.right, bottom: cr.bottom,
          anchor: isVertical ? cr.left : cr.top
        };
      } else {
        const sameLine = isVertical
          ? Math.abs(cr.left - curRect.anchor) <= Math.max(8, (curRect.right - curRect.left) * 0.75)
          : Math.abs(cr.top - curRect.anchor) <= Math.max(8, (curRect.bottom - curRect.top) * 0.75);

        if (sameLine) {
          curRect.left = Math.min(curRect.left, cr.left);
          curRect.top = Math.min(curRect.top, cr.top);
          curRect.right = Math.max(curRect.right, cr.right);
          curRect.bottom = Math.max(curRect.bottom, cr.bottom);
        } else {
          const piece = raw.slice(start, i);
          if (piece.trim().length > 0) {
            results.push({
              text: piece,
              x: curRect.left + window.scrollX,
              y: curRect.top + window.scrollY,
              width: curRect.right - curRect.left,
              height: curRect.bottom - curRect.top,
              writingMode: style.writingMode || "",
              fontFamily: style.fontFamily || "",
              fontSize: style.fontSize || ""
            });
          }
          start = i;
          curRect = {
            left: cr.left, top: cr.top, right: cr.right, bottom: cr.bottom,
            anchor: isVertical ? cr.left : cr.top
          };
        }
      }
    }
    if (curRect !== null) {
      const piece = raw.slice(start);
      if (piece.trim().length > 0) {
        results.push({
          text: piece,
          x: curRect.left + window.scrollX,
          y: curRect.top + window.scrollY,
          width: curRect.right - curRect.left,
          height: curRect.bottom - curRect.top,
          writingMode: style.writingMode || "",
          fontFamily: style.fontFamily || "",
          fontSize: style.fontSize || ""
        });
      }
    }
  }
  return results;
}
"""


def capture_urls(
    urls: list[str],
    output_dir: Path,
    *,
    min_chars: int = 4,
    min_ratio: float = 0.75,
    padding: int = 4,
    scale: float = 2.0,
    target_height: int = 48,
    apply_book_degrade: bool = False,
    save_debug_page: bool = True,
) -> dict[str, int]:
    """Visit URLs in Chromium, extract strict-Unicode Mongolian lines, and save aligned crops."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    charset = MongolianCharset.from_yaml()
    degrader = BookDegrader(seed=42) if apply_book_degrade else None
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "pages": 0,
        "accepted": 0,
        "rejected_pua": 0,
        "rejected_cyrillic": 0,
        "rejected_invalid_or_unsupported": 0,
        "rejected_short_or_nonvertical": 0,
    }
    preview_vertical: list[tuple[Image.Image, str]] = []

    with sync_playwright() as pw:
        launch_args = ["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"]
        try:
            browser = pw.chromium.launch(headless=True, args=launch_args)
        except PlaywrightError as first_err:
            exe = _detect_chromium_executable()
            if not exe:
                raise RuntimeError(
                    "Failed to launch Chromium (run `playwright install chromium && "
                    f"playwright install-deps chromium`): {first_err}"
                ) from first_err
            browser = pw.chromium.launch(headless=True, args=launch_args, executable_path=exe)

        context = browser.new_context(
            viewport={"width": 1440, "height": 1200},
            device_scale_factor=scale,
        )
        page = context.new_page()

        with WebDatasetShardWriter(output_dir / "shards", prefix="webcap") as writer:
            for page_idx, url in enumerate(urls):
                page.goto(url, wait_until="networkidle", timeout=30_000)
                page.evaluate("() => document.fonts.ready")
                stats["pages"] += 1

                items = page.evaluate(_EXTRACT_DOM_LINES_JS)
                png_bytes = page.screenshot(full_page=True, type="png")
                full_img = Image.open(BytesIO(png_bytes)).convert("RGB")
                debug_img = full_img.copy() if save_debug_page else None
                debug_draw = ImageDraw.Draw(debug_img) if debug_img is not None else None

                for item in items:
                    text = normalize_mongolian(item["text"])
                    if len(text) < min_chars:
                        stats["rejected_short_or_nonvertical"] += 1
                        continue

                    rep = validate_mongolian(
                        text, check_harmony=False, allowed_charset=charset.charset_set
                    )
                    if rep.has_pua:
                        stats["rejected_pua"] += 1
                        continue
                    if rep.has_cyrillic:
                        stats["rejected_cyrillic"] += 1
                        continue
                    if (not rep.is_strict_valid) or rep.mongolian_ratio < min_ratio:
                        stats["rejected_invalid_or_unsupported"] += 1
                        continue

                    x0 = max(0, round((item["x"] - padding) * scale))
                    y0 = max(0, round((item["y"] - padding) * scale))
                    x1 = min(full_img.width, round((item["x"] + item["width"] + padding) * scale))
                    y1 = min(full_img.height, round((item["y"] + item["height"] + padding) * scale))

                    # Ensure vertical aspect ratio (height > width) for vertical Mongolian lines
                    if (x1 - x0) < 8 or (y1 - y0) <= (x1 - x0):
                        stats["rejected_short_or_nonvertical"] += 1
                        continue

                    crop = full_img.crop((x0, y0, x1, y1))
                    if degrader is not None:
                        crop = degrader.degrade(crop)

                    strip = rotate_vertical_to_horizontal_strip(crop, target_height=target_height)
                    writer.write(
                        strip,
                        text,
                        metadata={
                            "source_url": url,
                            "writing_mode": item["writingMode"],
                            "font_family": item["fontFamily"],
                            "font_size": item["fontSize"],
                            "degraded": apply_book_degrade,
                        },
                    )
                    stats["accepted"] += 1
                    if len(preview_vertical) < 12:
                        preview_vertical.append((crop, f"p{page_idx + 1}"))
                    if debug_draw is not None:
                        debug_draw.rectangle([x0, y0, x1, y1], outline=(0, 180, 60), width=2)

                if debug_img is not None:
                    debug_img.save(output_dir / f"debug_page_{page_idx + 1:03d}.png")

        context.close()
        browser.close()

    if preview_vertical:
        PreviewGalleryWriter.save_vertical_book_sheet(
            preview_vertical, output_dir / "preview_web_crops.png"
        )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture strict-Unicode aligned (image, text) pairs from Mongolian webpages."
    )
    parser.add_argument("--url", action="append", default=[], help="Webpage URL (repeatable).")
    parser.add_argument("--url-file", type=Path, default=None, help="File with one URL per line.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/web_capture"))
    parser.add_argument("--min-chars", type=int, default=4)
    parser.add_argument("--degrade", action="store_true", help="Apply old-book degradation to crops.")
    args = parser.parse_args()

    urls = list(args.url)
    if args.url_file and args.url_file.exists():
        urls.extend(
            line.strip()
            for line in args.url_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    if not urls:
        raise SystemExit("ERROR: Provide at least one --url or --url-file.")

    stats = capture_urls(
        urls,
        args.output_dir,
        min_chars=args.min_chars,
        apply_book_degrade=args.degrade,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
