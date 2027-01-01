"""Playwright Chromium vertical (writing-mode: vertical-lr) Traditional Mongolian renderer.

Why Playwright/Chromium instead of PIL?
PIL/Pillow does not support OpenType Traditional Mongolian contextual shaping (isol/init/medi/fina),
FVS1-4, MVS, NNBSP suffix shaping, or vertical-lr layout. Chromium uses HarfBuzz + Skia natively,
producing 100% authentic Unicode 12.1+ book/newspaper typography at high throughput by batching
32–64 lines per browser render.

Important rendering invariants (verified empirically):
1. NEVER set CSS `font-feature-settings: "init" 1, "medi" 1, "fina" 1, "isol" 1` — forcing all
   four positional OpenType features simultaneously breaks HarfBuzz Mongolian contextual shaping!
2. Serve local verified `.ttf`/`.otf` fonts via Playwright `page.route("http://fonts.local/**")`
   so Chromium loads custom fonts from a real HTTP origin (avoiding `about:blank` PNA blocks and
   requiring zero TCP sockets).
3. Keep every rendered Mongolian text node 100% intact (NO `<span>` wrappers around NNBSP/MVS/FVS,
   which would split Chromium's HarfBuzz run and break case-suffix shaping!). For fonts built on
   the Inner Mongolia TMVS (`U+180E`) suffix shaper (such as GLT, Oyun, and Menk StdEx 8200),
   pass `font_suffix_separators` so `\u202f` is mapped to `\u180e` **only at render time** while
   `RenderedLine.text` (Ground Truth) remains strictly Unicode 12.1+ (`\u202f` NNBSP)!
"""

from __future__ import annotations

import html
import random
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from typing_extensions import Self

if TYPE_CHECKING:
    from playwright.sync_api import Route

_VIRTUAL_ORIGIN = "http://fonts.local"


def rotate_vertical_to_horizontal_strip(
    vertical_img: Image.Image,
    target_height: int = 48,
    max_width: int = 1536,
) -> Image.Image:
    """Rotate a vertical Traditional Mongolian line 90° CCW into a Left-to-Right strip.

    In Traditional Mongolian, letters flow Top -> Bottom.
    Rotating 90° counter-clockwise transforms Top -> Left and Bottom -> Right,
    matching standard horizontal sequence models while preserving exact aspect ratio.
    """
    horiz = vertical_img.rotate(90, expand=True)
    w, h = horiz.size
    if h <= 0 or w <= 0:
        return horiz
    scale = target_height / float(h)
    new_w = max(8, min(max_width, round(w * scale)))
    return horiz.resize((new_w, target_height), resample=Image.Resampling.BICUBIC)


@dataclass(frozen=True)
class RenderedLine:
    """Single rendered vertical Mongolian text line with metadata."""

    text: str
    vertical_image: Image.Image
    font_name: str
    font_path: str
    font_size: int


def _detect_chromium_executable() -> str | None:
    """Prefer system Chrome/Edge if Playwright Chromium isn't downloaded yet."""
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/google-chrome",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _format_mongolian_html(text: str, suffix_sep_code: str = "202F") -> str:
    """Format plain Unicode 12.1+ text for Chromium without splitting HarfBuzz shaping runs.

    Ground-truth text always keeps canonical NNBSP (U+202F) before case suffixes.
    Fonts that shape case suffixes via TMVS (U+180E) (e.g. GLT / Oyun / Menk StdEx 8200)
    receive U+180E solely in the render HTML so every case suffix (-un, -ün, -du, -tu, -u, -ü,
    -yin, -iyan) shapes identically to published Mongolian books without emitting `[NNB SP]` boxes.
    """
    render_text = text.replace("\u202f", "\u180e") if suffix_sep_code == "180E" else text
    return html.escape(render_text)


class VerticalLineRenderer:
    """Batched Playwright Chromium renderer for Traditional Mongolian vertical book/newspaper lines."""

    def __init__(
        self,
        font_paths: Sequence[str | Path],
        *,
        font_suffix_separators: dict[Path, str] | None = None,
        font_weights: Sequence[float] | None = None,
        font_size_range: tuple[int, int] = (26, 46),
        padding_x: int = 14,
        padding_y: int = 16,
        device_scale_factor: float = 1.5,
        seed: int = 42,
        executable_path: str | None = None,
    ) -> None:
        raw_pairs = [
            (Path(p).resolve(), (font_weights[i] if font_weights else 1.0))
            for i, p in enumerate(font_paths)
            if Path(p).exists()
        ]
        if not raw_pairs:
            raise ValueError("VerticalLineRenderer requires at least one existing font file.")
        self.font_paths = [p for p, _ in raw_pairs]
        self.font_weights = [w for _, w in raw_pairs]
        self.font_suffix_separators: dict[Path, str] = {
            Path(k).resolve(): v for k, v in (font_suffix_separators or {}).items()
        }
        self.font_size_range = font_size_range
        self.padding_x = padding_x
        self.padding_y = padding_y
        self.device_scale_factor = device_scale_factor
        self.rng = random.Random(seed)
        self.executable_path = executable_path

        self._font_key_by_path: dict[Path, str] = {
            fp: f"font_{i}{fp.suffix.lower()}" for i, fp in enumerate(self.font_paths)
        }
        self._font_path_by_key: dict[str, Path] = {
            k: fp for fp, k in self._font_key_by_path.items()
        }
        self._font_bytes_cache: dict[str, bytes] = {}
        self._current_html: str = "<!DOCTYPE html><html><body></body></html>"

        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None

    def _handle_route(self, route: Route) -> None:
        url = route.request.url
        if url.startswith(f"{_VIRTUAL_ORIGIN}/page"):
            route.fulfill(
                status=200,
                content_type="text/html; charset=utf-8",
                body=self._current_html,
            )
            return

        key = url.rsplit("/", 1)[-1].split("?", 1)[0]
        fp = self._font_path_by_key.get(key)
        if fp is None or not fp.exists():
            route.abort()
            return

        data = self._font_bytes_cache.get(key)
        if data is None:
            data = fp.read_bytes()
            self._font_bytes_cache[key] = data
        ctype = "font/otf" if fp.suffix.lower() == ".otf" else "font/ttf"
        route.fulfill(
            status=200,
            content_type=ctype,
            headers={"Access-Control-Allow-Origin": "*"},
            body=data,
        )

    def __enter__(self) -> Self:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()

        launch_kwargs: dict[str, object] = {
            "headless": True,
            "args": ["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"],
        }
        try:
            self._browser = self._playwright.chromium.launch(**launch_kwargs)
        except PlaywrightError as first_err:
            exe = self.executable_path or _detect_chromium_executable()
            if not exe:
                raise RuntimeError(
                    "Failed to launch Chromium (run `playwright install chromium && "
                    f"playwright install-deps chromium`): {first_err}"
                ) from first_err
            launch_kwargs["executable_path"] = exe
            self._browser = self._playwright.chromium.launch(**launch_kwargs)

        self._context = self._browser.new_context(
            viewport={"width": 2400, "height": 2200},
            device_scale_factor=self.device_scale_factor,
        )
        self._page = self._context.new_page()
        self._page.route(f"{_VIRTUAL_ORIGIN}/**", self._handle_route)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._context is not None:
            self._context.close()
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()

    def render_batch(
        self,
        texts: Sequence[str],
        *,
        font_overrides: Sequence[Path | None] | None = None,
    ) -> list[RenderedLine]:
        """Render a batch of vertical Mongolian text lines in a single Chromium layout pass."""
        if self._page is None:
            raise RuntimeError("Use VerticalLineRenderer inside a `with` context manager.")
        if not texts:
            return []

        chosen_fonts: list[Path] = []
        chosen_sizes: list[int] = []
        font_face_rules: dict[str, str] = {}

        for idx, _text in enumerate(texts):
            if font_overrides and idx < len(font_overrides) and font_overrides[idx] is not None:
                fp = Path(font_overrides[idx]).resolve()  # type: ignore[arg-type]
                if fp not in self._font_key_by_path:
                    key = f"override_{len(self._font_key_by_path)}{fp.suffix.lower()}"
                    self._font_key_by_path[fp] = key
                    self._font_path_by_key[key] = fp
            else:
                fp = self.rng.choices(self.font_paths, weights=self.font_weights, k=1)[0]
            chosen_fonts.append(fp)
            chosen_sizes.append(self.rng.randint(*self.font_size_range))

            key = self._font_key_by_path[fp]
            family = f"MongFont_{key.split('.')[0]}"
            if family not in font_face_rules:
                url = f"{_VIRTUAL_ORIGIN}/{key}"
                fmt = "opentype" if fp.suffix.lower() == ".otf" else "truetype"
                font_face_rules[family] = (
                    f"@font-face {{ font-family: '{family}'; src: url('{url}') format('{fmt}'); }}"
                )

        spans_html: list[str] = []
        for idx, (text, fp, fsize) in enumerate(zip(texts, chosen_fonts, chosen_sizes)):
            key = self._font_key_by_path[fp]
            family = f"MongFont_{key.split('.')[0]}"
            sep_code = self.font_suffix_separators.get(fp, "202F")
            rendered_text = _format_mongolian_html(text, suffix_sep_code=sep_code)
            spans_html.append(
                f'<div class="line-box" id="line-{idx}" '
                f"style=\"font-family: '{family}', 'Noto Sans Mongolian', sans-serif; "
                f'font-size: {fsize}px;">{rendered_text}</div>'
            )

        self._current_html = f"""<!DOCTYPE html>
<html lang="mn">
<head>
<meta charset="utf-8" />
<style>
{"".join(font_face_rules.values())}
html, body {{
  margin: 0;
  padding: 16px;
  background: #ffffff;
  color: #000000;
}}
#canvas {{
  display: flex;
  flex-direction: row;
  align-items: flex-start;
  gap: 24px;
  flex-wrap: nowrap;
}}
.line-box {{
  writing-mode: vertical-lr;
  -webkit-writing-mode: vertical-lr;
  white-space: nowrap;
  line-height: 1.35;
  padding: {self.padding_y}px {self.padding_x}px;
  background: #ffffff;
  color: #000000;
}}
</style>
</head>
<body>
<div id="canvas">{"".join(spans_html)}</div>
</body>
</html>"""

        self._page.goto(f"{_VIRTUAL_ORIGIN}/page", wait_until="networkidle")
        self._page.evaluate("() => document.fonts.ready")

        boxes = self._page.evaluate(
            """() => {
                const els = document.querySelectorAll('.line-box');
                return Array.from(els).map(el => {
                    const r = el.getBoundingClientRect();
                    return {x: r.x, y: r.y, width: r.width, height: r.height};
                });
            }"""
        )

        max_x = max(int(b["x"] + b["width"]) for b in boxes) + 32
        max_y = max(int(b["y"] + b["height"]) for b in boxes) + 32
        self._page.set_viewport_size(
            {"width": max(800, min(max_x, 12000)), "height": max(600, min(max_y, 8000))}
        )

        png_bytes = self._page.screenshot(full_page=True, type="png")
        full_img = Image.open(BytesIO(png_bytes)).convert("RGB")
        scale = self.device_scale_factor

        rendered: list[RenderedLine] = []
        for text, fp, fsize, box in zip(texts, chosen_fonts, chosen_sizes, boxes):
            x0 = max(0, round(box["x"] * scale))
            y0 = max(0, round(box["y"] * scale))
            x1 = min(full_img.width, round((box["x"] + box["width"]) * scale))
            y1 = min(full_img.height, round((box["y"] + box["height"]) * scale))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                continue
            crop = full_img.crop((x0, y0, x1, y1))
            rendered.append(
                RenderedLine(
                    text=text,
                    vertical_image=crop,
                    font_name=fp.stem,
                    font_path=str(fp),
                    font_size=fsize,
                )
            )
        return rendered

