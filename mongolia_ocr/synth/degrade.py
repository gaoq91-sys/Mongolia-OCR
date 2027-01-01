"""Realistic old-book & historical newspaper degradation pipeline for Mongolian OCR.

Simulates authentic scanning & historical print artifacts while preserving legible
Unicode glyph cues:
- Aged paper palettes (cream, yellowed vintage, gray newsprint) & subtle paper fiber grain
- Reverse-side bleed-through (mirrored low-opacity ghost text from back of thin newspaper pages)
- Lead-type ink spread (dilation) / faded thin strokes (erosion) & micro stroke dropout
- Book-spine uneven illumination gradients
- Subtle book-page sinusoidal curvature & scanner skew
- Optical defocus / down-up resolution loss, salt-and-pepper dust specks, and JPEG artifacts
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class BookDegradationConfig:
    """Hyperparameters controlling old-book & newspaper aging transforms."""

    clean_prob: float = 0.10
    paper_palettes: list[tuple[int, int, int]] = field(
        default_factory=lambda: [
            (250, 249, 246),
            (242, 235, 218),
            (228, 214, 184),
            (214, 198, 165),
            (222, 220, 213),
            (205, 201, 192),
        ]
    )
    ink_palettes: list[tuple[int, int, int]] = field(
        default_factory=lambda: [
            (18, 18, 20),
            (38, 36, 35),
            (58, 54, 50),
            (74, 66, 56),
        ]
    )
    paper_grain_prob: float = 0.85
    bleed_through_prob: float = 0.45
    bleed_through_alpha: tuple[float, float] = (0.05, 0.16)
    ink_morphology_prob: float = 0.55
    ink_dropout_prob: float = 0.35
    spine_shadow_prob: float = 0.50
    mild_curve_prob: float = 0.40
    mild_rotation_prob: float = 0.65
    max_rotation_deg: float = 2.2
    blur_prob: float = 0.50
    dust_speck_prob: float = 0.55
    jpeg_prob: float = 0.55
    jpeg_quality_range: tuple[int, int] = (48, 92)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> BookDegradationConfig:
        return cls(
            clean_prob=float(cfg.get("clean_prob", 0.10)),
            paper_palettes=[tuple(c) for c in cfg.get("paper_palettes", cls().paper_palettes)],
            ink_palettes=[tuple(c) for c in cfg.get("ink_palettes", cls().ink_palettes)],
            paper_grain_prob=float(cfg.get("paper_grain_prob", 0.85)),
            bleed_through_prob=float(cfg.get("bleed_through_prob", 0.45)),
            bleed_through_alpha=tuple(cfg.get("bleed_through_alpha", (0.05, 0.16))),
            ink_morphology_prob=float(cfg.get("ink_morphology_prob", 0.55)),
            ink_dropout_prob=float(cfg.get("ink_dropout_prob", 0.35)),
            spine_shadow_prob=float(cfg.get("spine_shadow_prob", 0.50)),
            mild_curve_prob=float(cfg.get("mild_curve_prob", 0.40)),
            mild_rotation_prob=float(cfg.get("mild_rotation_prob", 0.65)),
            max_rotation_deg=float(cfg.get("max_rotation_deg", 2.2)),
            blur_prob=float(cfg.get("blur_prob", 0.50)),
            dust_speck_prob=float(cfg.get("dust_speck_prob", 0.55)),
            jpeg_prob=float(cfg.get("jpeg_prob", 0.55)),
            jpeg_quality_range=tuple(cfg.get("jpeg_quality_range", (48, 92))),
        )


class BookDegrader:
    """Applies seeded, realistic old-book and newspaper degradations to clean rendered lines."""

    def __init__(self, config: BookDegradationConfig | None = None, seed: int = 42) -> None:
        self.cfg = config or BookDegradationConfig()
        self.rng = np.random.default_rng(seed)

    def _extract_ink_alpha(self, img_rgb: np.ndarray) -> np.ndarray:
        """Convert black-on-white rendered text into a [0, 1] ink density mask."""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.clip((255.0 - gray) / 255.0, 0.0, 1.0)

    def _apply_ink_morphology(self, ink: np.ndarray) -> np.ndarray:
        """Simulate lead-type ink thickening (spread) or thinning (faded/under-inked print)."""
        if self.rng.random() >= self.cfg.ink_morphology_prob:
            return ink

        ink_u8 = (ink * 255.0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        if self.rng.random() < 0.55:
            # Slight ink spread / bleed
            morphed = cv2.dilate(ink_u8, kernel, iterations=1)
            mix = float(self.rng.uniform(0.35, 0.85))
        else:
            # Slight under-inking / thin old lead-type strokes (gentle blend so dots don't vanish)
            morphed = cv2.erode(ink_u8, kernel, iterations=1)
            mix = float(self.rng.uniform(0.25, 0.65))
        blended = (1.0 - mix) * ink + mix * (morphed.astype(np.float32) / 255.0)
        return np.clip(blended, 0.0, 1.0)

    def _apply_ink_dropout(self, ink: np.ndarray) -> np.ndarray:
        """Create subtle micro-gaps / uneven ink density inside strokes (never obliterating glyphs)."""
        if self.rng.random() >= self.cfg.ink_dropout_prob:
            return ink
        h, w = ink.shape
        low_h = max(4, h // int(self.rng.integers(6, 14)))
        low_w = max(4, w // int(self.rng.integers(6, 14)))
        patch = self.rng.uniform(0.55, 1.05, size=(low_h, low_w)).astype(np.float32)
        mask = cv2.resize(patch, (w, h), interpolation=cv2.INTER_CUBIC)
        # Occasional tiny white speckles inside ink
        if self.rng.random() < 0.45:
            specks = self.rng.random(size=(h, w)) < 0.008
            mask[specks] *= float(self.rng.uniform(0.25, 0.6))
        return np.clip(ink * mask, 0.0, 1.0)

    def _make_paper_background(self, h: int, w: int) -> np.ndarray:
        """Synthesize aged book or newsprint paper background."""
        palette = self.cfg.paper_palettes[int(self.rng.integers(0, len(self.cfg.paper_palettes)))]
        jitter = self.rng.integers(-8, 9, size=3)
        base_color = np.clip(np.array(palette, dtype=np.float32) + jitter, 150, 255)
        bg = np.broadcast_to(base_color, (h, w, 3)).copy()

        if self.rng.random() < self.cfg.paper_grain_prob:
            # Coarse yellowing blotches
            ch = max(4, h // 18)
            cw = max(4, w // 18)
            coarse = self.rng.normal(0.0, float(self.rng.uniform(3.0, 9.0)), size=(ch, cw, 1))
            coarse = cv2.resize(coarse.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            if coarse.ndim == 2:
                coarse = coarse[:, :, None]
            # Fine paper fiber grain
            fine = self.rng.normal(0.0, float(self.rng.uniform(1.5, 4.5)), size=(h, w, 1)).astype(
                np.float32
            )
            bg = np.clip(bg + coarse + fine, 0.0, 255.0)
        return bg

    def _apply_bleed_through(
        self, bg: np.ndarray, ink: np.ndarray, ghost_ink: np.ndarray | None
    ) -> np.ndarray:
        """Overlay faint horizontally mirrored reverse-side print bleed-through onto paper."""
        if self.rng.random() >= self.cfg.bleed_through_prob:
            return bg
        h, w = ink.shape
        source = ghost_ink if ghost_ink is not None else ink
        # Resize or crop/tile ghost ink to match dimensions, then mirror horizontally
        if source.shape != (h, w):
            source = cv2.resize(source, (w, h), interpolation=cv2.INTER_LINEAR)
        ghost = cv2.flip(source, 1)
        # Random small offset so bleed-through doesn't align perfectly with foreground text
        shift_x = int(self.rng.integers(-max(2, w // 10), max(3, w // 10)))
        shift_y = int(self.rng.integers(-max(2, h // 8), max(3, h // 8)))
        ghost = np.roll(ghost, shift=(shift_y, shift_x), axis=(0, 1))
        ghost = cv2.GaussianBlur(ghost, (3, 3), sigmaX=0.8)

        alpha = float(self.rng.uniform(*self.cfg.bleed_through_alpha))
        bleed_color = np.array([75.0, 70.0, 62.0], dtype=np.float32)
        mask = (ghost * alpha)[:, :, None]
        return bg * (1.0 - mask) + bleed_color * mask

    def _apply_spine_shadow(self, img: np.ndarray) -> np.ndarray:
        """Apply smooth uneven illumination gradient typical of open scanned books."""
        if self.rng.random() >= self.cfg.spine_shadow_prob:
            return img
        h, w, _ = img.shape
        axis_vertical = bool(self.rng.random() < 0.65)
        strength = float(self.rng.uniform(0.08, 0.28))
        if axis_vertical:
            t = np.linspace(0.0, 1.0, h, dtype=np.float32)
            if self.rng.random() < 0.5:
                t = 1.0 - t
            shade = 1.0 - strength * (t**2)[:, None, None]
        else:
            t = np.linspace(0.0, 1.0, w, dtype=np.float32)
            if self.rng.random() < 0.5:
                t = 1.0 - t
            shade = 1.0 - strength * (t**2)[None, :, None]
        return np.clip(img * shade, 0.0, 255.0)

    def _apply_mild_geometry(self, img: np.ndarray, border_val: tuple[int, int, int]) -> np.ndarray:
        """Apply subtle book-page curvature and slight scan skew."""
        h, w, _ = img.shape
        out = img

        # Gentle sinusoidal curvature along the long axis (simulating bent book page)
        if self.rng.random() < self.cfg.mild_curve_prob and max(h, w) >= 40:
            amp = float(self.rng.uniform(1.0, min(4.0, min(h, w) * 0.08)))
            phase = float(self.rng.uniform(0.0, np.pi))
            grid_y, grid_x = np.indices((h, w), dtype=np.float32)
            if h >= w:
                # Vertical line: gentle horizontal wave along y
                offset_x = amp * np.sin(np.pi * grid_y / max(1, h) + phase)
                map_x = grid_x + offset_x
                map_y = grid_y
            else:
                # Horizontal line: gentle vertical wave along x
                offset_y = amp * np.sin(np.pi * grid_x / max(1, w) + phase)
                map_x = grid_x
                map_y = grid_y + offset_y
            out = cv2.remap(
                out,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_val,
            )

        # Tiny scan tilt
        if self.rng.random() < self.cfg.mild_rotation_prob:
            angle = float(self.rng.uniform(-self.cfg.max_rotation_deg, self.cfg.max_rotation_deg))
            center = (w / 2.0, h / 2.0)
            rot_m = cv2.getRotationMatrix2D(center, angle, 1.0)
            out = cv2.warpAffine(
                out,
                rot_m,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_val,
            )

        return out

    def _apply_scanner_optics(self, img: np.ndarray) -> np.ndarray:
        """Simulate scanner defocus, resolution drop, dust specks, and JPEG compression."""
        out = img.astype(np.uint8)
        h, w, _ = out.shape

        # Dust specks (tiny dark dots / faint paper spots)
        if self.rng.random() < self.cfg.dust_speck_prob:
            num_specks = int(self.rng.integers(2, max(4, (h * w) // 2500 + 3)))
            ys = self.rng.integers(0, h, size=num_specks)
            xs = self.rng.integers(0, w, size=num_specks)
            for y, x in zip(ys, xs):
                val = int(self.rng.integers(35, 130))
                radius = int(self.rng.choice([1, 1, 2]))
                cv2.circle(out, (int(x), int(y)), radius, (val, val, val), -1)

        # Optical blur or downscale-upscale softness
        if self.rng.random() < self.cfg.blur_prob:
            if self.rng.random() < 0.55:
                sigma = float(self.rng.uniform(0.35, 1.05))
                out = cv2.GaussianBlur(out, (3, 3), sigmaX=sigma)
            else:
                scale = float(self.rng.uniform(0.55, 0.85))
                dw, dh = max(8, int(w * scale)), max(8, int(h * scale))
                small = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
                out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        # JPEG scan compression artifacts
        if self.rng.random() < self.cfg.jpeg_prob:
            q = int(self.rng.integers(self.cfg.jpeg_quality_range[0], self.cfg.jpeg_quality_range[1]))
            buf = BytesIO()
            Image.fromarray(out).save(buf, format="JPEG", quality=q)
            buf.seek(0)
            out = np.array(Image.open(buf).convert("RGB"))

        return out

    def degrade(
        self,
        clean_image: Image.Image,
        *,
        ghost_image: Image.Image | None = None,
        force_degrade: bool = False,
    ) -> Image.Image:
        """Transform a clean black-on-white rendered text line into an aged book/newspaper scan."""
        rgb = np.array(clean_image.convert("RGB"))
        if (not force_degrade) and (self.rng.random() < self.cfg.clean_prob):
            # Keep ~10% near-clean modern crisp book print (only tiny JPEG/noise variation)
            return clean_image.convert("RGB")

        h, w, _ = rgb.shape
        ink = self._extract_ink_alpha(rgb)
        ink = self._apply_ink_morphology(ink)
        ink = self._apply_ink_dropout(ink)

        bg = self._make_paper_background(h, w)
        ghost_ink = (
            self._extract_ink_alpha(np.array(ghost_image.convert("RGB")))
            if ghost_image is not None
            else None
        )
        bg = self._apply_bleed_through(bg, ink, ghost_ink)

        ink_palette = self.cfg.ink_palettes[int(self.rng.integers(0, len(self.cfg.ink_palettes)))]
        ink_color = np.array(ink_palette, dtype=np.float32)[None, None, :]
        ink_mask = ink[:, :, None]

        # Alpha-composite aged ink onto aged paper
        composed = bg * (1.0 - ink_mask) + ink_color * ink_mask
        composed = self._apply_spine_shadow(composed)

        border_rgb = tuple(int(v) for v in np.median(bg.reshape(-1, 3), axis=0))
        composed = self._apply_mild_geometry(composed, border_val=border_rgb)
        final_u8 = self._apply_scanner_optics(composed)
        return Image.fromarray(final_u8, mode="RGB")
