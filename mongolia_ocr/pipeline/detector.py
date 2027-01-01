"""Vertical Traditional Mongolian text-line detector & Left-to-Right column reading-order sorter.

Tailored specifically for scanned Mongolian books and historical newspapers:
- Handles yellowed/aged paper, uneven spine illumination, and mild global skew.
- Detects vertical columns without hard-binarizing the cropped RGB recognition image.
- Sorts columns in authentic Traditional Mongolian reading order:
  multi-tier sections Top -> Bottom, columns strictly Left -> Right, split segments Top -> Bottom.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DetectedLine:
    """Detected vertical text line region on a page (coordinates in original page pixels)."""

    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    polygon: list[tuple[int, int]]   # 4-point contour [(x, y), ...]
    reading_order: int = 0
    band_index: int = 0

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def center_x(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def center_y(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])


def sort_mongolian_reading_order(lines: list[DetectedLine]) -> list[DetectedLine]:
    """Sort vertical Mongolian text lines into authentic reading order.

    1. Group lines into horizontal bands/sections (for multi-tier newspaper layouts where an upper
       story block sits strictly above a lower story block without vertical overlap).
    2. Order bands Top -> Bottom.
    3. Within each band, cluster segments belonging to the same vertical column (overlapping X),
       order columns strictly Left -> Right, and within a column order Top -> Bottom.
    """
    if not lines:
        return []

    # Sort initially by top y0 to discover non-overlapping horizontal tiers/bands
    by_top = sorted(lines, key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    bands: list[list[DetectedLine]] = []
    band_y1: list[int] = []

    for ln in by_top:
        placed = False
        for b_idx, cur_y1 in enumerate(band_y1):
            # If line starts above (or barely below) the bottom of an existing band, same band
            if ln.bbox[1] < cur_y1 - min(12, ln.height * 0.15):
                bands[b_idx].append(ln)
                band_y1[b_idx] = max(cur_y1, ln.bbox[3])
                placed = True
                break
        if not placed:
            bands.append([ln])
            band_y1.append(ln.bbox[3])

    ordered: list[DetectedLine] = []
    order_idx = 0
    for b_idx, band in enumerate(bands):
        # Cluster segments in the same vertical column by horizontal overlap
        band_sorted_x = sorted(band, key=lambda ln: (ln.center_x, ln.bbox[1]))
        columns: list[list[DetectedLine]] = []
        col_bounds: list[tuple[int, int]] = []

        for ln in band_sorted_x:
            matched_col = -1
            for c_idx, (cx0, cx1) in enumerate(col_bounds):
                overlap = min(ln.bbox[2], cx1) - max(ln.bbox[0], cx0)
                min_w = max(1, min(ln.width, cx1 - cx0))
                if overlap >= 0.45 * min_w:
                    matched_col = c_idx
                    break
            if matched_col >= 0:
                columns[matched_col].append(ln)
                cx0, cx1 = col_bounds[matched_col]
                col_bounds[matched_col] = (min(cx0, ln.bbox[0]), max(cx1, ln.bbox[2]))
            else:
                columns.append([ln])
                col_bounds.append((ln.bbox[0], ln.bbox[2]))

        # Columns Left -> Right; segments inside a column Top -> Bottom
        for col in columns:
            col.sort(key=lambda ln: ln.bbox[1])
            for ln in col:
                ordered.append(
                    DetectedLine(
                        bbox=ln.bbox,
                        polygon=ln.polygon,
                        reading_order=order_idx,
                        band_index=b_idx,
                    )
                )
                order_idx += 1

    return ordered


class MorphProjectionDetector:
    """Zero-weight vertical Mongolian book/newspaper column detector.

    Uses illumination-leveled adaptive thresholding + vertical morphological bridging to group
    word segments into crisp vertical lines while keeping adjacent left/right columns separated.
    """

    def __init__(
        self,
        *,
        pad_x: int = 5,
        pad_y: int = 8,
        min_line_height: int = 28,
        min_line_width: int = 8,
        max_width_height_ratio: float = 0.85,
        auto_deskew: bool = True,
    ) -> None:
        self.pad_x = pad_x
        self.pad_y = pad_y
        self.min_line_height = min_line_height
        self.min_line_width = min_line_width
        self.max_width_height_ratio = max_width_height_ratio
        self.auto_deskew = auto_deskew

    @staticmethod
    def _build_ink_mask(img_rgb: np.ndarray) -> np.ndarray:
        """Create a clean binary ink mask (ink=255, background=0) robust to yellowed book scans."""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # Illumination leveling via large morphological background estimate
        bg_kernel = max(31, (min(gray.shape) // 18) | 1)
        bg = cv2.GaussianBlur(gray, (bg_kernel, bg_kernel), 0)
        norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)

        # Adaptive threshold isolates foreground strokes while ignoring mild bleed-through
        mask = cv2.adaptiveThreshold(
            norm,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=31,
            C=14,
        )
        # Suppress faint reverse-side bleed-through when foreground ink has strong contrast
        page_norm_contrast = 255.0 - float(np.percentile(norm, 2))
        if page_norm_contrast >= 100.0:
            min_ink_drop = max(24.0, page_norm_contrast * 0.28)
            mask[(255.0 - norm.astype(np.float32)) < min_ink_drop] = 0

        # Remove isolated 1px dust specks
        clean_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, clean_k)
        return mask

    @staticmethod
    def estimate_skew_angle(mask: np.ndarray, max_angle: float = 5.0, step: float = 0.5) -> float:
        """Estimate page skew by maximizing variance of the vertical projection profile."""
        h, w = mask.shape
        scale = min(1.0, 900.0 / max(h, w))
        small = cv2.resize(mask, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape
        center = (sw / 2.0, sh / 2.0)

        best_angle = 0.0
        best_score = -1.0
        angles = np.arange(-max_angle, max_angle + 1e-6, step)
        for ang in angles:
            rot_m = cv2.getRotationMatrix2D(center, float(ang), 1.0)
            rotated = cv2.warpAffine(small, rot_m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
            proj = rotated.sum(axis=0, dtype=np.float64)
            score = float(np.var(proj))
            if score > best_score:
                best_score = score
                best_angle = float(ang)
        return best_angle

    @staticmethod
    def _estimate_char_width(mask: np.ndarray) -> int:
        """Estimate median horizontal thickness of Mongolian words on the page."""
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        widths = [
            int(stats[i, cv2.CC_STAT_WIDTH])
            for i in range(1, num_labels)
            if 6 <= stats[i, cv2.CC_STAT_WIDTH] <= mask.shape[1] * 0.12
            and stats[i, cv2.CC_STAT_HEIGHT] >= 14
        ]
        if not widths:
            return 22
        return max(12, int(np.median(widths)))

    @staticmethod
    def _detect_border_masks(mask: np.ndarray, est_cw: int) -> tuple[np.ndarray, np.ndarray]:
        """Detect solid & decorative horizontal borders (chain/floral/dotted rules) and solid vertical rules.

        Returns:
            border_mask: binary uint8 mask of border pixels to subtract from text_mask
            erase_rgb_mask: boolean mask (slightly dilated) to paint over with paper color in RGB
        """
        h, w = mask.shape
        border_mask = np.zeros((h, w), dtype=np.uint8)
        erase_rgb = np.zeros((h, w), dtype=bool)

        # 1. Solid horizontal ruling lines
        h_rule_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(48, w // 4), 1))
        h_solid = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_rule_k)
        if np.any(h_solid):
            border_mask = cv2.bitwise_or(border_mask, h_solid)
            erase_rgb |= cv2.dilate(h_solid, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))) > 0

        # 2. Decorative repeating horizontal borders (chain links, dots, waves, floral/Ulzii frames)
        gap_k = max(12, min(24, int(est_cw * 0.9)))
        h_closed = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gap_k, 9))
        )
        long_k = max(64, w // 4)
        deco_open = cv2.morphologyEx(
            h_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (long_k, 1))
        )
        num_d, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(deco_open, connectivity=8)
        deco_bands: list[tuple[int, int]] = []
        deco_mask = np.zeros((h, w), dtype=np.uint8)
        max_deco_h = max(36, int(est_cw * 2.2))
        for i in range(1, num_d):
            _, by, bw, bh, _ = d_stats[i]
            if bw >= long_k and bh <= max_deco_h and (bw / max(1, bh)) >= 5.5:
                deco_mask[d_labels == i] = 255
                deco_bands.append((int(by), int(by + bh)))

        if deco_bands:
            # Map decorative bands back onto actual foreground mask pixels + small isolated chain motifs
            # sitting strictly inside the exact same horizontal border strip across the full page width.
            dil_deco = cv2.dilate(deco_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 11)))
            border_mask = cv2.bitwise_or(border_mask, cv2.bitwise_and(mask, dil_deco))
            erase_rgb |= dil_deco > 0

            num_m, m_labels, m_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            max_motif_h = max(20, int(est_cw * 1.4))
            for i in range(1, num_m):
                mx, my, mw, mh, _ = m_stats[i]
                if mh > max_motif_h:
                    continue
                my1 = my + mh
                for by0, by1 in deco_bands:
                    # Wider tolerance for top/bottom outer page borders to absorb 0.2-0.4 deg residual tilt
                    is_outer = by0 < int(h * 0.12) or by1 > int(h * 0.88)
                    tol = 18 if is_outer else 10
                    if my >= (by0 - tol) and my1 <= (by1 + tol):
                        cc_hit = m_labels == i
                        border_mask[cc_hit] = 255
                        y_e0 = max(0, my - 3)
                        y_e1 = min(h, my1 + 3)
                        x_e0 = max(0, mx - 2)
                        x_e1 = min(w, mx + mw + 2)
                        erase_rgb[y_e0:y_e1, x_e0:x_e1] = True
                        break

        # 3. Thin standalone vertical border rules (book page side frames — whole-CC check only
        # so we NEVER carve out the vertical backbone spine of a Mongolian text column!)
        v_len = max(80, h // 3)
        num_v, v_labels, v_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_v_w = max(6, est_cw // 3)
        v_clean = np.zeros((h, w), dtype=np.uint8)
        for i in range(1, num_v):
            _, _, vw, vh, _ = v_stats[i]
            if vw <= max_v_w and vh >= v_len and (vh / max(1, vw)) >= 18.0:
                v_clean[v_labels == i] = 255
        if np.any(v_clean):
            border_mask = cv2.bitwise_or(border_mask, v_clean)
            erase_rgb |= (
                cv2.dilate(v_clean, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))) > 0
            )

        return border_mask, erase_rgb

    @staticmethod
    def _remove_large_graphic_components(text_mask: np.ndarray, est_cw: int) -> np.ndarray:
        """Remove giant connected non-text artwork/illustrations/seals/frames before vertical bridging."""
        num, labels, stats, _ = cv2.connectedComponentsWithStats(text_mask, connectivity=8)
        min_gfx_w = max(90, int(est_cw * 3.8))
        min_gfx_h = max(60, int(est_cw * 2.5))
        cleaned = text_mask.copy()
        for i in range(1, num):
            _, _, cw, ch, _ = stats[i]
            if cw >= min_gfx_w and ch >= min_gfx_h:
                cleaned[labels == i] = 0
        return cleaned

    @staticmethod
    def _detect_isolated_footer_pagenum(
        text_mask: np.ndarray, est_cw: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Detect isolated horizontal page numbers sitting alone in the bottom margin.

        Requires a clean full-width empty horizontal band separating ALL main vertical columns
        above from a small, horizontally oriented (`w > h`) footer number below, so real text
        columns and rotated vertical chapter numbers are never touched.
        """
        h, w = text_mask.shape
        footer_mask = np.zeros((h, w), dtype=np.uint8)
        footer_rgb = np.zeros((h, w), dtype=bool)
        if h < 120:
            return footer_mask, footer_rgb

        row_ink = (text_mask > 0).sum(axis=1)
        start_y = int(h * 0.84)
        min_gap = max(10, int(est_cw * 0.8))

        # Walk upward from bottom edge to find the bottom-most non-empty horizontal band
        nz = np.where(row_ink[start_y:] > 2)[0]
        if len(nz) == 0:
            return footer_mask, footer_rgb

        fy1 = start_y + int(nz[-1]) + 1
        fy0 = fy1 - 1
        while fy0 > start_y and row_ink[fy0 - 1] > 2:
            fy0 -= 1
        fh = fy1 - fy0
        if not (6 <= fh <= max(26, int(est_cw * 1.4))):
            return footer_mask, footer_rgb

        # Require a clean full-width empty gap immediately above this bottom band
        gap_top = max(0, fy0 - min_gap)
        if (fy0 - gap_top) < min_gap or int(row_ink[gap_top:fy0].max()) > 2:
            return footer_mask, footer_rgb

        band_slice = text_mask[fy0:fy1, :]
        xs = np.where(band_slice.sum(axis=0) > 0)[0]
        if len(xs) == 0:
            return footer_mask, footer_rgb
        fx0, fx1 = int(xs[0]), int(xs[-1]) + 1
        fw = fx1 - fx0
        if fw >= fh * 1.25 and fw <= max(100, int(est_cw * 4.5)):
            footer_mask[fy0:fy1, fx0:fx1] = text_mask[fy0:fy1, fx0:fx1]
            y_e0, y_e1 = max(0, fy0 - 3), min(h, fy1 + 3)
            x_e0, x_e1 = max(0, fx0 - 3), min(w, fx1 + 3)
            footer_rgb[y_e0:y_e1, x_e0:x_e1] = True
        return footer_mask, footer_rgb

    def detect(self, image: Image.Image) -> tuple[Image.Image, list[DetectedLine], float]:
        """Detect vertical Mongolian text lines on a page image.

        Returns:
            deskewed_image: RGB image (rotated by skew_angle if auto_deskew is enabled)
            lines: Reading-order-sorted list of DetectedLine objects
            skew_angle: Applied global deskew angle in degrees
        """
        rgb = np.array(image.convert("RGB"))
        mask = self._build_ink_mask(rgb)

        skew_angle = 0.0
        if self.auto_deskew:
            skew_angle = self.estimate_skew_angle(mask)
            if abs(skew_angle) >= 0.5:
                h, w = rgb.shape[:2]
                rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew_angle, 1.0)
                border_rgb = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))
                rgb = cv2.warpAffine(
                    rgb,
                    rot_m,
                    (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=border_rgb,
                )
                mask = self._build_ink_mask(rgb)

        h, w = mask.shape
        est_cw = self._estimate_char_width(mask)

        # Remove solid & decorative borders (chain/floral/dotted rules, book header/footer lines,
        # side frame lines, screenshot borders & drop shadows) from BOTH text_mask AND cropped RGB
        # so ornamental borders are never misread as leading '1'/';'/'᠄'/'《' characters!
        border_mask, erase_mask = self._detect_border_masks(mask, est_cw)
        text_mask = cv2.subtract(mask, border_mask)
        text_mask = self._remove_large_graphic_components(text_mask, est_cw)
        footer_mask, footer_rgb = self._detect_isolated_footer_pagenum(text_mask, est_cw)
        if np.any(footer_mask):
            text_mask = cv2.subtract(text_mask, footer_mask)
            erase_mask |= footer_rgb

        gray_rgb = rgb.mean(axis=2)
        bg_level = float(np.percentile(gray_rgb, 88))
        page_ink_contrast = max(0.0, bg_level - float(np.percentile(gray_rgb, 2)))
        bg_mask = gray_rgb >= bg_level
        paper_rgb = np.array(
            [int(np.median(rgb[:, :, c][bg_mask])) for c in range(3)]
            if bg_mask.any()
            else [255, 255, 255],
            dtype=np.uint8,
        )

        # Also catch faint gray screenshot/scan border shadows within 12px of top/bottom image edges
        edge_band = min(12, h // 10)
        edge_shadow_rows = np.zeros(h, dtype=bool)
        for y_idx in list(range(edge_band)) + list(range(max(edge_band, h - edge_band), h)):
            row_dark_frac = float(np.mean(gray_rgb[y_idx] < (bg_level - 4.0)))
            if row_dark_frac >= 0.45:
                edge_shadow_rows[y_idx] = True

        if np.any(erase_mask) or np.any(edge_shadow_rows):
            if np.any(edge_shadow_rows):
                erase_mask[edge_shadow_rows, :] = True
                text_mask[edge_shadow_rows, :] = 0
            rgb = rgb.copy()
            rgb[erase_mask] = paper_rgb

        # Re-estimate true Mongolian character width AFTER erasing decorative borders & graphics
        # so hundreds of tiny chain-border motifs never skew est_cw / v_bridge / h_bridge!
        est_cw = self._estimate_char_width(text_mask)

        # Bridge word spaces vertically WITHOUT merging adjacent left/right columns!
        v_bridge = max(24, min(int(est_cw * 2.5), max(48, h // 9)))
        h_bridge = max(2, min(6, est_cw // 5))
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (h_bridge, v_bridge))
        bridged = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, close_k)

        contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_lines: list[DetectedLine] = []
        min_box_contrast = max(28.0, page_ink_contrast * 0.38)

        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh < self.min_line_height or bw < self.min_line_width:
                continue
            # Reject wide horizontal non-text bands (illustrations, horizontal borders)
            if (bw / float(bh)) > self.max_width_height_ratio and bw > est_cw * 3.5:
                continue
            # Reject tiny isolated noise dots
            if cv2.contourArea(cnt) < (self.min_line_width * self.min_line_height * 0.25):
                continue

            # If a detected blob accidentally merged 2+ columns (unusually wide), split via vertical projection
            sub_boxes = self._split_wide_column_if_needed(text_mask, x, y, bw, bh, est_cw)
            for sx0, sy0, sx1, sy1 in sub_boxes:
                sub_w = sx1 - sx0
                sub_h = sy1 - sy0
                # Reject unsplit wide graphic blobs (seals, emblems, illustrations)
                if sub_w > max(85, int(est_cw * 3.2)) and (sub_w / max(1, sub_h)) > 0.45:
                    continue
                # Filter out phantom dust-speck & faint reverse-side bleed-through boxes:
                # real text columns always have genuine dark ink density & vertical coverage.
                sub_mask = text_mask[sy0:sy1, sx0:sx1]
                sub_area = max(1, sub_w * sub_h)
                ink_px = int((sub_mask > 0).sum())
                ink_fill = ink_px / float(sub_area)
                row_cov = float((sub_mask.sum(axis=1) > 0).mean()) if (sy1 > sy0) else 0.0
                if ink_px < 60 or ink_fill < 0.035 or row_cov < 0.25:
                    continue
                sub_gray = gray_rgb[sy0:sy1, sx0:sx1]
                if sub_gray.size > 0 and (bg_level - float(np.percentile(sub_gray, 5))) < min_box_contrast:
                    continue

                px0 = max(0, sx0 - self.pad_x)
                py0 = max(0, sy0 - self.pad_y)
                px1 = min(w, sx1 + self.pad_x)
                py1 = min(h, sy1 + self.pad_y)
                poly = [(px0, py0), (px1, py0), (px1, py1), (px0, py1)]
                raw_lines.append(DetectedLine(bbox=(px0, py0, px1, py1), polygon=poly))

        sorted_lines = sort_mongolian_reading_order(raw_lines)
        merged_lines = self._merge_same_column_fragments(
            sorted_lines, max_gap_y=max(42, int(est_cw * 2.8))
        )
        return Image.fromarray(rgb, mode="RGB"), merged_lines, skew_angle

    @staticmethod
    def _merge_same_column_fragments(
        sorted_lines: list[DetectedLine],
        *,
        max_gap_y: int = 48,
    ) -> list[DetectedLine]:
        """Re-merge vertically adjacent fragments of the same column split by wide punctuation gaps."""
        if len(sorted_lines) <= 1:
            return sorted_lines

        merged: list[DetectedLine] = []
        for ln in sorted_lines:
            if merged:
                prev = merged[-1]
                px0, py0, px1, py1 = prev.bbox
                x0, y0, x1, y1 = ln.bbox
                overlap = min(x1, px1) - max(x0, px0)
                min_w = max(1, min(x1 - x0, px1 - px0))
                if (
                    prev.band_index == ln.band_index
                    and overlap >= 0.45 * min_w
                    and -12 <= (y0 - py1) <= max_gap_y
                ):
                    nx0, ny0, nx1, ny1 = min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1)
                    merged[-1] = DetectedLine(
                        bbox=(nx0, ny0, nx1, ny1),
                        polygon=[(nx0, ny0), (nx1, ny0), (nx1, ny1), (nx0, ny1)],
                        reading_order=prev.reading_order,
                        band_index=prev.band_index,
                    )
                    continue
            merged.append(
                DetectedLine(
                    bbox=ln.bbox,
                    polygon=ln.polygon,
                    reading_order=len(merged),
                    band_index=ln.band_index,
                )
            )
        return merged

    def _split_wide_column_if_needed(
        self,
        text_mask: np.ndarray,
        x: int,
        y: int,
        bw: int,
        bh: int,
        est_cw: int,
    ) -> list[tuple[int, int, int, int]]:
        """Split accidentally merged neighboring vertical columns using vertical projection valleys."""
        if bw <= int(est_cw * 2.4):
            return [(x, y, x + bw, y + bh)]

        roi = text_mask[y : y + bh, x : x + bw]
        proj = roi.sum(axis=0) / 255.0
        # Smooth slightly to ignore single-pixel teeth gaps inside a single column
        kernel_w = max(3, min(7, est_cw // 4) | 1)
        smooth = np.convolve(proj, np.ones(kernel_w) / kernel_w, mode="same")
        thresh = max(1.0, float(np.max(smooth)) * 0.06)

        in_col = smooth > thresh
        segments: list[tuple[int, int, int, int]] = []
        start: int | None = None
        for col_i, active in enumerate(in_col):
            if active and start is None:
                start = col_i
            elif (not active) and start is not None:
                if (col_i - start) >= self.min_line_width:
                    sub_roi = roi[:, start:col_i]
                    ys = np.where(sub_roi.sum(axis=1) > 0)[0]
                    if len(ys) > 0 and (int(ys[-1]) - int(ys[0]) + 1) >= self.min_line_height:
                        segments.append((x + start, y + int(ys[0]), x + col_i, y + int(ys[-1]) + 1))
                start = None
        if start is not None and (bw - start) >= self.min_line_width:
            sub_roi = roi[:, start:bw]
            ys = np.where(sub_roi.sum(axis=1) > 0)[0]
            if len(ys) > 0 and (int(ys[-1]) - int(ys[0]) + 1) >= self.min_line_height:
                segments.append((x + start, y + int(ys[0]), x + bw, y + int(ys[-1]) + 1))

        return segments if segments else [(x, y, x + bw, y + bh)]
