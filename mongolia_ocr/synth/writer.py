"""WebDataset (.tar shard) and visual contact-sheet preview writers for Mongolia-OCR."""

from __future__ import annotations

import json
import tarfile
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from typing_extensions import Self


class WebDatasetShardWriter:
    """Writes `(image, strict_unicode_text, metadata)` tuples into sharded `.tar` files.

    WebDataset `.tar` shards stream sequentially at full speed on Google Colab, Google Drive,
    HuggingFace Hub, and AutoDL without millions of slow small-file stat() calls.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        prefix: str = "train",
        samples_per_shard: int = 5000,
        image_format: str = "png",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.samples_per_shard = samples_per_shard
        self.image_format = image_format.lower()

        self._shard_idx = 0
        self._in_shard_count = 0
        self._total_count = 0
        self._tar: tarfile.TarFile | None = None
        self.shard_paths: list[Path] = []

    def _open_next_shard(self) -> None:
        if self._tar is not None:
            self._tar.close()
        shard_path = self.output_dir / f"{self.prefix}-{self._shard_idx:06d}.tar"
        self._tar = tarfile.open(shard_path, "w")  # noqa: SIM115
        self.shard_paths.append(shard_path)
        self._shard_idx += 1
        self._in_shard_count = 0

    def _add_bytes(self, name: str, data: bytes) -> None:
        assert self._tar is not None
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        self._tar.addfile(info, BytesIO(data))

    def write(
        self,
        image: Image.Image,
        text: str,
        metadata: dict[str, Any] | None = None,
        *,
        key: str | None = None,
    ) -> str:
        """Write one sample (`{key}.png`, `{key}.txt`, `{key}.json`) into the current shard."""
        if self._tar is None or self._in_shard_count >= self.samples_per_shard:
            self._open_next_shard()

        sample_key = key or f"{self._total_count:08d}"

        img_buf = BytesIO()
        pil_fmt = "JPEG" if self.image_format in {"jpg", "jpeg"} else "PNG"
        image.save(img_buf, format=pil_fmt)
        self._add_bytes(f"{sample_key}.{self.image_format}", img_buf.getvalue())
        self._add_bytes(f"{sample_key}.txt", text.encode("utf-8"))

        meta = dict(metadata or {})
        meta.setdefault("width", image.width)
        meta.setdefault("height", image.height)
        meta.setdefault("num_chars", len(text))
        self._add_bytes(
            f"{sample_key}.json",
            json.dumps(meta, ensure_ascii=False).encode("utf-8"),
        )

        self._in_shard_count += 1
        self._total_count += 1
        return sample_key

    @property
    def total_written(self) -> int:
        return self._total_count

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class PreviewGalleryWriter:
    """Creates crisp side-by-side contact sheets (vertical book columns & horizontal strips)."""

    @staticmethod
    def save_vertical_book_sheet(
        samples: list[tuple[Image.Image, str]],
        output_path: str | Path,
        *,
        gap: int = 18,
        margin: int = 24,
        bg_color: tuple[int, int, int] = (245, 243, 238),
    ) -> Path:
        """Arrange degraded vertical lines left-to-right like an authentic Mongolian book page."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not samples:
            raise ValueError("Cannot build preview sheet from empty sample list.")

        label_h = 24
        total_w = margin * 2 + sum(im.width for im, _ in samples) + gap * (len(samples) - 1)
        max_h = max(im.height for im, _ in samples)
        total_h = margin * 2 + label_h + max_h

        canvas = Image.new("RGB", (total_w, total_h), bg_color)
        draw = ImageDraw.Draw(canvas)
        x = margin
        for idx, (im, label) in enumerate(samples):
            draw.text((x, margin), f"#{idx + 1} {label[:14]}", fill=(70, 65, 60))
            canvas.paste(im, (x, margin + label_h))
            x += im.width + gap

        canvas.save(out_path)
        return out_path

    @staticmethod
    def save_horizontal_strip_sheet(
        strips: list[tuple[Image.Image, str]],
        output_path: str | Path,
        *,
        gap: int = 14,
        margin: int = 20,
    ) -> Path:
        """Stack 90°-CCW-rotated model input strips vertically for quick visual inspection."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not strips:
            raise ValueError("Cannot build strip sheet from empty list.")

        label_w = 210
        max_w = max(im.width for im, _ in strips)
        total_w = margin * 2 + label_w + max_w
        total_h = margin * 2 + sum(im.height for im, _ in strips) + gap * (len(strips) - 1)

        canvas = Image.new("RGB", (total_w, total_h), (248, 248, 248))
        draw = ImageDraw.Draw(canvas)
        y = margin
        for idx, (im, label) in enumerate(strips):
            draw.text((margin, y + 14), f"#{idx + 1} {label[:24]}", fill=(40, 40, 40))
            canvas.paste(im, (margin + label_w, y))
            y += im.height + gap

        canvas.save(out_path)
        return out_path
