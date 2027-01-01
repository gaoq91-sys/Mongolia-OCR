"""WebDataset streaming & in-memory dynamic-width DataLoader for Mongolia-OCR."""

from __future__ import annotations

import glob
import math
import random
import tarfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset

from mongolia_ocr.unicode_utils import MongolianCharset, normalize_mongolian


def preprocess_strip_image(
    img: Image.Image,
    *,
    target_height: int = 48,
    max_width: int = 1536,
    augment: bool = False,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, int]:
    """Resize strip to fixed height preserving aspect ratio, optionally augment, and normalize to [-1, 1].

    Returns:
        tensor: (3, target_height, new_w) float32 tensor in [-1, 1]
        new_w: unpadded pixel width
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image size: {(w, h)}")

    r = rng or random
    if augment and r.random() < 0.35 and h >= 24:
        # Random top/bottom margin jitter so model is immune to tight crops vs wide book margins
        arr_bg = np.asarray(rgb, dtype=np.uint8)
        gray_bg = arr_bg.mean(axis=2)
        bg_mask = gray_bg >= np.percentile(gray_bg, 88)
        bg_rgb = (
            tuple(int(np.median(arr_bg[:, :, c][bg_mask])) for c in range(3))
            if bg_mask.any()
            else (248, 246, 240)
        )
        if r.random() < 0.5:
            trim_t = r.randint(0, max(1, int(h * 0.14)))
            trim_b = r.randint(0, max(1, int(h * 0.14)))
            if (h - trim_t - trim_b) >= 16:
                rgb = rgb.crop((0, trim_t, w, h - trim_b))
        else:
            pad_t = r.randint(1, max(2, int(h * 0.18)))
            pad_b = r.randint(1, max(2, int(h * 0.18)))
            rgb = ImageOps.expand(rgb, border=(0, pad_t, 0, pad_b), fill=bg_rgb)
        w, h = rgb.size

    scale = target_height / float(h)
    if augment:
        # Horizontal stretch/compression mimicking diverse book fonts & scanners
        scale_w = scale * r.uniform(0.88, 1.14)
    else:
        scale_w = scale

    new_w = max(16, min(max_width, round(w * scale_w)))
    if (new_w, target_height) != (w, h):
        rgb = rgb.resize((new_w, target_height), resample=Image.Resampling.BICUBIC)

    if augment:
        if r.random() < 0.45:
            rgb = ImageEnhance.Brightness(rgb).enhance(r.uniform(0.85, 1.15))
        if r.random() < 0.45:
            rgb = ImageEnhance.Contrast(rgb).enhance(r.uniform(0.82, 1.22))

    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # (H, W, 3) in [0, 1]
    if augment and r.random() < 0.30:
        noise = np.random.normal(0.0, r.uniform(0.005, 0.025), size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 1.0)

    # Normalize to [-1, 1] and convert HWC -> CHW
    tensor = torch.from_numpy((arr - 0.5) * 2.0).permute(2, 0, 1).contiguous()
    return tensor, new_w


@dataclass
class OCRBatch:
    """Padded dynamic-width batch for Hybrid CTC-Attention training & evaluation."""

    images: torch.Tensor              # (B, 3, H, W_pad)
    image_widths: torch.Tensor        # (B,) unpadded pixel widths
    dec_in: torch.Tensor              # (B, L_max) [<bos>, y1, ..., yN]
    dec_tgt: torch.Tensor             # (B, L_max) [y1, ..., yN, <eos>]
    ctc_targets: torch.Tensor         # (sum_L,) concatenated targets without bos/eos
    ctc_target_lengths: torch.Tensor  # (B,) target lengths for CTC loss
    raw_texts: list[str]

    def to(self, device: torch.device | str) -> OCRBatch:
        return OCRBatch(
            images=self.images.to(device, non_blocking=True),
            image_widths=self.image_widths.to(device, non_blocking=True),
            dec_in=self.dec_in.to(device, non_blocking=True),
            dec_tgt=self.dec_tgt.to(device, non_blocking=True),
            ctc_targets=self.ctc_targets.to(device, non_blocking=True),
            ctc_target_lengths=self.ctc_target_lengths.to(device, non_blocking=True),
            raw_texts=self.raw_texts,
        )


class OCRCollator:
    """Dynamic-width batch collator padding width to a multiple of 16."""

    def __init__(
        self,
        charset: MongolianCharset,
        *,
        img_height: int = 48,
        max_img_width: int = 1536,
        max_label_len: int = 160,
        augment: bool = False,
        pad_multiple: int = 16,
    ) -> None:
        self.charset = charset
        self.img_height = img_height
        self.max_img_width = max_img_width
        self.max_label_len = max_label_len
        self.augment = augment
        self.pad_multiple = pad_multiple

    def __call__(self, samples: list[tuple[Image.Image, str]]) -> OCRBatch:
        tensors: list[torch.Tensor] = []
        widths: list[int] = []
        dec_ins: list[list[int]] = []
        dec_tgts: list[list[int]] = []
        ctc_flat: list[int] = []
        ctc_lens: list[int] = []
        raw_texts: list[str] = []

        for img, raw_text in samples:
            text = normalize_mongolian(raw_text)[: self.max_label_len]
            t, w = preprocess_strip_image(
                img,
                target_height=self.img_height,
                max_width=self.max_img_width,
                augment=self.augment,
            )
            tensors.append(t)
            widths.append(w)
            raw_texts.append(text)

            token_ids = self.charset.encode(text, add_bos=False, add_eos=False, strict=False)
            dec_ins.append([self.charset.bos_id, *token_ids])
            dec_tgts.append([*token_ids, self.charset.eos_id])
            ctc_flat.extend(token_ids)
            ctc_lens.append(len(token_ids))

        max_w = max(widths)
        padded_w = max(
            self.pad_multiple,
            int(math.ceil(max_w / self.pad_multiple) * self.pad_multiple),
        )
        # Pad with +1.0 (white paper edge in [-1, 1] normalized space)
        bsz = len(tensors)
        images = torch.ones((bsz, 3, self.img_height, padded_w), dtype=torch.float32)
        for i, (t, w) in enumerate(zip(tensors, widths)):
            images[i, :, :, :w] = t

        max_l = max(len(seq) for seq in dec_ins)
        dec_in = torch.full((bsz, max_l), self.charset.pad_id, dtype=torch.long)
        dec_tgt = torch.full((bsz, max_l), self.charset.pad_id, dtype=torch.long)
        for i, (di, dt) in enumerate(zip(dec_ins, dec_tgts)):
            dec_in[i, : len(di)] = torch.tensor(di, dtype=torch.long)
            dec_tgt[i, : len(dt)] = torch.tensor(dt, dtype=torch.long)

        return OCRBatch(
            images=images,
            image_widths=torch.tensor(widths, dtype=torch.long),
            dec_in=dec_in,
            dec_tgt=dec_tgt,
            ctc_targets=torch.tensor(ctc_flat, dtype=torch.long),
            ctc_target_lengths=torch.tensor(ctc_lens, dtype=torch.long),
            raw_texts=raw_texts,
        )


def expand_shard_pattern(pattern: str | Path) -> list[str]:
    """Expand one or more comma-separated glob patterns / directories into sorted `.tar` shard paths.

    Supports mixing synthetic shards with mined real-book shards, e.g.:
        `"shards_v3/train/shards/train*.tar,real_books/shards/real-*.tar"`
    """
    shards: list[str] = []
    for part in str(pattern).split(","):
        part = part.strip()
        if not part:
            continue
        p = Path(part)
        if p.is_dir():
            shards.extend(sorted(str(fp) for fp in p.glob("*.tar")))
        elif p.is_file() and p.suffix == ".tar":
            shards.append(str(p))
        else:
            shards.extend(sorted(glob.glob(part)))
    if not shards:
        raise FileNotFoundError(f"No WebDataset .tar shards found matching: {pattern}")
    return shards


class InMemoryTarDataset(Dataset[tuple[Image.Image, str]]):
    """Deterministic dataset loading `.tar` shards into memory (ideal for validation & smoke tests)."""

    def __init__(self, shard_pattern: str | Path, max_samples: int | None = None) -> None:
        self.samples: list[tuple[bytes, str]] = []
        shard_paths = expand_shard_pattern(shard_pattern)

        for sp in shard_paths:
            by_key: dict[str, dict[str, bytes]] = {}
            with tarfile.open(sp, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    stem, ext = Path(member.name).stem, Path(member.name).suffix.lower()
                    if ext not in {".png", ".jpg", ".jpeg", ".txt"}:
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    by_key.setdefault(stem, {})[ext] = fh.read()

            for key in sorted(by_key):
                rec = by_key[key]
                img_bytes = rec.get(".png") or rec.get(".jpg") or rec.get(".jpeg")
                txt_bytes = rec.get(".txt")
                if img_bytes and txt_bytes:
                    self.samples.append((img_bytes, txt_bytes.decode("utf-8")))
                    if max_samples is not None and len(self.samples) >= max_samples:
                        return

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Image.Image, str]:
        img_bytes, text = self.samples[idx]
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        return img, text


def build_webdataset_loader(
    shard_pattern: str | Path,
    collator: OCRCollator,
    *,
    batch_size: int = 48,
    num_workers: int = 4,
    shuffle_buffer: int = 4000,
    is_train: bool = True,
) -> DataLoader[Any]:
    """Create a streaming WebDataset DataLoader for large-scale Colab / Cloud GPU training."""
    import webdataset as wds

    shards = expand_shard_pattern(shard_pattern)

    def _decode_sample(sample: dict[str, Any]) -> tuple[Image.Image, str]:
        img_bytes = sample.get("png") or sample.get("jpg") or sample.get("jpeg")
        txt_raw = sample["txt"]
        text = txt_raw.decode("utf-8") if isinstance(txt_raw, bytes) else str(txt_raw)
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        return img, text

    ds = wds.WebDataset(
        shards,
        shardshuffle=100 if is_train else False,
        nodesplitter=wds.split_by_node,
    )
    if is_train and shuffle_buffer > 0:
        ds = ds.shuffle(shuffle_buffer)
    ds = ds.map(_decode_sample)

    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train,
    )
