"""Unit tests for old-book degradation, strip rotation, and WebDataset shard writing."""

import json
import tarfile
from pathlib import Path

from PIL import Image, ImageDraw

from mongolia_ocr.synth import (
    BookDegradationConfig,
    BookDegrader,
    WebDatasetShardWriter,
    rotate_vertical_to_horizontal_strip,
)


def _make_dummy_vertical_line(w: int = 44, h: int = 320) -> Image.Image:
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([18, 12, 24, h - 12], fill=(0, 0, 0))
    for y in range(24, h - 20, 18):
        draw.line([(12, y), (32, y + 4)], fill=(0, 0, 0), width=2)
    return img


def test_book_degrader_preserves_dimensions_and_reproducibility() -> None:
    clean = _make_dummy_vertical_line()
    ghost = _make_dummy_vertical_line()

    d1 = BookDegrader(BookDegradationConfig(), seed=123)
    d2 = BookDegrader(BookDegradationConfig(), seed=123)

    import numpy as np

    out1 = d1.degrade(clean, ghost_image=ghost, force_degrade=True)
    out2 = d2.degrade(clean, ghost_image=ghost, force_degrade=True)
    assert out1.size == clean.size
    assert out1.mode == "RGB"
    assert np.array_equal(np.asarray(out1), np.asarray(out2))


def test_rotate_vertical_to_horizontal_strip_preserves_aspect_ratio() -> None:
    vert = _make_dummy_vertical_line(w=48, h=480)  # 1:10 aspect ratio
    strip = rotate_vertical_to_horizontal_strip(vert, target_height=48, max_width=1536)
    assert strip.height == 48
    assert strip.width == 480


def test_webdataset_shard_writer_roundtrip(tmp_path: Path) -> None:
    img = _make_dummy_vertical_line(w=48, h=120)
    strip = rotate_vertical_to_horizontal_strip(img, target_height=48)
    sample_text = "ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ\u202fᠦᠨ ᠰᠤᠷᠭᠠᠭᠤᠯᠢ ᠪᠠᠢᠨ\u180eᠠ᠃"

    with WebDatasetShardWriter(tmp_path, prefix="unit", samples_per_shard=2) as writer:
        writer.write(strip, sample_text, metadata={"font": "Noto"})
        writer.write(strip, sample_text, metadata={"font": "GLT"})
        writer.write(strip, sample_text, metadata={"font": "Menk"})

    assert writer.total_written == 3
    assert len(writer.shard_paths) == 2

    with tarfile.open(writer.shard_paths[0], "r") as tf:
        names = set(tf.getnames())
        assert "00000000.png" in names
        assert "00000000.txt" in names
        assert "00000000.json" in names
        txt_bytes = tf.extractfile("00000000.txt").read()  # type: ignore[union-attr]
        assert txt_bytes.decode("utf-8") == sample_text
        meta = json.loads(tf.extractfile("00000000.json").read().decode("utf-8"))  # type: ignore[union-attr]
        assert meta["font"] == "Noto"
        assert meta["height"] == 48


def test_lm_digit_neutrality() -> None:
    """Character LM must never bias one concrete number (2010) over another (2200 / 2280)."""
    from mongolia_ocr.postprocess import SimpleCharNGramLM

    lm = SimpleCharNGramLM(order=5, mask_digits=True).fit(
        ["2010 ᠣᠨ\u202fᠤ 18 ᠡᠳᠦᠷ᠃"] * 20 + ["2020 ᠣᠨ\u202fᠤ 21 ᠡᠳᠦᠷ᠃"] * 20,
        min_count=1,
    )
    assert lm.score("2200 ᠣᠨ\u202fᠤ 18 ᠡᠳᠦᠷ᠃") == lm.score("2010 ᠣᠨ\u202fᠤ 18 ᠡᠳᠦᠷ᠃")
    assert lm.score("2280 ᠣᠨ\u202fᠤ 99 ᠡᠳᠦᠷ᠃") == lm.score("2020 ᠣᠨ\u202fᠤ 21 ᠡᠳᠦᠷ᠃")


def test_fetch_corpus_v2_long_lines_and_book_numerals(tmp_path: Path) -> None:
    """Verify v2 corpus slicing (up to 135 chars) and uniform Arabic numeral augmentation."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import fetch_corpus  # type: ignore[import-not-found]

    long_para = " ".join(fetch_corpus.SEED_DEMO_LINES[:8])
    out = tmp_path / "v2_lines.txt"
    stats = fetch_corpus.filter_and_write_corpus(
        iter([long_para] * 30),
        out,
        max_lines=60,
        min_chars=10,
        max_chars=135,
        book_mix_prob=0.5,
        deduplicate=False,
        seed=2026,
    )
    lines = out.read_text(encoding="utf-8").splitlines()
    assert stats["written"] == 60
    assert stats["book_augmented"] > 10
    assert any(len(ln) >= 75 for ln in lines)
    assert any(any("0" <= ch <= "9" for ch in ln) for ln in lines)
