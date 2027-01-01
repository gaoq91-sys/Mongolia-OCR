"""Unit tests for Hybrid CTC-Attention recognizer, dynamic-width DataLoader, and decoding."""

from pathlib import Path

import torch
from PIL import Image

from mongolia_ocr.data import InMemoryTarDataset, OCRCollator
from mongolia_ocr.models import HybridOCRConfig, MongolianHybridOCR
from mongolia_ocr.synth import WebDatasetShardWriter
from mongolia_ocr.unicode_utils import MVS, NNBSP, MongolianCharset


def _tiny_model(cs: MongolianCharset) -> MongolianHybridOCR:
    cfg = HybridOCRConfig(
        vocab_size=cs.vocab_size,
        pad_id=cs.pad_id,
        bos_id=cs.bos_id,
        eos_id=cs.eos_id,
        blank_id=cs.blank_id,
        img_height=48,
        d_model=64,
        nhead=4,
        enc_layers=2,
        dec_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        max_pos_len=256,
    )
    return MongolianHybridOCR(cfg)


def test_hybrid_model_forward_loss_and_decoding() -> None:
    cs = MongolianCharset.from_yaml()
    model = _tiny_model(cs)
    collator = OCRCollator(cs, img_height=48, max_img_width=512, augment=False)

    samples = [
        (Image.new("RGB", (180, 48), (240, 235, 220)), f"ᠮᠣᠩᠭᠣᠯ{NNBSP}ᠤᠨ ᠪᠠᠢᠨ{MVS}ᠠ᠃"),
        (Image.new("RGB", (96, 48), (235, 230, 215)), "1985 ᠣᠨ"),
    ]
    batch = collator(samples)
    assert batch.images.shape == (2, 3, 48, 192)  # 180 padded to multiple of 16 -> 192
    assert batch.image_widths.tolist() == [180, 96]

    out = model(batch.images, batch.dec_in, batch.image_widths)
    assert out["dec_logits"].shape[:2] == batch.dec_in.shape
    assert out["ctc_log_probs"].shape == (2, 192 // 4, cs.vocab_size)
    assert out["enc_lens"].tolist() == [45, 24]

    losses = model.compute_loss(
        out, batch.dec_tgt, batch.ctc_targets, batch.ctc_target_lengths, ctc_weight=0.3
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    # Check both CTC and Decoder received gradients
    assert model.ctc_head.weight.grad is not None
    assert model.dec_out_proj.weight.grad is not None

    # Test greedy, beam search, and CTC decoding APIs
    greedy = model.greedy_decode(batch.images, batch.image_widths, max_len=12)
    assert len(greedy) == 2
    assert all(0.0 <= p <= 1.0 for p in greedy[0].token_probs)

    beams = model.beam_search_decode(batch.images, batch.image_widths, beam_size=3, max_len=8)
    assert len(beams) == 2
    assert len(beams[0]) == 3

    ctc_ids = model.ctc_greedy_decode(batch.images, batch.image_widths)
    assert len(ctc_ids[0]) == 45
    assert len(ctc_ids[1]) == 24


def test_in_memory_tar_dataset_and_collator(tmp_path: Path) -> None:
    cs = MongolianCharset.from_yaml()
    texts = [
        f"ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ ᠰᠤᠷᠭᠠᠭᠤᠯᠢ",
        f"᠒᠐᠒᠖ ᠣᠨ{NNBSP}ᠤ ᠰᠣᠨᠢᠨ ᠪᠢᠴᠢᠭ᠃",
    ]
    with WebDatasetShardWriter(tmp_path, prefix="test", samples_per_shard=10) as writer:
        for i, txt in enumerate(texts):
            writer.write(Image.new("RGB", (140 + i * 40, 48), (245, 245, 245)), txt)

    ds = InMemoryTarDataset(tmp_path)
    assert len(ds) == 2
    batch = OCRCollator(cs)(list(ds))
    assert batch.raw_texts == texts
    assert batch.images.shape[2] == 48
    assert batch.images.shape[3] % 16 == 0
