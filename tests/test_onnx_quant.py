"""Unit tests for ONNX FP32 export, INT8 dynamic quantization, numerical parity, and Hybrid Fast-Path."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mongolia_ocr.models import HybridOCRConfig, MongolianHybridOCR, OnnxMongolianOCR
from mongolia_ocr.pipeline import MongoliaOCRPipeline
from mongolia_ocr.unicode_utils import MongolianCharset
from scripts.export_onnx import export_checkpoint_to_onnx


def test_onnx_fp32_and_int8_export_parity_and_pipeline(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cs = MongolianCharset.from_yaml()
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
    model = MongolianHybridOCR(cfg).eval()
    ckpt_path = tmp_path / "tiny_best.pt"
    torch.save({"model_config": cfg.to_dict(), "model_state": model.state_dict()}, ckpt_path)

    onnx_dir = tmp_path / "onnx"
    exported = export_checkpoint_to_onnx(ckpt_path, onnx_dir, quantize_int8=True)
    assert exported["encoder_fp32"].exists()
    assert exported["decoder_fp32"].exists()
    assert exported["encoder_int8"].exists()
    assert exported["decoder_int8"].exists()
    # INT8 Transformer quantization must shrink total model size noticeably
    fp32_bytes = exported["encoder_fp32"].stat().st_size + exported["decoder_fp32"].stat().st_size
    int8_bytes = exported["encoder_int8"].stat().st_size + exported["decoder_int8"].stat().st_size
    assert int8_bytes < fp32_bytes

    # Check numerical parity between PyTorch FP32 and ONNX FP32 across DIFFERENT dynamic widths & batches
    for bsz, w in [(1, 128), (3, 384)]:
        img = torch.randn(bsz, 3, 48, w)
        widths = torch.tensor([w - 8] * bsz, dtype=torch.long)
        dec_in = torch.tensor([[cs.bos_id, 10, 12, 15]] * bsz, dtype=torch.long)
        with torch.no_grad():
            pt_mem, _, pt_mask = model.encode_images(img, widths)
            pt_ctc = model.ctc_head(pt_mem)
            pt_dec = model.decode_step(dec_in, pt_mem, pt_mask)

        ort_fp32 = OnnxMongolianOCR(onnx_dir, charset=cs, use_int8=False)
        o_mem, o_mask, o_ctc = ort_fp32.encode(img.numpy(), widths.numpy())
        assert np.allclose(pt_mem.numpy(), o_mem, atol=1e-4)
        assert np.array_equal(pt_mask.numpy(), o_mask)
        assert np.allclose(pt_ctc.numpy(), o_ctc, atol=1e-4)

        o_dec = ort_fp32.dec_sess.run(
            ["dec_logits"],
            {
                "dec_in": dec_in.numpy().astype(np.int64),
                "memory": o_mem,
                "memory_key_padding_mask": o_mask,
            },
        )[0]
        assert np.allclose(pt_dec.numpy(), o_dec, atol=1e-4)

    # Check INT8 engine works across all 3 decode modes (ctc, decoder, hybrid_fast)
    ort_int8 = OnnxMongolianOCR(onnx_dir, charset=cs, use_int8=True)
    assert ort_int8.backend_name == "onnx_int8"
    for mode in ("ctc", "decoder", "hybrid_fast"):
        hyps = ort_int8.decode_batch(img.numpy(), widths.numpy(), mode=mode, beam_size=2, max_len=6)  # type: ignore[arg-type]
        assert len(hyps) == img.size(0)
        assert len(hyps[0]) >= 1

    # Check MongoliaOCRPipeline auto-loads ONNX INT8 directory cleanly
    pipe = MongoliaOCRPipeline(onnx_dir=onnx_dir, use_int8=True, decode_mode="hybrid_fast", beam_size=2)
    assert pipe.is_model_loaded
    assert pipe.backend_name == "onnx_int8"
    rec = pipe.recognize_vertical_crops([Image.new("RGB", (44, 180), (240, 235, 220))])
    assert len(rec) == 1
