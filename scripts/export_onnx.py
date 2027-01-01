#!/usr/bin/env python3
"""Export & INT8-quantize trained Mongolia-OCR models to ONNX for blazing-fast inference.

Key design for BOTH maximum speed AND near-zero accuracy drop:
1. Exports dynamic-axis `encoder.onnx` (Anisotropic CNN + Transformer Encoder + CTC Head)
   and `decoder.onnx` (Autoregressive Transformer Decoder).
2. Applies selective INT8 Dynamic Quantization (`QUInt8` on `MatMul` & `Gemm`) which shrinks
   Transformer weights ~3.5x and accelerates CPU/server inference 2–3x while keeping early
   thin-stroke CNN `Conv` layers in FP32 so delicate Mongolian teeth & `n/g` dots stay razor-sharp.
3. Saves self-contained `model_meta.json` so ONNX inference requires ZERO PyTorch dependency.
4. Optional `--benchmark-shards` compares PyTorch FP32 vs ONNX FP32 vs ONNX INT8 latency & Strict CER!

Usage:
    # Export FP32 + INT8 quantized ONNX models:
    python scripts/export_onnx.py \
        --checkpoint checkpoints/rec_hybrid_v1/best.pt \
        --output-dir outputs/onnx_v1 --quantize

    # Export + benchmark speed & Strict CER against validation shard:
    python scripts/export_onnx.py \
        --checkpoint checkpoints/rec_hybrid_v1/best.pt \
        --output-dir outputs/onnx_v1 --quantize \
        --benchmark-shards data/shards/val/val-000000.tar --benchmark-samples 100
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mongolia_ocr.models import HybridOCRConfig, MongolianHybridOCR


class _DynamicOnnxMHA(nn.Module):
    """Drop-in ONNX-dynamic-shape replacement for nn.MultiheadAttention (batch_first=True).

    PyTorch's TorchScript ONNX tracer bakes `seq_len` into Reshape nodes inside `nn.MultiheadAttention`.
    This wrapper reuses the exact trained `in_proj` and `out_proj` weights from `best.pt` while using
    `-1` reshapes so ONNX graphs accept arbitrary dynamic `(batch, src_len, tgt_len)` at runtime.
    """

    def __init__(self, mha: nn.MultiheadAttention) -> None:
        super().__init__()
        self.embed_dim = mha.embed_dim
        self.num_heads = mha.num_heads
        self.batch_first = mha.batch_first
        self._qkv_same_embed_dim = False  # Disable PyTorch C++ fast-path so ONNX traces our dynamic MHA
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.in_proj_weight = mha.in_proj_weight
        self.in_proj_bias = mha.in_proj_bias
        self.out_proj = mha.out_proj

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, None]:
        del need_weights, average_attn_weights, is_causal
        bsz = query.size(0)
        d = self.embed_dim

        w_q, w_k, w_v = self.in_proj_weight[:d], self.in_proj_weight[d : 2 * d], self.in_proj_weight[2 * d :]
        b_q = self.in_proj_bias[:d] if self.in_proj_bias is not None else None
        b_k = self.in_proj_bias[d : 2 * d] if self.in_proj_bias is not None else None
        b_v = self.in_proj_bias[2 * d :] if self.in_proj_bias is not None else None

        q = F.linear(query, w_q, b_q).reshape(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.linear(key, w_k, b_k).reshape(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = F.linear(value, w_v, b_v).reshape(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Lq, Lk)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), -1e9)
            else:
                scores = scores + attn_mask.unsqueeze(0).unsqueeze(0)

        if key_padding_mask is not None:
            kpm = key_padding_mask.to(torch.bool).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            scores = scores.masked_fill(kpm, -1e9)

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # (B, H, Lq, Dh)
        out = out.transpose(1, 2).reshape(bsz, -1, d)
        return self.out_proj(out), None


def _patch_mha_for_dynamic_onnx(module: nn.Module) -> None:
    """Replace nn.MultiheadAttention submodules in-place with dynamic-shape ONNX-safe equivalents."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.MultiheadAttention):
            setattr(module, name, _DynamicOnnxMHA(child))
        else:
            _patch_mha_for_dynamic_onnx(child)


class _EncoderExportWrapper(nn.Module):
    def __init__(self, model: MongolianHybridOCR) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, images: torch.Tensor, image_widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memory, _, src_pad_mask = self.model.encode_images(images, image_widths)
        ctc_logits = self.model.ctc_head(memory)
        return memory, src_pad_mask, ctc_logits


class _DecoderExportWrapper(nn.Module):
    def __init__(self, model: MongolianHybridOCR) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        dec_in: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.decode_step(dec_in, memory, memory_key_padding_mask)


def quantize_onnx_dynamic_int8(src_onnx: Path, dst_onnx: Path) -> Path:
    """Apply selective QUInt8 dynamic quantization to MatMul/Gemm layers (preserves CNN accuracy)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(src_onnx),
        model_output=str(dst_onnx),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"WeightSymmetric": True},
    )
    return dst_onnx


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    opset: int = 17,
    quantize_int8: bool = True,
) -> dict[str, Path]:
    """Export encoder (with CTC logits) and decoder to FP32 and optional INT8 ONNX graphs."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = HybridOCRConfig.from_dict(ckpt["model_config"])
    model = MongolianHybridOCR(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    _patch_mha_for_dynamic_onnx(model)

    output_dir.mkdir(parents=True, exist_ok=True)
    enc_fp32 = output_dir / "encoder.onnx"
    dec_fp32 = output_dir / "decoder.onnx"

    dummy_img = torch.randn(2, 3, cfg.img_height, 256)
    dummy_w = torch.tensor([240, 180], dtype=torch.long)

    enc_wrap = _EncoderExportWrapper(model)
    torch.onnx.export(
        enc_wrap,
        (dummy_img, dummy_w),
        str(enc_fp32),
        input_names=["images", "image_widths"],
        output_names=["memory", "memory_key_padding_mask", "ctc_logits"],
        dynamic_axes={
            "images": {0: "batch", 3: "width"},
            "image_widths": {0: "batch"},
            "memory": {0: "batch", 1: "src_len"},
            "memory_key_padding_mask": {0: "batch", 1: "src_len"},
            "ctc_logits": {0: "batch", 1: "src_len"},
        },
        opset_version=opset,
        dynamo=False,
    )

    dummy_dec_in = torch.tensor([[cfg.bos_id, 10, 11], [cfg.bos_id, 12, cfg.pad_id]], dtype=torch.long)
    dummy_mem = torch.randn(2, 64, cfg.d_model)
    dummy_mask = torch.zeros(2, 64, dtype=torch.bool)

    dec_wrap = _DecoderExportWrapper(model)
    torch.onnx.export(
        dec_wrap,
        (dummy_dec_in, dummy_mem, dummy_mask),
        str(dec_fp32),
        input_names=["dec_in", "memory", "memory_key_padding_mask"],
        output_names=["dec_logits"],
        dynamic_axes={
            "dec_in": {0: "batch", 1: "tgt_len"},
            "memory": {0: "batch", 1: "src_len"},
            "memory_key_padding_mask": {0: "batch", 1: "src_len"},
            "dec_logits": {0: "batch", 1: "tgt_len"},
        },
        opset_version=opset,
        dynamo=False,
    )

    exported: dict[str, Path] = {
        "encoder_fp32": enc_fp32,
        "decoder_fp32": dec_fp32,
    }

    if quantize_int8:
        enc_int8 = quantize_onnx_dynamic_int8(enc_fp32, output_dir / "encoder_int8.onnx")
        dec_int8 = quantize_onnx_dynamic_int8(dec_fp32, output_dir / "decoder_int8.onnx")
        exported["encoder_int8"] = enc_int8
        exported["decoder_int8"] = dec_int8

    meta_path = output_dir / "model_meta.json"
    meta = {
        "model_config": cfg.to_dict(),
        "opset": opset,
        "has_int8": quantize_int8,
        "best_cer": ckpt.get("best_cer"),
        "global_step": ckpt.get("global_step"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    exported["meta"] = meta_path
    return exported


def _mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def run_benchmark(
    checkpoint_path: Path,
    onnx_dir: Path,
    shards_pattern: str,
    *,
    num_samples: int = 50,
    batch_size: int = 8,
) -> None:
    """Compare CPU inference latency and Strict CER across PyTorch FP32, ONNX FP32, ONNX INT8 & Hybrid Fast-Path."""
    from mongolia_ocr.data import InMemoryTarDataset, OCRCollator
    from mongolia_ocr.eval import evaluate_predictions
    from mongolia_ocr.models.onnx_rec import OnnxMongolianOCR
    from mongolia_ocr.unicode_utils import MongolianCharset, normalize_mongolian

    charset = MongolianCharset.from_yaml()
    ds = InMemoryTarDataset(shards_pattern, max_samples=num_samples)
    collator = OCRCollator(charset, img_height=48, max_img_width=1536, augment=False)
    batches = [
        collator([ds[j] for j in range(i, min(len(ds), i + batch_size))])
        for i in range(0, len(ds), batch_size)
    ]
    refs = [t for b in batches for t in b.raw_texts]

    # 1. PyTorch FP32 baseline (CPU)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    pt_model = MongolianHybridOCR(HybridOCRConfig.from_dict(ckpt["model_config"]))
    pt_model.load_state_dict(ckpt["model_state"])
    pt_model.eval()

    t0 = time.perf_counter()
    pt_preds: list[str] = []
    for b in batches:
        res = pt_model.greedy_decode(b.images, b.image_widths, max_len=160)
        pt_preds.extend(normalize_mongolian(charset.decode(r.token_ids)) for r in res)
    t_pt = time.perf_counter() - t0
    s_pt = evaluate_predictions(refs, pt_preds)

    print(f"\nBenchmark on {len(refs)} validation lines (CPU, batch_size={batch_size}):")
    print(f"{'ENGINE':<28} {'LATENCY':<12} {'LINES/S':<10} {'STRICT_CER':<12} {'ACC':<9} {'SPEEDUP'}")
    print("-" * 82)
    print(
        f"{'PyTorch FP32 (Decoder)':<28} {t_pt:>7.2f}s    {len(refs)/t_pt:>6.1f}    "
        f"{s_pt.strict_cer:>8.4f}    {s_pt.strict_char_acc:>6.2%}   1.00x"
    )

    configs_to_test = [
        ("ONNX FP32 (Decoder)", False, "decoder"),
        ("ONNX INT8 (Decoder)", True, "decoder"),
        ("ONNX INT8 (Hybrid Fast)", True, "hybrid_fast"),
        ("ONNX INT8 (CTC Only)", True, "ctc"),
    ]
    for label, use_int8, mode in configs_to_test:
        if use_int8 and not (onnx_dir / "encoder_int8.onnx").exists():
            continue
        engine = OnnxMongolianOCR(onnx_dir, charset=charset, use_int8=use_int8)
        t0 = time.perf_counter()
        preds: list[str] = []
        for b in batches:
            imgs_np = b.images.numpy().astype(np.float32)
            w_np = b.image_widths.numpy().astype(np.int64)
            out = engine.decode_batch(imgs_np, w_np, mode=mode, beam_size=1, max_len=160)
            preds.extend(normalize_mongolian(charset.decode(hyps[0].token_ids)) for hyps in out)
        dt = time.perf_counter() - t0
        summ = evaluate_predictions(refs, preds)
        print(
            f"{label:<28} {dt:>7.2f}s    {len(refs)/dt:>6.1f}    "
            f"{summ.strict_cer:>8.4f}    {summ.strict_char_acc:>6.2%}   {t_pt / max(dt, 1e-6):.2f}x"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export & INT8-quantize Mongolia-OCR to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--quantize", action="store_true", help="Also generate INT8 dynamic quantized models.")
    parser.add_argument("--benchmark-shards", type=str, default=None, help="Optional val shard(s) for benchmark.")
    parser.add_argument("--benchmark-samples", type=int, default=50)
    args = parser.parse_args()

    exported = export_checkpoint_to_onnx(
        args.checkpoint,
        args.output_dir,
        opset=args.opset,
        quantize_int8=args.quantize,
    )
    fp32_mb = _mb(exported["encoder_fp32"]) + _mb(exported["decoder_fp32"])
    print(f"Exported ONNX FP32 ({fp32_mb:.1f} MB total):")
    print(f"  Encoder FP32: {exported['encoder_fp32']} ({_mb(exported['encoder_fp32']):.1f} MB)")
    print(f"  Decoder FP32: {exported['decoder_fp32']} ({_mb(exported['decoder_fp32']):.1f} MB)")
    if args.quantize:
        int8_mb = _mb(exported["encoder_int8"]) + _mb(exported["decoder_int8"])
        print(f"Quantized ONNX INT8 ({int8_mb:.1f} MB total, {fp32_mb / max(int8_mb, 0.1):.2f}x smaller):")
        print(f"  Encoder INT8: {exported['encoder_int8']} ({_mb(exported['encoder_int8']):.1f} MB)")
        print(f"  Decoder INT8: {exported['decoder_int8']} ({_mb(exported['decoder_int8']):.1f} MB)")
    print(f"  Metadata:     {exported['meta']}")

    if args.benchmark_shards:
        run_benchmark(
            args.checkpoint,
            args.output_dir,
            args.benchmark_shards,
            num_samples=args.benchmark_samples,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
