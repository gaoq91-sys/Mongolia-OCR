# Model Card — Mongolia-OCR v3 (`64px · 2×` Hybrid CTC-Attention)

## Model Overview

- **Model Name**: `Mongolia-OCR v3` (`rec_hybrid_v3`)
- **Task**: Traditional Mongolian (Hudum) Vertical Printed & Historical Book OCR
- **Output Encoding**: Strict **GB/T 25914-2023 / Unicode 14.0+** (`U+1800–U+18AF`, exact `NNBSP U+202F`, `MVS U+180E`, positional `FVS1–FVS4`), with lossless runtime conversion to legacy **MW / Menksoft (`U+180E`)**
- **Architecture**: Anisotropic OCR CNN (`64→1` vertical, `2×` horizontal stride) + 4-layer Transformer Encoder + Auxiliary CTC Head + 4-layer Autoregressive Transformer Decoder (~29M parameters)
- **Vocabulary**: 171 tokens (`configs/charset_mongolian.yaml`: Mongolian letters, control chars, Mongolian punctuation, Arabic & Mongolian numerals, Latin/basic symbols)
- **License**: Apache-2.0

---

## Release Artifacts

Place the downloaded release files into the repository as follows (`web/app.py` auto-discovers `outputs/onnx_v3/` and `checkpoints/lm_5gram_v3.json.gz`):

| File | Size | Target Local Path | Description |
| :--- | :---: | :--- | :--- |
| `encoder_int8.onnx` | ~55 MB | `outputs/onnx_v3/encoder_int8.onnx` | INT8-quantized CNN + Transformer Encoder + CTC head (recommended for CPU) |
| `decoder_int8.onnx` | ~11 MB | `outputs/onnx_v3/decoder_int8.onnx` | INT8-quantized Autoregressive Transformer Decoder |
| `model_meta.json` | <1 KB | `outputs/onnx_v3/model_meta.json` | Model metadata (`img_height=64`, `horiz_downsample=2`, vocab & token IDs) |
| `lm_5gram_v3.json.gz` | ~1.5 MB | `checkpoints/lm_5gram_v3.json.gz` | Digit-neutral 5-gram Traditional Mongolian LM (217,193 n-grams, pure `GB/T 25914-2023`) |
| `best.pt` *(optional)* | ~330 MB | `checkpoints/rec_hybrid_v3/best.pt` | Full PyTorch FP32 checkpoint for GPU inference or further fine-tuning |

---

## Training Data & Procedure

1. **Synthetic Aged Book Corpus (200,000 lines, `64px`)**:
   - Cleaned from the open-source `CMLI-NLP/Mongolian-pretrain-dataset` with strict zero-PUA / zero-Cyrillic validation.
   - Augmented with uniform random Arabic numerals (preventing year-prior hallucinations) and 21 common Mongolian surname initial abbreviations (`ᠰ·`, `ᠪᠠ·`, `ᠮ·`, etc.).
   - Rendered via Chromium/HarfBuzz across 128+ audited OpenType Traditional Mongolian fonts (covering both `202F` and `180E` shaping families with strictly decoupled `GB/T 25914-2023` ground truth), plus authentic paper yellowing, reverse-side bleed-through, ink spread/dropout, spine lighting gradients, curvature, and scanner optics.
2. **Real Published Book Self-Training (9,629 gold lines, 3× oversampled)**:
   - Mined via `scripts/mine_real_books.py` from 660 verified Hudum Mongolian published books (140 Todo/Cyrillic/Manchu/non-Hudum books automatically excluded; military category excluded).
   - Triple-gated: exact char-by-char Decoder == CTC agreement, mean confidence ≥ 0.95, and strict `GB/T 25914-2023` validation.
3. **Training Configuration**:
   - Warm-started from `v2` checkpoint (bilinearly interpolating the vertical collapse kernel `3→4`).
   - Trained 6 epochs (57,216 steps) on a single NVIDIA L4 (24 GB, `bf16` mixed precision), `configs/train_rec_hybrid_v3.yaml`.

---

## Evaluation Results

### Validation Set (Greedy Decoding, Raw Model before 5-Gram LM)

| Metric | Score |
| :--- | :---: |
| **Strict Character Accuracy (`1 - Best StrictCER`)** | **`99.33%`** (`StrictCER = 0.0067`) |
| **Visual-Equivalent Accuracy (`1 - VisCER`)** | **`99.70%`** (`VisCER = 0.0030`) |
| **Fast CTC Accuracy (`1 - CTC_CER`)** | **`99.32%`** (`CTC_CER = 0.0068`) |
| **`MVS (U+180E)` F1** | **`1.000`** |
| **`NNBSP (U+202F)` F1** | **`0.999`** |
| **`FVS1–FVS4` F1** | **`0.975`** |

### Real Published Book CPU Benchmarks (Apple Silicon CPU, ONNX INT8)
- **29-column published novel page**:
  - `hybrid_fast + LM`: **`6.00 s`** total, **`97.53%`** average confidence
  - `decoder + LM`: `43.57 s` total, **`95.74%`** average confidence, only **`11/354` (3.1%)** flagged words

---

## Intended Use & Limitations

- **Intended Use**: Digitizing printed Traditional Mongolian (Hudum) books, scholarly journals, newspapers, and clean woodblock sutras into standard `GB/T 25914-2023` or `MW` text.
- **Current Limitations**:
  - Not trained on **Todo Bichig (托忒文)**, **Manchu (满文)**, **Cyrillic Mongolian**, or cursive **handwritten** manuscripts.
  - Heavily degraded low-DPI scans or extreme stylized calligraphy may require fine-tuning via the Web UI's `存为微调样本` workflow.
