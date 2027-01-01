<div align="center">

# ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ OCR · Mongolia-OCR

**High-Accuracy Open-Source OCR for Traditional Mongolian (Hudum) Books, Sutras, and Historical Newspapers**

Outputs strict **GB/T 25914-2023 / Unicode 14.0+** (`U+1800–U+18AF`, exact `NNBSP U+202F`, `MVS U+180E`, positional `FVS1–FVS4`), with 1-click lossless conversion to legacy **MW / Menksoft (`U+180E`)** publishing encoding.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Standard](https://img.shields.io/badge/Encoding-GB%2FT%2025914--2023%20%7C%20Unicode%2014.0%2B-0d9488.svg)](docs/TECHNICAL_ARCHITECTURE.md)
[![Model](https://img.shields.io/badge/v3_ONNX_INT8-66MB_CPU_Fast-f59e0b.svg)](MODEL_CARD.md)

[简体中文](README.md) · [English](README_EN.md) · [Technical Architecture (中文)](docs/TECHNICAL_ARCHITECTURE.md) · [Model Card](MODEL_CARD.md) · [Contributing](CONTRIBUTING.md)

</div>

---

## Highlights

- **Strict Dual-Standard Unicode Engine**:
  - Canonical **GB/T 25914-2023 / Unicode 14.0+** output (zero PUA, zero Cyrillic leakage, position-aware `FVS1–FVS4` filtering, authentic Mongolian punctuation `᠂ ᠃ ᠄ ᠁` while protecting decimals/ratios like `2.1` and `12:30`).
  - Lossless bidirectional converter between **`GB/T 25914-2023 (U+202F)`** and **legacy MW / Menksoft (`U+180E`)**.
  - Automatic orthographic `NNBSP` restoration after closing book quotes (`《...》 ᠲᠦ`) and across column-wrapped line-initial case suffixes (` ᠢ`, ` ᠤᠨ`, ` ᠪᠠᠨ`).
- **v3 High-Resolution `64px + 2×` Anti-Tooth-Drop Architecture (~29M Params)**:
  - Anisotropic OCR CNN backbone (`64→1` vertical collapse, `2×` horizontal stride preserving `2.67×` finer Mongolian tooth resolution than standard `48px / 4×` models) + 4-layer Transformer Encoder + Auxiliary CTC head + 4-layer Autoregressive Transformer Decoder.
  - Trained on 200k aged synthetic book lines (`64px`, 128+ audited OpenType fonts across both `202F` and `180E` shaping families with decoupled strict Unicode labels) mixed with **9,629 triple-gated real-book strips mined from 660 authentic Hudum Mongolian published books**.
- **Zero-Weight Historical Page Layout Detector**:
  - Automatic global deskew, **solid & decorative chain/floral border erasure**, **reverse-side bleed-through suppression**, **large illustration/seal rejection**, **isolated bottom-margin horizontal page-number filtering**, scale-invariant crop padding, and authentic Left-to-Right Mongolian reading order.
- **Digit-Neutral 5-Gram LM & Two-Tier Visual-Twin Review**:
  - Digit-class masking prevents numeric prior hallucinations (`2200` never rewritten to `2010`), while safe contextual visual-twin review rescues rare beam-pruned homograph/lead-type errors (`ᠡᠷᠦᠨ → ᠡᠷᠲᠡ`, `2200 ᠬᠠᠷᠤᠶ → 2200 ᠭᠠᠷᠤᠶ`) with zero false overwrites on `MVS` words or loanwords.
- **Interactive Vertical Proofreading Web Studio (FastAPI)**:
  - Image & multi-page PDF support, real-time SSE column streaming, millisecond timing telemetry, original-layout indent reproduction, native `writing-mode: vertical-lr` editing, hot-swappable local fonts, 1-click Top-K candidate replacement, and lossless fine-tuning sample export.

---

## Benchmarks

### Validation Evolution (Greedy Decoding, Raw Model before 5-Gram LM)

| Version | Strip Height & Stride | Training Data | Strict Acc (`1 - StrictCER`) | Visual Acc (`1 - VisCER`) | Fast CTC Acc (`1 - CTC_CER`) | `NNBSP` F1 | `MVS` F1 | `FVS` F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1** | `48px · 4×` | 65k aged synthetic lines | `99.10%` | `99.57%` | `99.00%` | `0.997` | `1.000` | `0.970` |
| **v2** | `48px · 4×` | 200k long lines (up to 135 chars) + uniform numerals | `99.53%` | `99.81%` | `99.52%` | `0.999` | `1.000` | `0.981` |
| **v3 (Recommended)** | **`64px · 2×`** | **200k 64px synthetic + 9,629 real-book strips from 660 books (3×)** | **`99.33%`** | **`99.70%`** | **`99.32%`** | **`0.999`** | **`1.000`** | **`0.975`** |

### Real Published Book CPU Performance (ONNX INT8, 66 MB Total)
- **29-column full novel page on Apple Silicon CPU**:
  - `hybrid_fast + LM`: **`6.00 s` / full page** (`97.53%` mean confidence)
  - `decoder + LM`: `43.57 s` / full page, low-confidence flagged words cut to just **`11/354` (3.1%)**
- **Real-book hard cases solved by v3**: dense multi-tooth words (`ᠤᠯᠠᠭᠠᠨᠮᠥ᠋ᠴᠢᠷ`), book-title clauses (`《ᠲᠥᠷᠥ》 ᠭᠡᠳᠡᠭ 《ᠮᠠᠰᠢᠨ᠎ᠠ》`), Mongolian surname initials (`ᠰ· ᠥᠰᠬᠦᠪᠡᠶᠡᠷ`, `ᠪᠠ·`), decorative sutra borders, and cross-column wrapped suffixes (` ᠢ`).

---

## Quick Start

```bash
git clone https://github.com/gaoq91-sys/Mongolia-OCR.git
cd Mongolia-OCR

uv venv --python 3.12
uv pip install -e ".[web,train,dev]"
.venv/bin/pytest -v
```

Download v3 ONNX INT8 weights + 5-gram LM from **[GitHub Releases](https://github.com/gaoq91-sys/Mongolia-OCR/releases)** into `outputs/onnx_v3/` and `checkpoints/lm_5gram_v3.json.gz` (see [MODEL_CARD.md](MODEL_CARD.md)), then launch the Web UI:

```bash
.venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8000
# Open http://127.0.0.1:8000
```

See [README.md](README.md) and [docs/TECHNICAL_ARCHITECTURE.md](docs/TECHNICAL_ARCHITECTURE.md) for the full training pipeline, Colab notebooks (`notebooks/colab_train_v3.ipynb`), and deep-dive architecture notes.

## License

Code and documentation are released under the **[Apache License 2.0](LICENSE)**. No copyrighted font binaries or raw book scans are distributed in this repository.
