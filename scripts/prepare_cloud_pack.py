#!/usr/bin/env python3
"""Bundle curated verified Mongolian book/newspaper fonts + clean corpus for Colab / Cloud GPU.

Creates a self-contained directory `outputs/cloud_pack/` (git-ignored for font license safety)
with portable relative font paths (`fonts_manifest.json`), ready to upload to Google Drive
(`/MyDrive/Mongolia-OCR/cloud_pack/`) or AutoDL, plus a ready-to-paste prompt for Colab's `agy` CLI.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

# Curated high-priority book & newspaper fonts (always included when present & PASS)
_PRIORITY_PREFIXES = (
    "NotoSansMongolian",
    "OyunSoninTig",
    "GLTQagan",
    "GLTSoninaihar",
    "GLTBianSung",
    "GLTGanjvvr",
    "GLTGarqag",
    "GLTMongolVlvs",
    "GLTBuriyad",
    "GLTMvdvnbar",
    "GLTUjug",
    "MQG8200",
    "MMB8200",
    "MSN8200",
    "MER8200",
    "MQD8200",
    "MQM8200",
    "MSH8200",
    "MTR8200",
    "MVY8200",
    "MLU8200",
    "MHW8200",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a portable cloud_pack (curated fonts + clean corpus) for Colab / Cloud GPU."
    )
    parser.add_argument("--fonts-json", type=Path, default=Path("outputs/verified_fonts.json"))
    parser.add_argument("--corpus", type=Path, default=None, help="Optional cleaned corpus .txt to include.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cloud_pack"))
    parser.add_argument("--max-fonts", type=int, default=32)
    args = parser.parse_args()

    records = json.loads(args.fonts_json.read_text(encoding="utf-8"))
    eligible = [
        r
        for r in records
        if r.get("status") == "PASS"
        and r.get("style_tier") != "decorative"
        and Path(r["path"]).exists()
    ]
    if not eligible:
        raise SystemExit("ERROR: No eligible PASS book/newspaper fonts found.")

    # Prioritize curated book/newspaper fonts first, then other book_body fonts
    def _sort_key(rec: dict[str, object]) -> tuple[int, int, str]:
        name = str(rec["name"])
        is_prio = 0 if any(name.startswith(p) for p in _PRIORITY_PREFIXES) else 1
        is_body = 0 if rec.get("style_tier") == "book_body" else 1
        return (is_prio, is_body, name)

    eligible.sort(key=_sort_key)
    selected = eligible[: args.max_fonts]

    fonts_out = args.output_dir / "fonts"
    fonts_out.mkdir(parents=True, exist_ok=True)

    portable_manifest: list[dict[str, object]] = []
    total_bytes = 0
    for rec in selected:
        src = Path(rec["path"])
        dst = fonts_out / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        total_bytes += dst.stat().st_size
        entry = dict(rec)
        entry["path"] = f"fonts/{src.name}"  # Relative to fonts_manifest.json!
        portable_manifest.append(entry)

    manifest_path = args.output_dir / "fonts_manifest.json"
    manifest_path.write_text(
        json.dumps(portable_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    corpus_info = "Not bundled (fetch directly on Colab via scripts/fetch_corpus.py --source hf)"
    if args.corpus is not None and args.corpus.exists():
        corpus_dir = args.output_dir / "corpus"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        dst_corpus = corpus_dir / args.corpus.name
        shutil.copy2(args.corpus, dst_corpus)
        n_lines = sum(1 for _ in dst_corpus.open("r", encoding="utf-8"))
        corpus_info = f"corpus/{dst_corpus.name} ({n_lines:,} strict Unicode 12.1+ lines)"

    agy_prompt = """请在这个 Google Colab GPU 环境中帮我完成 Mongolia-OCR 识别模型的全自动数据生成与训练：

1. 检查 GPU（`nvidia-smi`）并确认 Google Drive 已挂载在 `/content/drive/MyDrive/Mongolia-OCR`。
2. 确保系统安装 `libharfbuzz-bin`、`fontconfig`，并在仓库目录执行 `pip install -e ".[synth,train]"` 与 `playwright install chromium`。
3. 检查 `/content/drive/MyDrive/Mongolia-OCR/cloud_pack/corpus/` 中是否已有清洗好的语料；如果不足 150,000 行，用 `python scripts/fetch_corpus.py --source hf --hf-dataset CMLI-NLP/Mongolian-pretrain-dataset --output /content/drive/MyDrive/Mongolia-OCR/corpus/mongolian_clean.txt --max-lines 200000` 拉取并清洗严格 Unicode 12.1+ 语料。
4. 切分 2,000 行做 `val.txt`，其余做 `train.txt`。使用 `cloud_pack/fonts_manifest.json` 作为 `--fonts-json` 分别生成 `val`（2,000 条，带 `--preview`）和 `train`（200,000 条）WebDataset `.tar` 分片，保存到 `/content/drive/MyDrive/Mongolia-OCR/shards/`。
5. 运行 `python scripts/train_rec.py --config configs/train_rec_hybrid.yaml --train-shards "/content/drive/MyDrive/Mongolia-OCR/shards/train/shards/train-*.tar" --val-shards "/content/drive/MyDrive/Mongolia-OCR/shards/val/shards/val-*.tar" --output-dir /content/drive/MyDrive/Mongolia-OCR/checkpoints/rec_hybrid_v1 --resume auto`。
6. 监控训练日志，重点关注 `StrictCER`、`VisCER`、`NNBSP F1` 和 `MVS F1`，每轮验证汇报一次进度，直到 `StrictCER < 0.01`（字符准确率 > 99%）或达到预设轮数。
"""
    prompt_path = args.output_dir / "COLAB_AGY_PROMPT.txt"
    prompt_path.write_text(agy_prompt, encoding="utf-8")

    print(f"Prepared cloud_pack at: {args.output_dir}")
    print(f"  Curated fonts: {len(portable_manifest)} ({total_bytes / (1024 * 1024):.1f} MB)")
    print(f"  Manifest:      {manifest_path}")
    print(f"  Corpus:        {corpus_info}")
    print(f"  Colab prompt:  {prompt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
