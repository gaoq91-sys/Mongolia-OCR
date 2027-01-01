#!/usr/bin/env python3
"""Train a fast character N-gram Language Model for Mongolia-OCR beam reranking."""

from __future__ import annotations

import argparse
from pathlib import Path

from mongolia_ocr.postprocess import SimpleCharNGramLM


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Traditional Mongolian char N-gram LM.")
    parser.add_argument("--corpus", type=Path, required=True, help="Cleaned strict Unicode corpus .txt")
    parser.add_argument("--output", type=Path, default=Path("outputs/lm_5gram.json.gz"))
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=2)
    args = parser.parse_args()

    lines = args.corpus.read_text(encoding="utf-8").splitlines()
    lm = SimpleCharNGramLM(order=args.order).fit(lines, min_count=args.min_count)
    out = lm.save(args.output)
    print(
        f"Trained {args.order}-gram Mongolian LM on {len(lines):,} lines "
        f"({len(lm.ngram_counts):,} n-grams) -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
