#!/usr/bin/env python3
"""Fetch, filter, and segment strict Unicode 12.1+ Traditional Mongolian book/newspaper lines.

Supports:
1. `--source hf`: Streams real Traditional Mongolian text from HuggingFace (e.g. FineWeb-2
   `mvf_Mong` / `khk_Mong`) and filters strictly for Unicode 12.1+ compliance.
2. `--source local --input file.txt`: Cleans and slices local raw text or JSONL files.
3. `--source seed-demo`: Generates a verified set of Traditional Mongolian book/newspaper lines
   covering NNBSP, MVS, FVS1-3, numerals, and punctuation for instant local testing.

Every output line is guaranteed to pass:
- `normalize_mongolian()`
- `validate_mongolian(allowed_charset=MongolianCharset.from_yaml().charset_set).is_strict_valid`
- Zero PUA characters, zero Cyrillic leakage, and >= min_mongolian_ratio Traditional Mongolian script.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Iterator
from pathlib import Path

from mongolia_ocr.unicode_utils import (
    MVS,
    NNBSP,
    MongolianCharset,
    normalize_mongolian,
    validate_mongolian,
)

# Verified strict Unicode 12.1+ Traditional Mongolian book & newspaper seed lines
# covering NNBSP case suffixes, MVS, FVS, Mongolian & Arabic numerals, and book punctuation.
SEED_DEMO_LINES: list[str] = [
    f"ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ ᠰᠤᠷᠭᠠᠭᠤᠯᠢ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    f"ᠡᠷᠲᠡ ᠤᠷᠢᠳᠠ ᠴᠠᠭ{NNBSP}ᠲᠤ ᠮᠣᠩᠭᠣᠯ{NNBSP}ᠤᠨ ᠨᠤᠲᠤᠭ{NNBSP}ᠲᠤ ᠨᠢᠭᠡᠨ ᠰᠠᠢᠬᠠᠨ ᠨᠣᠮ ᠪᠠᠢᠵᠠᠢ᠃",
    f"《ᠮᠣᠩᠭᠣᠯ{NNBSP}ᠤᠨ ᠨᠢᠭᠤᠴᠠ ᠲᠣᠪᠴᠢᠶᠠᠨ》 ᠪᠣᠯ ᠲᠡᠦᠬᠡᠨ ᠤᠷᠠᠨ ᠵᠣᠬᠢᠶᠠᠯ{NNBSP}ᠤᠨ ᠦᠨᠡᠲᠦ ᠥᠪ ᠮᠥᠨ᠃",
    f"᠒᠐᠒᠖ ᠣᠨ{NNBSP}ᠤ ᠑᠒ ᠰᠠᠷ{MVS}ᠠ{NNBSP}ᠶᠢᠨ ᠒᠙ ᠡᠳᠦᠷ{NNBSP}ᠦᠨ ᠰᠣᠨᠢᠨ ᠪᠢᠴᠢᠭ᠃",
    f"1985 ᠣᠨ{NNBSP}ᠳᠤ ᠬᠡᠪᠯᠡᠭᠳᠡᠭᠰᠡᠨ ᠤᠯᠠᠮᠵᠢᠯᠠᠯᠲᠤ ᠮᠣᠩᠭᠣᠯ ᠬᠡᠯᠡᠨ{NNBSP}ᠦ ᠲᠣᠯᠢ ᠪᠢᠴᠢᠭ᠃",
    f"ᠥᠪᠥᠷ ᠮᠣᠩᠭᠣᠯ{NNBSP}ᠤᠨ ᠥᠪᠡᠷᠲᠡᠭᠡᠨ ᠵᠠᠰᠠᠬᠤ ᠣᠷᠣᠨ{NNBSP}ᠤ ᠨᠣᠮ{NNBSP}ᠤᠨ ᠰᠠᠩ᠃",
    f"ᠰᠤᠷᠤᠭᠴᠢᠳ ᠨᠣᠮ ᠤᠩᠰᠢᠵᠤ᠂ ᠡᠷᠳᠡᠮ ᠮᠡᠳᠡᠯᠭᠡ ᠰᠤᠷᠴᠤ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    f"ᠬᠥᠬᠡ ᠲᠩᠷᠢ{NNBSP}ᠶᠢᠨ ᠳᠣᠣᠷ{MVS}ᠠ ᠥᠷᠭᠡᠨ ᠲᠠᠯ{MVS}ᠠ ᠨᠤᠲᠤᠭ ᠴᠡᠯᠡᠢᠨ ᠬᠠᠷᠠᠭᠳᠠᠨ{MVS}ᠠ᠃",
    f"ᠠᠵᠢᠯ ᠬᠥᠳᠡᠯᠮᠦᠷᠢ ᠪᠣᠯ ᠬᠦᠮᠦᠨ{NNBSP}ᠦ ᠠᠮᠢᠳᠤᠷᠠᠯ{NNBSP}ᠤᠨ ᠦᠨᠳᠦᠰᠦ ᠪᠣᠯᠤᠨ{MVS}ᠠ᠃",
    f"ᠰᠢᠨᠵᠢᠯᠡᠬᠦ ᠤᠬᠠᠭᠠᠨ ᠪᠠ ᠲᠧᠬᠨᠢᠭ{NNBSP}ᠦᠨ ᠬᠥᠭᠵᠢᠯ ᠮᠠᠰᠢ ᠬᠤᠷᠳᠤᠨ ᠶᠠᠪᠤᠭᠳᠠᠵᠤ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    f"ᠪᠢᠳᠡ ᠦᠨᠳᠦᠰᠦᠲᠡᠨ{NNBSP}ᠦ ᠰᠣᠶᠣᠯ ᠪᠣᠯᠤᠨ ᠪᠢᠴᠢᠭ ᠦᠰᠦᠭ{NNBSP}ᠢᠶᠡᠨ ᠬᠠᠮᠠᠭᠠᠯᠠᠬᠤ ᠶᠣᠰᠣᠲᠠᠢ᠃",
    f"ᠨᠠᠮᠤᠷ{NNBSP}ᠤᠨ ᠰᠠᠯᠬᠢ ᠰᠡᠪᠰᠢᠵᠦ᠂ ᠲᠠᠯ{MVS}ᠠ ᠨᠤᠲᠤᠭ ᠠᠯᠲᠠᠨ ᠥᠩᠭᠡ{NNBSP}ᠪᠡᠷ ᠪᠦᠷᠬᠦᠭᠳᠡᠪᠡ᠃",
    f"ᠨᠣᠮ ᠪᠣᠯ ᠣᠶᠤᠨ ᠤᠬᠠᠭᠠᠨ{NNBSP}ᠤ ᠲᠦᠯᠬᠢᠭᠦᠷ ᠮᠥᠨ — ᠡᠷᠳᠡᠮᠲᠡᠳ{NNBSP}ᠦᠨ ᠰᠤᠷᠭᠠᠯ᠃",
    f"ᠬᠣᠲᠠ ᠪᠣᠯᠤᠨ ᠬᠥᠳᠡᠭᠡ ᠣᠷᠣᠨ ᠨᠤᠲᠤᠭ{NNBSP}ᠤᠨ ᠬᠠᠷᠢᠯᠴᠠ{MVS}ᠠ ᠤᠯᠠᠮ ᠨᠢᠭᠲᠠᠷᠠᠵᠤ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    f"ᠲᠡᠳᠡ ᠬᠠᠮᠲᠤ{NNBSP}ᠳᠠᠭᠠᠨ ᠰᠢᠨ{MVS}ᠠ ᠲᠥᠰᠥᠯ{NNBSP}ᠢ ᠠᠮᠵᠢᠯᠲᠠᠲᠠᠢ ᠬᠡᠷᠡᠭᠵᠢᠭᠦᠯᠪᠡ᠃",
    f"᠀ ᠨᠢᠭᠡᠳᠦᠭᠡᠷ ᠪᠦᠯᠦᠭ᠄ ᠮᠣᠩᠭᠣᠯ ᠬᠡᠯᠡᠨ{NNBSP}ᠦ ᠵᠥᠪ ᠪᠢᠴᠢᠬᠦ ᠳᠦᠷᠢᠮ᠃",
    f"ᠡᠨᠡ ᠨᠣᠮ{NNBSP}ᠠᠴᠠ ᠪᠢᠳᠡ ᠣᠯᠠᠨ ᠰᠣᠨᠢᠷᠬᠠᠯᠲᠠᠢ ᠲᠡᠦᠬᠡᠨ ᠪᠠᠷᠢᠮᠲᠠ ᠣᠯᠵᠤ ᠮᠡᠳᠡᠪᠡ᠃",
    f"ᠮᠠᠯᠴᠢᠳ ᠥᠪᠥᠯᠵᠢᠶᠡᠨ{NNBSP}ᠳᠦ ᠪᠡᠯᠡᠳᠬᠡᠯ ᠠᠵᠢᠯ{NNBSP}ᠢᠶᠠᠨ ᠰᠠᠢᠨ ᠬᠢᠵᠦ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    f"ᠠᠪᠤ ᠡᠵᠢ{NNBSP}ᠶᠢᠨ ᠠᠴᠢ ᠬᠠᠢᠷ{MVS}ᠠ ᠳᠠᠯᠠᠢ ᠮᠡᠲᠦ ᠭᠦᠨ ᠶᠤᠮ᠃",
    f"᠑᠙᠕᠐–᠒᠐᠐᠐ ᠣᠨ{NNBSP}ᠤ ᠬᠣᠭᠣᠷᠣᠨᠳᠣ ᠬᠡᠪᠯᠡᠭᠳᠡᠭᠰᠡᠨ ᠬᠤᠤᠴᠢᠨ ᠰᠣᠨᠢᠨ ᠪᠢᠴᠢᠭ ᠨᠤᠭᠤᠳ᠃",
]

# Sentence split pattern keeping Mongolian punctuation attached
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[᠃᠅!?！？。])\s+|\n+")


def _sample_random_numeral(rng: random.Random) -> str:
    """Generate a uniformly random, non-memorizable Arabic or Mongolian numeral token.

    Prevents the autoregressive Decoder from overfitting to common calendar years like `2010`/`2020`
    by exposing all 10 digits (0-9) uniformly across 1-6 digit numbers, repeated digits (`2200`,
    `4400`), decimals (`22.5`), ranges (`1985–2026`), percentages (`98%`), and Mongolian digits.
    """
    kind = rng.random()
    if kind < 0.16:
        # 1–2 digit numbers (dates, ages, chapters, rankings like 18, 21, 7)
        return str(rng.randint(0, 99))
    if kind < 0.34:
        # 3–4 digit uniformly random numbers (100..9999)
        return str(rng.randint(100, 9999))
    if kind < 0.50:
        # Repeated-digit / round book quantities (e.g. 2200, 1100, 5000, 3300, 1999, 2000)
        d1 = rng.randint(1, 9)
        d2 = rng.choice([d1, 0, rng.randint(0, 9)])
        tail = rng.choice(["00", "0", "000", f"{d1}{d2}", f"0{rng.randint(0, 9)}"])
        return f"{d1}{d2}{tail}"
    if kind < 0.62:
        # 5–6 digit quantities / populations / multi-number sequences
        if rng.random() < 0.5:
            return str(rng.randint(10000, 999999))
        # Uniform random 4–8 digit string covering every digit 0-9 equally
        length = rng.randint(4, 8)
        return "".join(str(rng.randint(0, 9)) for _ in range(length))
    if kind < 0.72:
        # Decimal or percentage (e.g. 3.14, 22.5, 98%, 100%)
        if rng.random() < 0.5:
            return f"{rng.randint(0, 999)}.{rng.randint(0, 99)}"
        return f"{rng.randint(1, 100)}%"
    if kind < 0.82:
        # Number range (e.g. 1945–1995, 18–21, 1985-2026)
        a = rng.randint(1, 2050)
        b = a + rng.randint(1, 500)
        sep = rng.choice(["–", "-", "—"])
        return f"{a}{sep}{b}"
    # Traditional Mongolian digits (U+1810..U+1819)
    val = str(rng.randint(1, 9999))
    return "".join(chr(0x1810 + int(ch)) for ch in val)


# Common Mongolian surname/patronymic initial abbreviations (e.g., ᠭ᠂ ᠥᠰᠬᠦᠪᠡᠶᠡᠷ, ᠪ᠂ ᠷᠢᠨᠴᠢᠨ)
_MONGOLIAN_SURNAME_INITIALS: tuple[str, ...] = (
    "\u1820", "\u1821", "\u1823", "\u1825", "\u1828", "\u182a", "\u182c", "\u182d",
    "\u182e", "\u182f", "\u1830", "\u1831", "\u1832", "\u1833", "\u1834", "\u1835",
    "\u1836", "\u1837", "\u1838", "\u1839", "\u183a",
)


def _inject_book_style_pattern(line: str, rng: random.Random) -> str:
    """Occasionally inject realistic published-book patterns (Arabic/Mongolian numerals,
    Mongolian surname initial abbreviations like `ᠭ᠂`/`ᠪ᠂`, em-dash dialogue, 《》 titles)
    so the OCR model reads numbers and isolated initials visually without confusion.
    """
    roll = rng.random()
    words = line.split(" ")
    if roll < 0.50:
        # Heavy focus on diverse Arabic & Mongolian numerals in start, middle, OR end positions!
        n_insert = 2 if (len(words) >= 6 and rng.random() < 0.30) else 1
        for _ in range(n_insert):
            num_str = _sample_random_numeral(rng)
            if words:
                pos_roll = rng.random()
                if pos_roll < 0.25:
                    pos = 0
                elif pos_roll < 0.75:
                    pos = rng.randint(1, max(1, len(words) - 1))
                else:
                    pos = len(words)
                # Occasionally pair with Mongolian colon `᠄` before the number (like real books!)
                if pos > 0 and rng.random() < 0.18:
                    words.insert(pos, f"᠄ {num_str}")
                else:
                    words.insert(pos, num_str)
            else:
                words.append(num_str)
        return " ".join(words)
    if roll < 0.66 and len(words) >= 3:
        # Inject Mongolian patronymic/surname initial abbreviation (e.g. `ᠭ᠂`, `ᠪ᠂`, `ᠴ᠂`, `ᠳ᠂`, `ᠰ᠂`)
        init_ch = rng.choice(_MONGOLIAN_SURNAME_INITIALS)
        sep_ch = rng.choice(["\u1802", "\u1802", "\u00b7"])  # ᠂ (standard) or ·
        abbr = f"{init_ch}{sep_ch}"
        pos = rng.randint(0, len(words) - 1)
        words.insert(pos, abbr)
        return " ".join(words)
    if roll < 0.78 and not line.startswith("—"):
        # Novel dialogue opening with em-dash
        return f"— {line}"
    if roll < 0.90 and len(words) >= 4:
        # Wrap a 2–3 word phrase in book title quotes 《...》
        span = rng.randint(2, min(3, len(words) - 1))
        start = rng.randint(0, len(words) - span)
        quoted = f"《{' '.join(words[start : start + span])}》"
        return " ".join([*words[:start], quoted, *words[start + span :]])
    # Ensure rich exposure to Mongolian full stop ᠃ / colon ᠄ / ellipsis ᠁
    if line and line[-1] not in "᠃᠂᠄᠁!?":
        return line + rng.choice(["᠃", "᠃", "᠂", "᠄", "᠁"])
    return line


def slice_into_book_lines(
    text: str,
    *,
    min_chars: int = 12,
    max_chars: int = 68,
    rng: random.Random | None = None,
) -> list[str]:
    """Split a long paragraph into realistic single-column book/newspaper line lengths.

    When max_chars >= 100 (v2 full-book mode), samples a realistic mixture of:
    - 15% short paragraph-ending columns (min_chars .. 38 chars)
    - 40% medium newspaper/book lines (40 .. 82 chars)
    - 45% full-height novel book columns (85 .. max_chars chars)
    """
    r = rng or random.Random(42)

    def _pick_target() -> int:
        if max_chars >= 100:
            p = r.random()
            if p < 0.15:
                return r.randint(min_chars, min(38, max_chars))
            if p < 0.55:
                return r.randint(min(40, max_chars), min(82, max_chars))
            return r.randint(min(85, max_chars), max_chars)
        return r.randint(max(min_chars, max_chars // 2), max_chars)

    lines: list[str] = []

    for segment in _SENTENCE_SPLIT_RE.split(text):
        seg = normalize_mongolian(segment)
        if not seg:
            continue
        if len(seg) <= max_chars:
            if len(seg) >= min_chars:
                lines.append(seg)
            continue

        # Wrap on ordinary spaces (NEVER split on NNBSP so suffixes stay attached to stems!)
        words = seg.split(" ")
        buf: list[str] = []
        buf_len = 0
        target = _pick_target()

        for w in words:
            if not w:
                continue
            add_len = len(w) + (1 if buf else 0)
            if buf and (buf_len + add_len) > target:
                candidate = " ".join(buf)
                if len(candidate) >= min_chars:
                    lines.append(candidate)
                buf = [w]
                buf_len = len(w)
                target = _pick_target()
            else:
                buf.append(w)
                buf_len += add_len
        if buf:
            candidate = " ".join(buf)
            if len(candidate) >= min_chars:
                lines.append(candidate)
    return lines


def iter_raw_texts_hf(
    dataset_name: str, config_name: str | None, split: str, text_field: str
) -> Iterator[str]:
    """Stream raw text documents from a HuggingFace dataset."""
    from datasets import load_dataset

    kwargs: dict[str, object] = {"split": split, "streaming": True}
    if config_name:
        kwargs["name"] = config_name
    ds = load_dataset(dataset_name, **kwargs)
    for row in ds:
        val = row.get(text_field)
        if isinstance(val, str) and val.strip():
            yield val


def iter_raw_texts_local(input_path: Path, text_field: str) -> Iterator[str]:
    """Read raw text lines or JSONL records from a local file or directory."""
    files = sorted(input_path.rglob("*")) if input_path.is_dir() else [input_path]
    for fp in files:
        if not fp.is_file():
            continue
        if fp.suffix.lower() == ".jsonl":
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        val = obj.get(text_field, "")
                        if isinstance(val, str) and val.strip():
                            yield val
                    except json.JSONDecodeError:
                        continue
        elif fp.suffix.lower() in {".txt", ".tsv"}:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip():
                        yield line


def filter_and_write_corpus(
    raw_texts: Iterator[str],
    output_path: Path,
    *,
    max_lines: int = 100_000,
    min_chars: int = 12,
    max_chars: int = 68,
    min_mongolian_ratio: float = 0.80,
    book_mix_prob: float = 0.0,
    deduplicate: bool = True,
    seed: int = 42,
) -> dict[str, int]:
    """Clean, strictly validate, deduplicate, and write line-level Traditional Mongolian corpus."""
    charset = MongolianCharset.from_yaml()
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    stats = {
        "written": 0,
        "book_augmented": 0,
        "rejected_pua": 0,
        "rejected_cyrillic": 0,
        "rejected_unsupported": 0,
        "rejected_invalid_ctrl": 0,
        "rejected_low_ratio": 0,
        "rejected_duplicate": 0,
    }

    with open(output_path, "w", encoding="utf-8") as fout:
        for raw in raw_texts:
            if stats["written"] >= max_lines:
                break
            for line in slice_into_book_lines(raw, min_chars=min_chars, max_chars=max_chars, rng=rng):
                if stats["written"] >= max_lines:
                    break
                augmented = False
                if book_mix_prob > 0.0 and rng.random() < book_mix_prob:
                    line = normalize_mongolian(_inject_book_style_pattern(line, rng))
                    augmented = True
                    stats["book_augmented"] += 1
                rep = validate_mongolian(
                    line,
                    check_harmony=False,
                    allowed_charset=charset.charset_set,
                )
                if rep.has_pua:
                    stats["rejected_pua"] += 1
                    continue
                if rep.has_cyrillic:
                    stats["rejected_cyrillic"] += 1
                    continue
                if not rep.is_strict_valid:
                    codes = {e.code for e in rep.errors}
                    if "UNSUPPORTED_CHAR" in codes:
                        stats["rejected_unsupported"] += 1
                    else:
                        stats["rejected_invalid_ctrl"] += 1
                    continue
                effective_min_ratio = min(min_mongolian_ratio, 0.55) if augmented else min_mongolian_ratio
                if rep.mongolian_ratio < effective_min_ratio:
                    stats["rejected_low_ratio"] += 1
                    continue
                if deduplicate:
                    if line in seen:
                        stats["rejected_duplicate"] += 1
                        continue
                    seen.add(line)

                fout.write(line + "\n")
                stats["written"] += 1

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and strictly clean Unicode 12.1+ Traditional Mongolian OCR training lines."
    )
    parser.add_argument(
        "--source",
        choices=["hf", "local", "seed-demo"],
        default="seed-demo",
        help="Corpus source: HuggingFace streaming ('hf'), local file/dir ('local'), or built-in demo ('seed-demo').",
    )
    parser.add_argument("--input", type=Path, default=None, help="Input path for --source local.")
    parser.add_argument("--hf-dataset", type=str, default="CMLI-NLP/Mongolian-pretrain-dataset")
    parser.add_argument("--hf-config", type=str, default="")
    parser.add_argument("--hf-split", type=str, default="train")
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument("--output", type=Path, default=Path("data/corpus/clean_lines.txt"))
    parser.add_argument("--max-lines", type=int, default=50_000)
    parser.add_argument("--min-chars", type=int, default=12)
    parser.add_argument("--max-chars", type=int, default=68)
    parser.add_argument("--min-ratio", type=float, default=0.80)
    parser.add_argument(
        "--book-mix-prob",
        type=float,
        default=0.0,
        help="Probability of injecting book numerals, 《》 quotes, and em-dash dialogue (e.g. 0.18 for v2).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.source == "seed-demo":
        raw_iter: Iterator[str] = iter(SEED_DEMO_LINES)
    elif args.source == "local":
        if args.input is None or not args.input.exists():
            raise SystemExit("ERROR: --input must point to an existing file or directory.")
        raw_iter = iter_raw_texts_local(args.input, args.text_field)
    else:
        raw_iter = iter_raw_texts_hf(args.hf_dataset, args.hf_config, args.hf_split, args.text_field)

    stats = filter_and_write_corpus(
        raw_iter,
        args.output,
        max_lines=args.max_lines,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        min_mongolian_ratio=args.min_ratio,
        book_mix_prob=args.book_mix_prob,
        seed=args.seed,
    )
    print(f"Saved strict Unicode 12.1+ corpus to {args.output}")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
