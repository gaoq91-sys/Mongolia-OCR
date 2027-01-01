#!/usr/bin/env python3
"""Verify installed Traditional Mongolian fonts against Unicode 12.1+ shaping via HarfBuzz.

Why this matters:
Not all fonts claiming Traditional Mongolian support obey Unicode 12.1+ (UTN #57) OpenType
shaping rules for positional forms (isol/init/medi/fina), FVS1-3, MVS (U+180E), and NNBSP (U+202F).
Using a non-compliant or legacy PUA font for synthetic OCR training teaches the model wrong
glyph-to-codepoint mappings.

Usage:
    python scripts/verify_fonts.py
    python scripts/verify_fonts.py --font-dir /path/to/fonts --json-out outputs/verified_fonts.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# Core Hudum Mongolian letters U+1820..U+1842 (35 letters)
CORE_LETTERS = "".join(chr(cp) for cp in range(0x1820, 0x1843))
MONGOLIAN_DIGITS = "".join(chr(cp) for cp in range(0x1810, 0x181A))
MONGOLIAN_PUNCT = "\u1800\u1801\u1802\u1803\u1804\u1805\u180a"

# Shaping probes run in HarfBuzz LTR mode (matching Chromium `writing-mode: vertical-lr` shaping).
# We explicitly check BOTH Unicode 12.1+ `NNBSP (U+202F)` suffix shaping AND Inner Mongolia
# `MVS (U+180E)` suffix shaping (used by GLT / Oyun / Menk StdEx 8200 fonts) so every font
# renders 100% authentic case suffixes while ground-truth labels remain strictly Unicode 12.1+.
BASE_SHAPING_PROBES = [
    # 1. Positional shaping: isolated A vs medial A in "aba"
    ("positional_shaping", "\u1820", "\u182a\u1820\u182a", True),
    # 2. MVS shaping: "baina" with MVS (\u182a\u1820\u1822\u1828\u180e\u1820) vs without MVS
    ("mvs_baina", "\u182a\u1820\u1822\u1828\u180e\u1820", "\u182a\u1820\u1822\u1828\u1820", True),
    # 3. MVS shaping: "aga" with MVS (\u1820\u182d\u180e\u1820) vs without MVS
    ("mvs_aga", "\u1820\u182d\u180e\u1820", "\u1820\u182d\u1820", True),
    # 4. FVS1 on initial DA (\u1833\u1820 vs \u1833\u180b\u1820)
    ("fvs1_da_init", "\u1833\u1820", "\u1833\u180b\u1820", True),
    # 5. FVS1 on final A (\u1820\u182a\u1820 vs \u1820\u182a\u1820\u180b)
    ("fvs1_a_final", "\u1820\u182a\u1820", "\u1820\u182a\u1820\u180b", True),
    # 6. FVS1 on medial UE (\u182a\u1826\u182a vs \u182a\u1826\u180b\u182a)
    ("fvs1_ue_medi", "\u182a\u1826\u182a", "\u182a\u1826\u180b\u182a", True),
]

# Decorative / hollow / seal-art font substrings that rarely appear in real book/newspaper body text
_DECORATIVE_PATTERNS = (
    "hadag", "durbeljin", "qasvt", "tamagan", "ebhemel", "dabhvr",
    "hvb", "joosun", "galvvn", "galt", "booxan", "jabsar", "vranhar",
    "deedhar", "qingjian", "tvsvlt",
)
_BOOK_BODY_PATTERNS = (
    "noto", "sonin", "qagan", "biansung", "ganjvvr", "garqag", "mqg", "mmb",
    "msn", "mer", "mqd", "mqi", "mqm", "msh", "mtr", "mvy", "mld", "mlu",
    "baiti", "oyun", "onon", "mongolvlvs", "buriyad", "tergel", "narin",
)

_GLYPH_ID_RE = re.compile(r"(\d+)=\d+")
_GLYPH_NAME_RE = re.compile(r"([A-Za-z0-9_.-]+)=\d+")


def classify_font_tier(font_name: str) -> str:
    """Categorize font into 'book_body', 'headline_or_other', or 'decorative'."""
    low = font_name.lower()
    if any(p in low for p in _DECORATIVE_PATTERNS):
        return "decorative"
    if any(p in low for p in _BOOK_BODY_PATTERNS):
        return "book_body"
    return "headline_or_other"


@dataclass
class FontAuditResult:
    path: str
    name: str
    status: str  # "PASS", "PARTIAL", "FAIL"
    suffix_separator: str  # "202F" (Unicode 12.1+ NNBSP), "180E" (GLT/Oyun/Menk MVS), or "NONE"
    style_tier: str  # "book_body", "headline_or_other", "decorative"
    core_letter_coverage: float
    digit_coverage: float
    punct_coverage: float
    notdef_in_sample: int
    passed_probes: list[str]
    failed_probes: list[str]
    notes: str = ""


def _run_hb_shape_batch(
    font_path: Path, lines: list[str], *, glyph_names: bool = False
) -> list[list[str]]:
    """Run one hb-shape process per font in LTR mode (matching Chromium vertical-lr)."""
    cmd = [
        "hb-shape",
        "--script=mong",
        "--direction=ltr",
        "--no-positions",
        str(font_path),
    ]
    if not glyph_names:
        cmd.insert(3, "--no-glyph-names")
    res = subprocess.run(
        cmd,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return [[] for _ in lines]
    out_lines = res.stdout.splitlines()
    pattern = _GLYPH_NAME_RE if glyph_names else _GLYPH_ID_RE
    return [
        [m.group(1) for m in pattern.finditer(out_lines[i] if i < len(out_lines) else "")]
        for i in range(len(lines))
    ]


def _detect_suffix_separator(font_path: Path) -> str:
    """Determine whether the font shapes case suffixes (-un, -du) via U+202F or U+180E.

    A valid suffix separator must:
    1. Change the glyph of `-un` (U+1824 U+1828) and `-du` (U+1833 U+1824) compared to normal space.
    2. NOT emit an editorial error box glyph (`MMSC`).
    """
    probes = [
        "\u182e\u1823\u1829\u182d\u1823\u182f \u1824\u1828",      # space + un (word-initial baseline)
        "\u182e\u1823\u1829\u182d\u1823\u182f\u202f\u1824\u1828",  # NNBSP + un
        "\u182e\u1823\u1829\u182d\u1823\u182f\u180e\u1824\u1828",  # MVS + un
        "\u1823\u1828 \u1833\u1824",                               # space + du (word-initial baseline)
        "\u1823\u1828\u202f\u1833\u1824",                          # NNBSP + du
        "\u1823\u1828\u180e\u1833\u1824",                          # MVS + du
    ]
    out = _run_hb_shape_batch(font_path, probes, glyph_names=True)
    if any(not g or ".notdef" in g for g in out):
        return "NONE"

    un_space, un_202f, un_180e = out[0], out[1], out[2]
    du_space, du_202f, du_180e = out[3], out[4], out[5]

    def _suffix_tail(glyphs: list[str]) -> tuple[str, str]:
        return (glyphs[-2], glyphs[-1]) if len(glyphs) >= 2 else ("", "")

    def _has_mmsc(glyphs: list[str]) -> bool:
        return any("MMSC" in g for g in glyphs)

    # Prefer strict Unicode 12.1+ U+202F when it properly shapes suffixes without MMSC box
    ok_202f = (
        (not _has_mmsc(un_202f))
        and (not _has_mmsc(du_202f))
        and (_suffix_tail(un_202f) != _suffix_tail(un_space))
        and (_suffix_tail(du_202f) != _suffix_tail(du_space))
    )
    if ok_202f:
        return "202F"

    # Otherwise check Inner Mongolia TMVS (U+180E) suffix shaping (used by GLT / Oyun / Menk StdEx)
    ok_180e = (
        (not _has_mmsc(un_180e))
        and (not _has_mmsc(du_180e))
        and (_suffix_tail(un_180e) != _suffix_tail(un_space))
        and (_suffix_tail(du_180e) != _suffix_tail(du_space))
    )
    if ok_180e:
        return "180E"

    return "NONE"


def audit_font(font_path: Path) -> FontAuditResult:
    """Audit a single font file for Traditional Mongolian shaping & suffix compliance."""
    suffix_sep = _detect_suffix_separator(font_path)
    sep_char = "\u180e" if suffix_sep == "180E" else "\u202f"

    sample_sentence = (
        "\u182e\u1823\u1829\u182d\u1823\u182f "
        f"\u182a\u1822\u1834\u1822\u182d{sep_char}\u1826\u1828 "
        "\u1830\u1824\u1837\u182d\u1820\u182d\u1824\u182f\u1822 "
        "\u182a\u1820\u1822\u1828\u180e\u1820\u1803"
    )
    batch_inputs: list[str] = (
        list(CORE_LETTERS)
        + list(MONGOLIAN_DIGITS)
        + list(MONGOLIAN_PUNCT)
        + [sample_sentence]
    )
    for _, str_a, str_b, _ in BASE_SHAPING_PROBES:
        batch_inputs.append(str_a)
        batch_inputs.append(str_b)

    batch_out = _run_hb_shape_batch(font_path, batch_inputs, glyph_names=False)
    idx = 0

    def _slice_cov(count: int) -> float:
        nonlocal idx
        present = sum(
            1 for gids in batch_out[idx : idx + count] if gids and any(g != "0" for g in gids)
        )
        idx += count
        return present / count if count else 1.0

    core_cov = _slice_cov(len(CORE_LETTERS))
    digit_cov = _slice_cov(len(MONGOLIAN_DIGITS))
    punct_cov = _slice_cov(len(MONGOLIAN_PUNCT))

    sample_gids = batch_out[idx]
    idx += 1
    notdef_count = sum(1 for g in sample_gids if g == "0") if sample_gids else len(sample_sentence)

    passed: list[str] = []
    failed: list[str] = []
    if suffix_sep != "NONE":
        passed.append(f"case_suffix_{suffix_sep}")
    else:
        failed.append("case_suffix")

    for probe_name, _str_a, _str_b, expect_diff in BASE_SHAPING_PROBES:
        gids_a = batch_out[idx]
        gids_b = batch_out[idx + 1]
        idx += 2
        if not gids_a or not gids_b:
            failed.append(probe_name)
            continue
        has_notdef = ("0" in gids_a) or ("0" in gids_b)
        is_diff = gids_a != gids_b
        if (not has_notdef) and (is_diff == expect_diff):
            passed.append(probe_name)
        else:
            failed.append(probe_name)

    notes = ""
    if core_cov < 0.95 or notdef_count > 0 or "positional_shaping" in failed or suffix_sep == "NONE":
        status = "FAIL"
        notes = f"Failed critical shaping ({', '.join(failed) or 'missing glyphs'})."
    elif len(failed) == 0:
        status = "PASS"
        notes = f"Verified shaping (suffix={suffix_sep}, positional + MVS + FVS)."
    else:
        status = "PARTIAL"
        notes = f"Core + suffix={suffix_sep} work; FVS probe diff: {', '.join(failed)}."

    return FontAuditResult(
        path=str(font_path),
        name=font_path.stem,
        status=status,
        suffix_separator=suffix_sep,
        style_tier=classify_font_tier(font_path.stem),
        core_letter_coverage=round(core_cov, 3),
        digit_coverage=round(digit_cov, 3),
        punct_coverage=round(punct_cov, 3),
        notdef_in_sample=notdef_count,
        passed_probes=passed,
        failed_probes=failed,
        notes=notes,
    )


def discover_system_mongolian_fonts() -> list[Path]:
    """Use fc-list to discover fonts containing U+1820 (Mongolian letter A)."""
    fc_list = shutil.which("fc-list")
    if not fc_list:
        return []
    res = subprocess.run(
        [fc_list, ":charset=1820", "file"],
        capture_output=True,
        text=True,
        check=False,
    )
    paths: list[Path] = []
    seen: set[Path] = set()
    for line in res.stdout.splitlines():
        raw = line.split(":")[0].strip()
        if not raw:
            continue
        p = Path(raw)
        # Skip CJK system collections that only include bare fallback Mongolian glyphs
        if p.suffix.lower() not in {".ttf", ".otf"}:
            continue
        if p not in seen and p.exists():
            seen.add(p)
            paths.append(p)
    return sorted(paths)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit Traditional Mongolian fonts for Unicode 12.1+ HarfBuzz shaping compliance."
    )
    parser.add_argument(
        "--font-dir",
        type=Path,
        default=None,
        help="Optional directory of .ttf/.otf fonts to audit (defaults to fc-list discovery).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full audit report as JSON.",
    )
    args = parser.parse_args()

    if not shutil.which("hb-shape"):
        print(
            "ERROR: `hb-shape` (HarfBuzz CLI) is required. Install via `brew install harfbuzz` "
            "or `apt-get install libharfbuzz-bin`.",
            file=sys.stderr,
        )
        return 1

    if args.font_dir is not None:
        fonts = sorted(
            p for p in args.font_dir.rglob("*") if p.suffix.lower() in {".ttf", ".otf"}
        )
    else:
        fonts = discover_system_mongolian_fonts()

    if not fonts:
        print("No Traditional Mongolian .ttf/.otf fonts found.")
        return 1

    results = [audit_font(fp) for fp in fonts]
    results.sort(key=lambda r: ({"PASS": 0, "PARTIAL": 1, "FAIL": 2}[r.status], r.name))

    print(f"\nAudited {len(results)} Traditional Mongolian fonts:\n")
    print(f"{'STATUS':<8} {'SEP':<5} {'TIER':<17} {'PROBES':<7} {'FONT NAME':<30} NOTES")
    print("-" * 115)
    total_probes = len(BASE_SHAPING_PROBES) + 1
    for r in results:
        probe_str = f"{len(r.passed_probes)}/{total_probes}"
        print(
            f"{r.status:<8} {r.suffix_separator:<5} {r.style_tier:<17} {probe_str:<7} "
            f"{r.name:<30} {r.notes}"
        )

    pass_cnt = sum(1 for r in results if r.status == "PASS")
    part_cnt = sum(1 for r in results if r.status == "PARTIAL")
    fail_cnt = sum(1 for r in results if r.status == "FAIL")
    print(f"\nSummary: PASS={pass_cnt}, PARTIAL={part_cnt}, FAIL={fail_cnt}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
        print(f"Saved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
