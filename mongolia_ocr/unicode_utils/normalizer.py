"""Strict Unicode 12.1+ (GB/T 26226) normalization, validation & vowel-harmony checks."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from .constants import (
    FEMININE_VOWELS,
    FVS_CHARS,
    MASCULINE_VOWELS,
    MVS,
    MVS_FOLLOWING_VOWELS,
    MVS_PRECEDING_CONSONANTS,
    NIRUGU,
    NNBSP,
    NNBSP_CONFUSABLE_SPACES,
    POSITIONAL_VALID_FVS_MAP,
    VALID_FVS_MAP,
    ZWJ,
    is_cyrillic_char,
    is_mongolian_block,
    is_mongolian_letter,
    is_pua_char,
)

Severity = Literal["error", "warning"]
EncodingStandard = Literal["unicode_12_1", "mw_gb26226"]
LetterPosition = Literal["isol", "init", "medi", "fina"]

_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MONGOLIAN_WORD_RE = re.compile(r"[\u1820-\u1842\u180a-\u180f\u200c\u200d]+")
_NNBSP_CLOSING_PUNCT = "》〉）)』」】]”’\"'»›"
_UNAMBIGUOUS_NNBSP_SUFFIX_RE = re.compile(
    r"(?<=[\u1820-\u1842\u180b-\u180d\u180f\u1810-\u18190-9》〉）)』」】\]”’\"'»›])"
    r" "
    r"(?=("
    r"\u1832\u1826|\u1832\u1824|\u1833\u1826|\u1833\u1824|"  # ᠲᠦ ᠲᠤ ᠳᠦ ᠳᠤ
    r"\u1826\u1828|\u1824\u1828|\u1836\u1822\u1828|\u1836\u1822|"  # ᠦᠨ ᠤᠨ ᠶᠢᠨ ᠶᠢ
    r"\u1821\u1834\u1821|\u1820\u1834\u1820|"  # ᠡᠴᠡ ᠠᠴᠠ
    r"\u1822\u1836\u1820\u1837|\u1822\u1836\u1821\u1837|"  # ᠢᠶᠠᠷ ᠢᠶᠡᠷ
    r"\u1822\u1836\u1820\u1828|\u1822\u1836\u1821\u1828|"  # ᠢᠶᠠᠨ ᠢᠶᠡᠨ
    r"\u1833\u1820\u182d\u1820\u1828|\u1833\u1821\u182d\u1821\u1828|"  # ᠳᠠᠭᠠᠨ ᠳᠡᠭᠡᠨ
    r"\u1832\u1820\u182d\u1820\u1828|\u1832\u1821\u182d\u1821\u1828|"  # ᠲᠠᠭᠠᠨ ᠲᠡᠭᠡᠨ
    r"\u1833\u1820\u182c\u1822|\u1833\u1821\u182c\u1822|"  # ᠳᠠᠬᠢ ᠳᠡᠬᠢ
    r"\u1832\u1820\u182c\u1822|\u1832\u1821\u182c\u1822|"  # ᠲᠠᠬᠢ ᠲᠡᠬᠢ
    r"\u1832\u1820\u1836|\u1832\u1821\u1836|\u1832\u1820\u1822|\u1832\u1821\u1822"  # ᠲᠠᠶ ᠲᠡᠶ ᠲᠠᠢ ᠲᠡᠢ
    r")(?=$|[\s\u202f\u1800-\u1805《》〈〉（）()「」『』【】\[\],;:!?，。；：！？—\-]))"
)
_WRAPPED_LINE_START_SUFFIX_RE = re.compile(
    r"^("
    r"\u1822|\u1824|\u1826|"  # ᠢ ᠤ ᠦ (single-letter accusative/genitive wrapped to next column)
    r"\u1832\u1826|\u1832\u1824|\u1833\u1826|\u1833\u1824|"  # ᠲᠦ ᠲᠤ ᠳᠦ ᠳᠤ
    r"\u1826\u1828|\u1824\u1828|\u1836\u1822\u1828|\u1836\u1822|"  # ᠦᠨ ᠤᠨ ᠶᠢᠨ ᠶᠢ
    r"\u1821\u1834\u1821|\u1820\u1834\u1820|"  # ᠡᠴᠡ ᠠᠴᠠ
    r"\u182a\u1820\u1837|\u182a\u1821\u1837|"  # ᠪᠠᠷ ᠪᠡᠷ
    r"\u182a\u1820\u1828|\u182a\u1821\u1828|"  # ᠪᠠᠨ ᠪᠡᠨ
    r"\u1822\u1836\u1820\u1837|\u1822\u1836\u1821\u1837|"  # ᠢᠶᠠᠷ ᠢᠶᠡᠷ
    r"\u1822\u1836\u1820\u1828|\u1822\u1836\u1821\u1828|"  # ᠢᠶᠠᠨ ᠢᠶᠡᠨ
    r"\u1833\u1820\u182d\u1820\u1828|\u1833\u1821\u182d\u1821\u1828|"  # ᠳᠠᠭᠠᠨ ᠳᠡᠭᠡᠨ
    r"\u1832\u1820\u182d\u1820\u1828|\u1832\u1821\u182d\u1821\u1828|"  # ᠲᠠᠭᠠᠨ ᠲᠡᠭᠡᠨ
    r"\u1833\u1820\u182c\u1822|\u1833\u1821\u182c\u1822|"  # ᠳᠠᠬᠢ ᠳᠡᠬᠢ
    r"\u1832\u1820\u182c\u1822|\u1832\u1821\u182c\u1822|"  # ᠲᠠᠬᠢ ᠲᠡᠬᠢ
    r"\u1832\u1820\u1836|\u1832\u1821\u1836|\u1832\u1820\u1822|\u1832\u1821\u1822|"  # ᠲᠠᠶ ᠲᠡᠶ ᠲᠠᠢ ᠲᠡᠢ
    r"\u182f\u1824\u182d\u180e\u1820|\u182f\u1826\u182d\u1821"  # ᠯᠤᠭ᠎ᠠ ᠯᠦᠭᠡ
    r")(?=$|[\s\u202f\u1800-\u1805《》〈〉（）()「」『』【】\[\],;:!?，。；：！？—\-])"
)
_SPACE_BEFORE_MONG_PUNCT_RE = re.compile(r" +([\u1801\u1802\u1803\u1804\u1805])")
_MONG_ELLIPSIS_ASCII_RE = re.compile(r"(?:\.{3,}|\u2026+)")
_DOUBLE_DOT_RE = re.compile(r"(?<!\d)\.\.(?!\d)")
_ASCII_PERIOD_RE = re.compile(r"(?<!\d)[.。](?!\d)")
_ASCII_COMMA_RE = re.compile(r"(?<!\d)[,，](?!\d)")
_ASCII_COLON_RE = re.compile(r"(?<!\d)[:：](?!\d)")


def _is_joining_mongolian_char(ch: str) -> bool:
    """Return True if character joins cursively with an adjacent Mongolian letter."""
    return is_mongolian_letter(ch) or ch in (NIRUGU, ZWJ)


def _letter_position_in_text(chars: list[str] | str, letter_idx: int) -> LetterPosition:
    """Determine the cursive positional form ('isol', 'init', 'medi', 'fina') of a Mongolian letter.

    Properly accounts for FVS attached to the letter or its predecessor, and treats NNBSP, MVS,
    ZWNJ, spaces, and punctuation as joining breaks.
    """
    n = len(chars)
    # Look backward past any FVS attached to the preceding letter
    left = letter_idx - 1
    while left >= 0 and chars[left] in FVS_CHARS:
        left -= 1
    joins_prev = left >= 0 and _is_joining_mongolian_char(chars[left])

    # Look forward past any FVS attached to this letter
    right = letter_idx + 1
    while right < n and chars[right] in FVS_CHARS:
        right += 1
    joins_next = right < n and _is_joining_mongolian_char(chars[right])

    if joins_prev and joins_next:
        return "medi"
    if joins_prev:
        return "fina"
    if joins_next:
        return "init"
    return "isol"


def normalize_mongolian_punctuation(text: str) -> str:
    """Replace stray ASCII/CJK punctuation in Mongolian prose with authentic Mongolian punctuation.

    Preserves numeric punctuation inside Arabic digits (e.g. `3.14`, `1,200`, `12:30`), while
    converting prose `.` / `。` -> `᠃`, `,` / `，` -> `᠂`, `:` / `：` -> `᠄`, and `...` / `…` -> `᠁`.
    """
    if not text:
        return ""
    s = _MONG_ELLIPSIS_ASCII_RE.sub("\u1801", text)
    s = _DOUBLE_DOT_RE.sub("\u1803", s)
    s = _ASCII_PERIOD_RE.sub("\u1803", s)
    s = _ASCII_COMMA_RE.sub("\u1802", s)
    s = _ASCII_COLON_RE.sub("\u1804", s)
    s = _SPACE_BEFORE_MONG_PUNCT_RE.sub(r"\1", s)
    return s


@dataclass(frozen=True)
class ValidationIssue:
    """Single encoding or linguistic issue detected during validation."""

    code: str
    severity: Severity
    position: int
    message: str
    snippet: str = ""


@dataclass
class ValidationReport:
    """Structured report on whether a text conforms to strict Unicode 12.1+ Mongolian."""

    text: str
    issues: list[ValidationIssue] = field(default_factory=list)
    mongolian_char_count: int = 0
    total_non_space_count: int = 0
    has_pua: bool = False
    has_cyrillic: bool = False

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def is_strict_valid(self) -> bool:
        """True iff zero hard encoding errors (no PUA, no Cyrillic, valid FVS/MVS/NNBSP)."""
        return len(self.errors) == 0

    @property
    def mongolian_ratio(self) -> float:
        if self.total_non_space_count == 0:
            return 0.0
        return self.mongolian_char_count / self.total_non_space_count


def normalize_mongolian(
    text: str,
    *,
    drop_invalid_fvs: bool = True,
    positional_fvs: bool = True,
    normalize_punctuation: bool = True,
    fix_confusable_nnbsp: bool = True,
    fix_case_suffix_nnbsp: bool = True,
    collapse_spaces: bool = True,
) -> str:
    """Canonicalize Traditional Mongolian text to strict Unicode 12.1+ form.

    Designed to be 100% deterministic and idempotent:
        normalize_mongolian(normalize_mongolian(x)) == normalize_mongolian(x)

    Operations:
    1. Apply Unicode NFC (safe for U+1800–U+18AF, normalizes any stray punctuation).
    2. Strip invisible BOM (U+FEFF) and soft hyphen (U+00AD).
    3. Convert confusable non-breaking/thin spaces (e.g. U+00A0, U+2009) immediately
       preceding a Mongolian letter into canonical NNBSP (U+202F), and elsewhere into
       ordinary ASCII space.
    4. Remove duplicate consecutive FVS, stray FVS not following a Mongolian letter,
       and (when drop_invalid_fvs=True) FVS not allowed for that letter (and position
       when positional_fvs=True) per Unicode 12.1+/14.0 StandardizedVariants.
    5. Convert stray prose ASCII/CJK punctuation to authentic Mongolian punctuation
       (᠂ ᠃ ᠄ ᠁) while keeping numeric decimals/ratios intact (when normalize_punctuation=True).
    6. Collapse repeated ordinary spaces and strip line-boundary spaces.
    """
    if not text:
        return ""

    # 1. NFC & strip BOM / stray zero-width space U+200B / soft hyphen
    s = unicodedata.normalize("NFC", text)
    s = s.replace("\ufeff", "").replace("\u200b", "").replace("\u00ad", "")

    # 2. Normalize confusable spaces (NBSP / thin space -> NNBSP before Mongolian letter)
    if fix_confusable_nnbsp:
        chars = list(s)
        n = len(chars)
        for i, ch in enumerate(chars):
            if ch in NNBSP_CONFUSABLE_SPACES:
                prev_is_stem = i > 0 and (
                    is_mongolian_letter(chars[i - 1])
                    or chars[i - 1] in FVS_CHARS
                    or ("\u1810" <= chars[i - 1] <= "\u1819")
                    or chars[i - 1].isdigit()
                    or chars[i - 1] in _NNBSP_CLOSING_PUNCT
                )
                next_is_mong = (i + 1) < n and is_mongolian_letter(chars[i + 1])
                chars[i] = NNBSP if (prev_is_stem and next_is_mong) else " "
        s = "".join(chars)

    # 3. Clean stray / duplicate / positionally invalid FVS sequences
    # First pass removes leading, duplicate, and non-letter-following FVS
    cleaned: list[str] = []
    for ch in s:
        if ch in FVS_CHARS:
            if not cleaned:
                continue
            prev = cleaned[-1]
            if prev in FVS_CHARS or not is_mongolian_letter(prev):
                continue
        cleaned.append(ch)

    if drop_invalid_fvs:
        out: list[str] = []
        for idx, ch in enumerate(cleaned):
            if ch in FVS_CHARS:
                prev_idx = idx - 1
                prev = cleaned[prev_idx]
                if positional_fvs:
                    pos = _letter_position_in_text(cleaned, prev_idx)
                    allowed_pos = POSITIONAL_VALID_FVS_MAP.get(prev, {}).get(pos)
                    if not allowed_pos or ch not in allowed_pos:
                        continue
                else:
                    allowed = VALID_FVS_MAP.get(prev)
                    if not allowed or ch not in allowed:
                        continue
            out.append(ch)
        s = "".join(out)
    else:
        s = "".join(cleaned)

    # 4. Collapse consecutive NNBSP into a single NNBSP
    while NNBSP + NNBSP in s:
        s = s.replace(NNBSP + NNBSP, NNBSP)

    # 5. Normalize stray prose punctuation to authentic Mongolian punctuation (᠂ ᠃ ᠄ ᠁)
    if normalize_punctuation:
        s = normalize_mongolian_punctuation(s)

    # 6. Collapse ordinary spaces (preserving NNBSP!) and strip outer whitespace
    if collapse_spaces:
        s = _MULTI_SPACE_RE.sub(" ", s)
        # Remove ordinary space adjacent to NNBSP (e.g. "word \u202fsuffix" -> "word\u202fsuffix")
        s = s.replace(" " + NNBSP, NNBSP).replace(NNBSP + " ", NNBSP)
        s = s.strip(" \t\r\n").rstrip(NNBSP)
        # Preserve leading NNBSP only when it introduces a wrapped column-initial Mongolian suffix
        if s.startswith(NNBSP) and not (len(s) >= 2 and is_mongolian_letter(s[1])):
            s = s.lstrip(NNBSP)

    # 7. Restore canonical NNBSP before unambiguous case suffixes (e.g. `》 ᠲᠦ` -> `》 ᠲᠦ`)
    if fix_case_suffix_nnbsp:
        s = _UNAMBIGUOUS_NNBSP_SUFFIX_RE.sub(NNBSP, s)

    return s


def restore_wrapped_column_suffix_nnbsp(prev_line: str, cur_line: str) -> str:
    """Restore leading NNBSP (U+202F) when a case suffix wraps to the top of the next column.

    In Traditional Mongolian vertical book typesetting, when a noun stem ends at the bottom
    of column `k` and its case suffix (e.g. ` ᠢ`, ` ᠤᠨ`, ` ᠳᠤ`, ` ᠲᠦ`, ` ᠪᠠᠨ`) wraps onto
    the very top of column `k+1`, the wrapped suffix MUST keep its leading `NNBSP (U+202F)`
    so OpenType renders its authentic suffix-initial form instead of a standalone isolated form.
    """
    if not prev_line or not cur_line or cur_line.startswith(NNBSP):
        return cur_line
    prev_tail = prev_line.rstrip(" \t\r\n")
    if not prev_tail:
        return cur_line
    last_ch = prev_tail[-1]
    prev_ends_stem = (
        is_mongolian_letter(last_ch)
        or last_ch in FVS_CHARS
        or ("\u1810" <= last_ch <= "\u1819")
        or last_ch.isdigit()
        or last_ch in _NNBSP_CLOSING_PUNCT
    )
    if not prev_ends_stem:
        return cur_line
    if _WRAPPED_LINE_START_SUFFIX_RE.match(cur_line):
        return NNBSP + cur_line
    return cur_line


def unicode_12_1_to_mw(text: str) -> str:
    """Convert canonical Unicode 12.1+ Traditional Mongolian to MW (民委共享工程 / GB/T 26226-2010).

    Used by Menksoft (蒙科立 8200), Oyun (奥云), and GLT publishing workflows where case suffixes
    are separated with `U+180E` (TMVS) instead of `U+202F` (NNBSP).
    """
    canon = normalize_mongolian(text)
    return canon.replace(NNBSP, MVS)


def mw_to_unicode_12_1(text: str) -> str:
    """Convert MW (民委共享工程 / GB/T 26226-2010 / Menksoft) Mongolian to canonical Unicode 12.1+.

    Distinguishes authentic word-final MVS (`U+180E` immediately before final `A`/`E`, e.g.
    `ᠪᠠᠢᠨ᠎ᠠ`) from MW case-suffix separators (`U+180E` before case suffixes like `-un`, `-ün`,
    `-du`, `-tu`, `-yin`, `-u`, `-ü`, `-i`, `-iyan`, `-bar`), restoring canonical `NNBSP (U+202F)`.
    """
    if not text:
        return ""
    chars = list(text)
    n = len(chars)
    for i, ch in enumerate(chars):
        if ch != MVS:
            continue
        nxt = chars[i + 1] if (i + 1) < n else ""
        after_nxt = chars[i + 2] if (i + 2) < n else ""
        # Authentic MVS precedes a single word-final A (U+1820) or E (U+1821)
        is_true_mvs = nxt in MVS_FOLLOWING_VOWELS and not (
            after_nxt and (is_mongolian_letter(after_nxt) or after_nxt in FVS_CHARS)
        )
        if not is_true_mvs and nxt and is_mongolian_letter(nxt):
            chars[i] = NNBSP
    return normalize_mongolian("".join(chars))


def convert_mongolian_standard(text: str, target: EncodingStandard = "unicode_12_1") -> str:
    """Convert Traditional Mongolian text to the requested standard ('unicode_12_1' or 'mw_gb26226')."""
    if target == "mw_gb26226":
        return unicode_12_1_to_mw(text)
    return mw_to_unicode_12_1(text)


def check_word_vowel_harmony(word: str) -> Literal["masculine", "feminine", "neuter", "mixed"]:
    """Classify a single Traditional Mongolian word stem by vowel harmony."""
    has_masc = any(ch in MASCULINE_VOWELS for ch in word)
    has_fem = any(ch in FEMININE_VOWELS for ch in word)
    if has_masc and has_fem:
        return "mixed"
    if has_masc:
        return "masculine"
    if has_fem:
        return "feminine"
    return "neuter"


def validate_mongolian(
    text: str,
    *,
    check_harmony: bool = True,
    allowed_charset: frozenset[str] | None = None,
) -> ValidationReport:
    """Validate whether text strictly complies with Unicode 12.1+ Traditional Mongolian.

    Hard errors (fail strict compliance):
    - PUA_CHAR: Legacy non-standard encoding (e.g. Menksoft PUA U+E234–U+E34F)
    - CYRILLIC_CHAR: Cyrillic Mongolian leakage
    - INVALID_FVS / STRAY_FVS: FVS not following a legal base letter per Unicode 12.1+/14.0
    - INVALID_MVS: MVS (U+180E) not followed by final A (U+1820) or E (U+1821)
    - INVALID_NNBSP: NNBSP not connecting a Mongolian word stem to a Mongolian letter
    - UNSUPPORTED_CHAR: Character outside allowed_charset (if provided)

    Soft warnings (flagged for human review / LM checks, not automatic rejection):
    - UNUSUAL_MVS_PRECEDING: MVS preceded by a non-standard consonant
    - VOWEL_HARMONY_MIXED: Single stem mixes masculine and feminine vowels (common in compounds/loanwords)
    """
    report = ValidationReport(text=text)
    n = len(text)

    for i, ch in enumerate(text):
        if not ch.isspace() and ch != NNBSP:
            report.total_non_space_count += 1
            if is_mongolian_block(ch):
                report.mongolian_char_count += 1

        snippet = text[max(0, i - 3) : min(n, i + 4)]

        if is_pua_char(ch):
            report.has_pua = True
            report.issues.append(
                ValidationIssue(
                    code="PUA_CHAR",
                    severity="error",
                    position=i,
                    message=f"Private Use Area character U+{ord(ch):04X} (legacy non-Unicode encoding).",
                    snippet=snippet,
                )
            )
            continue

        if is_cyrillic_char(ch):
            report.has_cyrillic = True
            report.issues.append(
                ValidationIssue(
                    code="CYRILLIC_CHAR",
                    severity="error",
                    position=i,
                    message=f"Cyrillic character U+{ord(ch):04X} detected.",
                    snippet=snippet,
                )
            )
            continue

        if allowed_charset is not None and ch not in allowed_charset:
            report.issues.append(
                ValidationIssue(
                    code="UNSUPPORTED_CHAR",
                    severity="error",
                    position=i,
                    message=f"Character {ch!r} (U+{ord(ch):04X}) is outside v1.0 charset.",
                    snippet=snippet,
                )
            )

        # FVS checks
        if ch in FVS_CHARS:
            if i == 0 or not is_mongolian_letter(text[i - 1]):
                report.issues.append(
                    ValidationIssue(
                        code="STRAY_FVS",
                        severity="error",
                        position=i,
                        message=f"FVS U+{ord(ch):04X} does not immediately follow a Mongolian letter.",
                        snippet=snippet,
                    )
                )
            else:
                prev = text[i - 1]
                pos = _letter_position_in_text(text, i - 1)
                allowed_pos = POSITIONAL_VALID_FVS_MAP.get(prev, {}).get(pos)
                if not allowed_pos or ch not in allowed_pos:
                    report.issues.append(
                        ValidationIssue(
                            code="INVALID_FVS",
                            severity="error",
                            position=i,
                            message=(
                                f"FVS U+{ord(ch):04X} is not a valid Unicode 12.1+/14.0 {pos} "
                                f"variant for base letter U+{ord(prev):04X}."
                            ),
                            snippet=snippet,
                        )
                    )

        # MVS (U+180E) checks
        if ch == MVS:
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if (i + 1) < n else ""
            after_next = text[i + 2] if (i + 2) < n else ""

            if next_ch not in MVS_FOLLOWING_VOWELS:
                report.issues.append(
                    ValidationIssue(
                        code="INVALID_MVS",
                        severity="error",
                        position=i,
                        message="MVS (U+180E) must immediately precede A (U+1820) or E (U+1821).",
                        snippet=snippet,
                    )
                )
            elif after_next and is_mongolian_letter(after_next):
                report.issues.append(
                    ValidationIssue(
                        code="INVALID_MVS",
                        severity="error",
                        position=i,
                        message="MVS + A/E must be word-final (cannot be followed by another Mongolian letter).",
                        snippet=snippet,
                    )
                )
            if not prev_ch or not is_mongolian_letter(prev_ch):
                report.issues.append(
                    ValidationIssue(
                        code="INVALID_MVS",
                        severity="error",
                        position=i,
                        message="MVS (U+180E) must follow a Mongolian consonant.",
                        snippet=snippet,
                    )
                )
            elif prev_ch not in MVS_PRECEDING_CONSONANTS:
                report.issues.append(
                    ValidationIssue(
                        code="UNUSUAL_MVS_PRECEDING",
                        severity="warning",
                        position=i,
                        message=f"MVS preceded by uncommon letter U+{ord(prev_ch):04X}.",
                        snippet=snippet,
                    )
                )

        # NNBSP (U+202F) checks
        if ch == NNBSP:
            prev_ok = (i == 0) or (
                is_mongolian_letter(text[i - 1])
                or text[i - 1] in FVS_CHARS
                or ("\u1810" <= text[i - 1] <= "\u1819")
                or text[i - 1].isdigit()
                or text[i - 1] in _NNBSP_CLOSING_PUNCT
            )
            next_ok = (i + 1) < n and is_mongolian_letter(text[i + 1])
            if not (prev_ok and next_ok):
                report.issues.append(
                    ValidationIssue(
                        code="INVALID_NNBSP",
                        severity="error",
                        position=i,
                        message="NNBSP (U+202F) must sit between a stem/number and a Mongolian suffix.",
                        snippet=snippet,
                    )
                )

    # Vowel harmony soft warning check (per contiguous Mongolian word segment)
    if check_harmony:
        for match in _MONGOLIAN_WORD_RE.finditer(text):
            word = match.group(0)
            if check_word_vowel_harmony(word) == "mixed":
                report.issues.append(
                    ValidationIssue(
                        code="VOWEL_HARMONY_MIXED",
                        severity="warning",
                        position=match.start(),
                        message=(
                            "Word mixes masculine and feminine vowels (check for o/u, ö/ü, or a/e "
                            "homograph confusion unless compound/loanword)."
                        ),
                        snippet=word,
                    )
                )

    return report
