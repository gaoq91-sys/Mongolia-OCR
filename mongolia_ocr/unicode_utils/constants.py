"""Unicode 12.1+ / 14.0 (UTN #57 & GB/T 26226) constants for Traditional Mongolian."""

from __future__ import annotations

# --- Format & Control Characters ---
FVS1 = "\u180b"   # MONGOLIAN FREE VARIATION SELECTOR ONE
FVS2 = "\u180c"   # MONGOLIAN FREE VARIATION SELECTOR TWO
FVS3 = "\u180d"   # MONGOLIAN FREE VARIATION SELECTOR THREE
MVS = "\u180e"    # MONGOLIAN VOWEL SEPARATOR
FVS4 = "\u180f"   # MONGOLIAN FREE VARIATION SELECTOR FOUR (Unicode 14.0)
NIRUGU = "\u180a" # MONGOLIAN NIRUGU (stem extender)
NNBSP = "\u202f"  # NARROW NO-BREAK SPACE (case suffix separator)
ZWNJ = "\u200c"   # ZERO WIDTH NON-JOINER
ZWJ = "\u200d"    # ZERO WIDTH JOINER

FVS_CHARS = frozenset({FVS1, FVS2, FVS3, FVS4})
ALL_MONGOLIAN_CONTROL_CHARS = frozenset({FVS1, FVS2, FVS3, FVS4, MVS, NNBSP, ZWNJ, ZWJ})

# Non-standard space variants often mistakenly used instead of NNBSP in web/OCR text
NNBSP_CONFUSABLE_SPACES = frozenset({
    "\u00a0",  # NO-BREAK SPACE
    "\u2007",  # FIGURE SPACE
    "\u2008",  # PUNCTUATION SPACE
    "\u2009",  # THIN SPACE
    "\u200a",  # HAIR SPACE
    "\u205f",  # MEDIUM MATHEMATICAL SPACE
})

# --- Unicode Script Ranges ---
MONGOLIAN_BLOCK_START = 0x1800
MONGOLIAN_BLOCK_END = 0x18AF

MONGOLIAN_LETTER_START = 0x1820
MONGOLIAN_LETTER_END = 0x1842  # Core Hudum Traditional Mongolian letters

MONGOLIAN_ALI_GALI_START = 0x1880
MONGOLIAN_ALI_GALI_END = 0x18AA

MONGOLIAN_DIGIT_START = 0x1810
MONGOLIAN_DIGIT_END = 0x1819

MONGOLIAN_PUNCT_START = 0x1800
MONGOLIAN_PUNCT_END = 0x180A

# Legacy private-use-area (PUA) ranges used by Menksoft / older non-standard encodings
PUA_RANGES = (
    (0xE000, 0xF8FF),      # BMP Private Use Area (includes Menksoft U+E234–U+E34F)
    (0xF0000, 0xFFFFD),    # Plane 15 PUA
    (0x100000, 0x10FFFD),  # Plane 16 PUA
)

# Cyrillic range (Outer Mongolian Cyrillic leakage check)
CYRILLIC_START = 0x0400
CYRILLIC_END = 0x04FF

# --- Traditional Mongolian Vowels & Vowel Harmony Sets ---
MONGOLIAN_A = "\u1820"
MONGOLIAN_E = "\u1821"
MONGOLIAN_I = "\u1822"
MONGOLIAN_O = "\u1823"
MONGOLIAN_U = "\u1824"
MONGOLIAN_OE = "\u1825"
MONGOLIAN_UE = "\u1826"
MONGOLIAN_EE = "\u1827"

MASCULINE_VOWELS = frozenset({MONGOLIAN_A, MONGOLIAN_O, MONGOLIAN_U})
FEMININE_VOWELS = frozenset({MONGOLIAN_E, MONGOLIAN_OE, MONGOLIAN_UE})
NEUTER_VOWELS = frozenset({MONGOLIAN_I, MONGOLIAN_EE})
ALL_VOWELS = MASCULINE_VOWELS | FEMININE_VOWELS | NEUTER_VOWELS

# --- Unicode 12.1+ / 14.0 (UTN #57) Valid (Letter -> Allowed FVS) Map for Hudum Mongolian ---
# Reference: Unicode StandardizedVariants.txt & UTN #57 (Mongolian Encoding Model)
VALID_FVS_MAP: dict[str, frozenset[str]] = {
    "\u1820": frozenset({FVS1, FVS2}),              # A
    "\u1821": frozenset({FVS1}),                    # E
    "\u1822": frozenset({FVS1, FVS2, FVS3}),        # I
    "\u1823": frozenset({FVS1}),                    # O
    "\u1824": frozenset({FVS1, FVS2}),              # U
    "\u1825": frozenset({FVS1, FVS2}),              # OE
    "\u1826": frozenset({FVS1, FVS2, FVS3}),        # UE
    "\u1828": frozenset({FVS1, FVS2, FVS3}),        # NA
    "\u182a": frozenset({FVS1}),                    # BA
    "\u182c": frozenset({FVS1, FVS2, FVS3, FVS4}),  # QA (FVS4 added in Unicode 14.0)
    "\u182d": frozenset({FVS1, FVS2, FVS3}),        # GA
    "\u1830": frozenset({FVS1, FVS2}),              # SA
    "\u1832": frozenset({FVS1, FVS2}),              # TA
    "\u1833": frozenset({FVS1, FVS2}),              # DA
    "\u1835": frozenset({FVS1, FVS2}),              # JA
    "\u1836": frozenset({FVS1, FVS2}),              # YA
    "\u1838": frozenset({FVS1}),                    # WA
    # Classical Ali Gali variants (retained for historical books)
    "\u1880": frozenset({FVS1}),
    "\u1881": frozenset({FVS1}),
    "\u1887": frozenset({FVS1, FVS2, FVS3}),
    "\u1888": frozenset({FVS1}),
    "\u188a": frozenset({FVS1}),
}

# --- Positional Unicode 12.1+ / 14.0 (UTN #57) Valid FVS Table ---
# Eliminates stray `[FVS1]` rendering boxes caused by legacy/MW FVS in illegal positions
# (e.g., `TA+FVS1` at word-initial/word-final, `YA+FVS1` at word-final, `I+FVS1` at word-final).
# Positions: "isol" (isolate), "init" (initial), "medi" (medial), "fina" (final).
POSITIONAL_VALID_FVS_MAP: dict[str, dict[str, frozenset[str]]] = {
    "\u1820": {"isol": frozenset({FVS1}), "init": frozenset({FVS1}), "medi": frozenset({FVS1, FVS2}), "fina": frozenset({FVS1})},
    "\u1821": {"init": frozenset({FVS1}), "fina": frozenset({FVS1})},
    "\u1822": {"medi": frozenset({FVS1, FVS2})},
    "\u1823": {"medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
    "\u1824": {"medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
    "\u1825": {"isol": frozenset({FVS1}), "medi": frozenset({FVS1, FVS2}), "fina": frozenset({FVS1})},
    "\u1826": {"isol": frozenset({FVS1}), "medi": frozenset({FVS1, FVS2}), "fina": frozenset({FVS1})},
    "\u1828": {"init": frozenset({FVS1}), "medi": frozenset({FVS1, FVS2, FVS3}), "fina": frozenset({FVS1, FVS2})},
    "\u182a": {"fina": frozenset({FVS1})},
    "\u182c": {"isol": frozenset({FVS1, FVS2}), "init": frozenset({FVS1}), "medi": frozenset({FVS1, FVS2, FVS3, FVS4}), "fina": frozenset({FVS1, FVS2})},
    "\u182d": {"isol": frozenset({FVS1, FVS2}), "init": frozenset({FVS1}), "medi": frozenset({FVS1, FVS2, FVS3}), "fina": frozenset({FVS1, FVS2})},
    "\u1830": {"fina": frozenset({FVS1, FVS2})},
    "\u1832": {"medi": frozenset({FVS1, FVS2})},
    "\u1833": {"init": frozenset({FVS1}), "medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
    "\u1835": {"medi": frozenset({FVS1})},
    "\u1836": {"init": frozenset({FVS1}), "medi": frozenset({FVS1, FVS2})},
    "\u1838": {"medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
    # Classical Ali Gali variants
    "\u1880": {"isol": frozenset({FVS1}), "init": frozenset({FVS1}), "medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
    "\u1881": {"isol": frozenset({FVS1}), "init": frozenset({FVS1}), "medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
    "\u1887": {"isol": frozenset({FVS1, FVS2, FVS3}), "init": frozenset({FVS1, FVS2, FVS3}), "medi": frozenset({FVS1, FVS2, FVS3}), "fina": frozenset({FVS1, FVS2, FVS3})},
    "\u1888": {"isol": frozenset({FVS1}), "init": frozenset({FVS1}), "medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
    "\u188a": {"isol": frozenset({FVS1}), "init": frozenset({FVS1}), "medi": frozenset({FVS1}), "fina": frozenset({FVS1})},
}

# --- MVS (U+180E) Legal Contexts per UTN #57 ---
# MVS can only precede final A (U+1820) or E (U+1821).
MVS_FOLLOWING_VOWELS = frozenset({MONGOLIAN_A, MONGOLIAN_E})

# Primary consonants that canonically precede MVS in Traditional Mongolian
MVS_PRECEDING_CONSONANTS = frozenset({
    "\u1828",  # NA
    "\u182c",  # QA
    "\u182d",  # GA
    "\u182e",  # MA
    "\u182f",  # LA
    "\u1830",  # SA
    "\u1831",  # SHA
    "\u1832",  # TA
    "\u1833",  # DA
    "\u1835",  # JA
    "\u1836",  # YA
    "\u1837",  # RA
    "\u1838",  # WA
})

# Common Traditional Mongolian case suffixes & particles that take NNBSP (U+202F)
COMMON_NNBSP_SUFFIXES = frozenset({
    # Genitive
    "\u1824\u1828",  # ᠤᠨ (-un)
    "\u1826\u1828",  # ᠦᠨ (-ün)
    "\u1836\u1822\u1828",  # ᠶᠢᠨ (-yin)
    "\u1824",        # ᠤ (-u)
    "\u1826",        # ᠦ (-ü)
    # Dative-Locative
    "\u1833\u1824",  # ᠳᠤ (-du)
    "\u1833\u1826",  # ᠳᠦ (-dü)
    "\u1832\u1824",  # ᠲᠤ (-tu)
    "\u1832\u1826",  # ᠲᠦ (-tü)
    "\u1833\u1820",  # ᠳᠠ (-da)
    "\u1833\u1821",  # ᠳᠡ (-de)
    "\u1832\u1820",  # ᠲᠠ (-ta)
    "\u1832\u1821",  # ᠲᠡ (-te)
    # Accusative
    "\u1836\u1822",  # ᠶᠢ (-yi)
    "\u1822",        # ᠢ (-i)
    # Ablative
    "\u1820\u1834\u1820",  # ᠠᠴᠠ (-aca)
    "\u1821\u1834\u1821",  # ᠡᠴᠡ (-ece)
    # Instrumental
    "\u182a\u1820\u1837",  # ᠪᠠᠷ (-bar)
    "\u182a\u1821\u1837",  # ᠪᠡᠷ (-ber)
    "\u1822\u1836\u1820\u1837",  # ᠢᠶᠠᠷ (-iyar)
    "\u1822\u1836\u1821\u1837",  # ᠢᠶᠡᠷ (-iyer)
    # Comitative
    "\u1832\u1820\u1822",  # ᠲᠠᠢ (-tai)
    "\u1832\u1821\u1822",  # ᠲᠡᠢ (-tei)
    # Reflexive-Possessive
    "\u182a\u1820\u1828",  # ᠪᠠᠨ (-ban)
    "\u182a\u1821\u1828",  # ᠪᠡᠨ (-ben)
    "\u1822\u1836\u1820\u1828",  # ᠢᠶᠠᠨ (-iyan)
    "\u1822\u1836\u1821\u1828",  # ᠢᠶᠡᠨ (-iyen)
    "\u1833\u1820\u182d\u1820\u1828",  # ᠳᠠᠭᠠᠨ (-dagan)
    "\u1833\u1821\u182d\u1821\u1828",  # ᠳᠡᠭᠡᠨ (-degen)
    "\u1832\u1820\u182d\u1820\u1828",  # ᠲᠠᠭᠠᠨ (-tagan)
    "\u1832\u1821\u182d\u1821\u1828",  # ᠲᠡᠭᠡᠨ (-tegen)
    # Plural & common particles
    "\u1828\u1824\u182d\u1824\u1833",  # ᠨᠤᠭᠤᠳ (-nugud)
    "\u1828\u1826\u182d\u1826\u1833",  # ᠨᠦᠭᠦᠳ (-nügüd)
    "\u1824\u1833",  # ᠤᠳ (-ud)
    "\u1826\u1833",  # ᠦᠳ (-üd)
    "\u1822\u1828",  # ᠢᠨ (-in)
    "\u1828\u1822",  # ᠨᠢ (-ni)
    "\u1834\u1824",  # ᠴᠤ (-cu)
    "\u1834\u1826",  # ᠴᠦ (-cü)
})

# Visual homograph collapse map (used ONLY for diagnostic "visual-equivalent" CER,
# NEVER for modifying real OCR output!). Helps distinguish vision errors vs LM/spelling errors.
VISUAL_HOMOGRAPH_MAP = str.maketrans({
    "\u1821": "\u1820",  # e -> a (visually identical in most medial/final teeth)
    "\u1824": "\u1823",  # u -> o (identical belly shape)
    "\u1826": "\u1825",  # ü -> ö (identical shape)
    "\u1833": "\u1832",  # d -> t (frequently identical medial/initial)
})


def is_mongolian_letter(ch: str) -> bool:
    """Return True if ch is a core Hudum or Ali Gali Mongolian letter."""
    cp = ord(ch)
    return (
        MONGOLIAN_LETTER_START <= cp <= MONGOLIAN_LETTER_END
        or MONGOLIAN_ALI_GALI_START <= cp <= MONGOLIAN_ALI_GALI_END
    )


def is_mongolian_block(ch: str) -> bool:
    """Return True if ch belongs to the Unicode Mongolian block (U+1800–U+18AF)."""
    cp = ord(ch)
    return MONGOLIAN_BLOCK_START <= cp <= MONGOLIAN_BLOCK_END


def is_pua_char(ch: str) -> bool:
    """Return True if ch is in any Unicode Private Use Area (legacy non-standard fonts)."""
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in PUA_RANGES)


def is_cyrillic_char(ch: str) -> bool:
    """Return True if ch is a Cyrillic character (Outer Mongolian Cyrillic script)."""
    cp = ord(ch)
    return CYRILLIC_START <= cp <= CYRILLIC_END
