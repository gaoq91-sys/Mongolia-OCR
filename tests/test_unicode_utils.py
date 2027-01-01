"""Unit tests for strict Unicode 12.1+ Mongolian charset, normalizer, and validator."""

import pytest

from mongolia_ocr.unicode_utils import (
    FVS1,
    FVS2,
    FVS3,
    FVS4,
    MVS,
    NNBSP,
    MongolianCharset,
    convert_mongolian_standard,
    mw_to_unicode_12_1,
    normalize_mongolian,
    normalize_mongolian_punctuation,
    restore_wrapped_column_suffix_nnbsp,
    unicode_12_1_to_mw,
    validate_mongolian,
)


def test_charset_loads_and_roundtrips() -> None:
    cs = MongolianCharset.from_yaml()
    assert cs.vocab_size > 120
    assert cs.vocab_size < 200  # Compact v1.0 charset for fast convergence
    assert cs.pad_id == 0
    assert cs.blank_id == 4

    # "ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ ᠦᠨ ᠰᠤᠷᠭᠠᠭᠤᠯᠢ ᠪᠠᠢᠨ᠎ᠠ᠃"
    sample = (
        "\u182e\u1823\u1829\u182d\u1823\u182f "
        "\u182a\u1822\u1834\u1822\u182d" + NNBSP + "\u1826\u1828 "
        "\u1830\u1824\u1837\u182d\u1820\u182d\u1824\u182f\u1822 "
        "\u182a\u1820\u1822\u1828" + MVS + "\u1820\u1803"
    )
    ids = cs.encode(sample, strict=True)
    assert ids[0] == cs.bos_id
    assert ids[-1] == cs.eos_id
    assert cs.decode(ids) == sample

    # CTC collapse test
    raw_ctc = [cs.blank_id, ids[1], ids[1], cs.blank_id, ids[2], cs.blank_id, ids[2]]
    assert cs.ctc_decode(raw_ctc) == sample[0] + sample[1] + sample[1]


def test_charset_strict_rejects_unsupported() -> None:
    cs = MongolianCharset.from_yaml()
    with pytest.raises(ValueError):
        cs.encode("汉字", strict=True)
    # Non-strict maps to <unk> and decodes cleanly without crashing
    ids = cs.encode("汉字", strict=False)
    assert ids[1] == cs.unk_id


def test_normalizer_preserves_valid_and_cleans_invalid() -> None:
    # Valid FVS1 on A, valid medial FVS4 on QA (Unicode 14.0), valid NNBSP & MVS
    valid = f"\u1820{FVS1} \u1820\u182c{FVS4}\u1820 \u182a\u1820\u1822\u1828{MVS}\u1820\u1803"
    assert normalize_mongolian(valid) == valid
    # Idempotence
    assert normalize_mongolian(normalize_mongolian(valid)) == valid

    # Confusable NBSP (U+00A0) between Mongolian stem and suffix -> canonical NNBSP (U+202F)
    nbsp_text = "\u182e\u1823\u1829\u182d\u1823\u182f\u00a0\u1824\u1828"
    expected_nnbsp = f"\u182e\u1823\u1829\u182d\u1823\u182f{NNBSP}\u1824\u1828"
    assert normalize_mongolian(nbsp_text) == expected_nnbsp

    # Duplicate FVS & invalid FVS (LA U+182F has no valid FVS in Unicode 12.1+) & leading FVS
    noisy = f"{FVS1}\u1820{FVS1}{FVS1}  \u182f{FVS2}\u1820  \u1820{FVS3}"
    assert normalize_mongolian(noisy) == f"\u1820{FVS1} \u182f\u1820 \u1820"

    # Positional FVS check: TA+FVS1 is valid medial (\u1820\u1832\u180b\u1820) but INVALID final/initial!
    assert normalize_mongolian(f"\u1820\u1832{FVS1}\u1820") == f"\u1820\u1832{FVS1}\u1820"
    assert normalize_mongolian(f"\u1820\u1832{FVS1}") == "\u1820\u1832"
    assert normalize_mongolian(f"\u1832{FVS1}\u1820") == "\u1832\u1820"
    # Final I+FVS1 / YA+FVS1 are invalid -> stripped cleanly (eliminates [FVS1] boxes)
    assert normalize_mongolian(f"\u1820\u1822{FVS1}") == "\u1820\u1822"
    assert normalize_mongolian(f"\u1820\u1836{FVS1}") == "\u1820\u1836"


def test_mongolian_punctuation_and_dual_standard_roundtrip() -> None:
    # Prose ASCII/CJK punctuation becomes Mongolian ᠂ ᠃ ᠄ ᠁ while decimals/ratios stay intact
    raw = "ᠮᠣᠩᠭᠣᠯ , ᠪᠢᠴᠢᠭ : 2200 ᠣᠨ . 3.14 ᠪᠠ 12:30 ..."
    clean = normalize_mongolian_punctuation(raw)
    assert clean == "ᠮᠣᠩᠭᠣᠯ᠂ ᠪᠢᠴᠢᠭ᠄ 2200 ᠣᠨ᠃ 3.14 ᠪᠠ 12:30᠁"

    # Lossless bidirectional roundtrip between Unicode 12.1+ (202F) and MW GB/T 26226 (180E)
    u12 = f"ᠮᠣᠩᠭᠣᠯ{NNBSP}ᠤᠨ ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ ᠰᠤᠷᠭᠠᠭᠤᠯᠢ ᠪᠠᠢᠨ{MVS}ᠠ᠃"
    mw = unicode_12_1_to_mw(u12)
    assert NNBSP not in mw
    assert mw == f"ᠮᠣᠩᠭᠣᠯ{MVS}ᠤᠨ ᠪᠢᠴᠢᠭ{MVS}ᠦᠨ ᠰᠤᠷᠭᠠᠭᠤᠯᠢ ᠪᠠᠢᠨ{MVS}ᠠ᠃"
    assert mw_to_unicode_12_1(mw) == u12
    assert convert_mongolian_standard(u12, "mw_gb26226") == mw
    assert convert_mongolian_standard(mw, "unicode_12_1") == u12


def test_validator_detects_pua_and_cyrillic() -> None:
    pua_text = "\ue264\ue275\ue280"  # Menksoft PUA
    rep_pua = validate_mongolian(pua_text)
    assert not rep_pua.is_strict_valid
    assert rep_pua.has_pua
    assert any(i.code == "PUA_CHAR" for i in rep_pua.errors)

    cyr_text = "Монгол бичиг"
    rep_cyr = validate_mongolian(cyr_text)
    assert not rep_cyr.is_strict_valid
    assert rep_cyr.has_cyrillic
    assert any(i.code == "CYRILLIC_CHAR" for i in rep_cyr.errors)


def test_validator_mvs_nnbsp_fvs_and_harmony() -> None:
    # Strictly valid sentence: "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠪᠠᠢᠨ᠎ᠠ᠃"
    good = f"\u182e\u1823\u1829\u182d\u1823\u182f{NNBSP}\u1824\u1828 \u182a\u1820\u1822\u1828{MVS}\u1820\u1803"
    rep = validate_mongolian(good)
    assert rep.is_strict_valid
    assert rep.mongolian_ratio > 0.99

    # Invalid MVS followed by O instead of A/E
    bad_mvs = f"\u1828{MVS}\u1823"
    rep_mvs = validate_mongolian(bad_mvs)
    assert not rep_mvs.is_strict_valid
    assert any(i.code == "INVALID_MVS" for i in rep_mvs.errors)

    # Invalid MVS not word-final (followed by A + N)
    bad_mvs_mid = f"\u1828{MVS}\u1820\u1828"
    assert not validate_mongolian(bad_mvs_mid).is_strict_valid

    # Invalid NNBSP followed by space
    bad_nnbsp = f"\u1820{NNBSP} \u1824"
    rep_nnbsp = validate_mongolian(bad_nnbsp)
    assert not rep_nnbsp.is_strict_valid
    assert any(i.code == "INVALID_NNBSP" for i in rep_nnbsp.errors)

    # Mixed vowel harmony warning (masculine A + feminine E in one word) -> warning only, not hard error
    mixed_word = "\u182a\u1820\u182f\u1821"
    rep_harm = validate_mongolian(mixed_word)
    assert rep_harm.is_strict_valid
    assert any(i.code == "VOWEL_HARMONY_MIXED" for i in rep_harm.warnings)


def test_nnbsp_after_closing_book_quote_and_case_suffix_restoration() -> None:
    # Closing book-title quote `》` followed by NNBSP + case suffix is strictly valid GB/T 25914-2023
    quoted = f"《ᠦᠵᠡᠰᠬᠦᠯᠡᠩᠲᠦ ᠨᠢᠳᠦᠨ ᠴᠢᠮᠡᠭ》{NNBSP}ᠲᠦ ᠪᠠ 《ᠴᠢᠮᠡᠭ》{NNBSP}ᠦᠨ"
    rep = validate_mongolian(quoted)
    assert rep.is_strict_valid
    assert not rep.errors

    # Accidental ASCII space before unambiguous case suffix (e.g. `》 ᠲᠦ`) restores NNBSP cleanly
    spaced = "2.1 《ᠦᠵᠡᠰᠬᠦᠯᠡᠩᠲᠦ ᠨᠢᠳᠦᠨ ᠴᠢᠮᠡᠭ》 ᠲᠦ ᠬᠡᠳᠦᠢᠪᠡᠷ 879 ᠵᠦᠢᠯ ᠦᠨ"
    fixed = normalize_mongolian(spaced)
    assert fixed == f"2.1 《ᠦᠵᠡᠰᠬᠦᠯᠡᠩᠲᠦ ᠨᠢᠳᠦᠨ ᠴᠢᠮᠡᠭ》{NNBSP}ᠲᠦ ᠬᠡᠳᠦᠢᠪᠡᠷ 879 ᠵᠦᠢᠯ{NNBSP}ᠦᠨ"
    # Idempotence & MW roundtrip
    assert normalize_mongolian(fixed) == fixed
    assert unicode_12_1_to_mw(fixed) == (
        f"2.1 《ᠦᠵᠡᠰᠬᠦᠯᠡᠩᠲᠦ ᠨᠢᠳᠦᠨ ᠴᠢᠮᠡᠭ》{MVS}ᠲᠦ ᠬᠡᠳᠦᠢᠪᠡᠷ 879 ᠵᠦᠢᠯ{MVS}ᠦᠨ"
    )
    # Line-initial wrapped suffix or surname initial must NOT get spurious NNBSP in standalone normalize
    assert normalize_mongolian("ᠲᠦ ᠪᠠᠨ ᠤᠶᠠᠯᠳᠤᠭᠤᠯᠵᠤ") == "ᠲᠦ ᠪᠠᠨ ᠤᠶᠠᠯᠳᠤᠭᠤᠯᠵᠤ"

    # Cross-column wrapped case suffix (e.g. col k ends with stem, col k+1 starts with `ᠢ` or `ᠪᠠᠨ`)
    wrapped_i = restore_wrapped_column_suffix_nnbsp("ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ", "ᠢ ᠰᠢᠩᠭᠡᠭᠡᠵᠦ")
    assert wrapped_i == f"{NNBSP}ᠢ ᠰᠢᠩᠭᠡᠭᠡᠵᠦ"
    assert normalize_mongolian(wrapped_i) == wrapped_i
    assert validate_mongolian(wrapped_i).is_strict_valid
    assert unicode_12_1_to_mw(wrapped_i) == f"{MVS}ᠢ ᠰᠢᠩᠭᠡᠭᠡᠵᠦ"
    # After sentence-ending punctuation `᠃`, do NOT attach NNBSP
    assert restore_wrapped_column_suffix_nnbsp("ᠪᠠᠢᠨ᠎ᠠ᠃", "ᠢ ᠰᠢᠩᠭᠡᠭᠡᠵᠦ") == "ᠢ ᠰᠢᠩᠭᠡᠭᠡᠵᠦ"
    # Surname initial `ᠢ·` at column start must NOT get NNBSP
    assert restore_wrapped_column_suffix_nnbsp("ᠡᠷᠳᠡᠮᠲᠡᠨ", "ᠢ· ᠪᠠᠲᠤ") == "ᠢ· ᠪᠠᠲᠤ"
