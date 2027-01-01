"""Unit & integration tests for vertical detector, LM post-processor, and FastAPI Web service."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from mongolia_ocr.pipeline import (
    DetectedLine,
    MongoliaOCRPipeline,
    MorphProjectionDetector,
    sort_mongolian_reading_order,
)
from mongolia_ocr.pipeline.engine import (
    pad_vertical_crop_to_training_margin,
    split_long_vertical_crop,
    suppress_crop_bleed_through,
)
from mongolia_ocr.postprocess import MongolianPostProcessor, SimpleCharNGramLM
from mongolia_ocr.unicode_utils import MVS, NNBSP
from web.app import create_app


def _make_synthetic_book_page() -> Image.Image:
    """Create a 3-column vertical Mongolian book page mockup (columns Left -> Right)."""
    img = Image.new("RGB", (420, 500), (242, 236, 222))
    draw = ImageDraw.Draw(img)
    for col_x in (60, 180, 300):
        # Vertical spine + horizontal teeth simulating 3 vertical Mongolian columns
        draw.rectangle([col_x, 40, col_x + 6, 440], fill=(25, 25, 25))
        for y in range(55, 430, 18):
            draw.rectangle([col_x - 8, y, col_x + 14, y + 5], fill=(25, 25, 25))
    return img


def test_reading_order_sorts_columns_left_to_right() -> None:
    lines = [
        DetectedLine(bbox=(280, 40, 320, 400), polygon=[]),
        DetectedLine(bbox=(40, 40, 80, 400), polygon=[]),
        DetectedLine(bbox=(160, 40, 200, 400), polygon=[]),
    ]
    ordered = sort_mongolian_reading_order(lines)
    assert [ln.bbox[0] for ln in ordered] == [40, 160, 280]
    assert [ln.reading_order for ln in ordered] == [0, 1, 2]


def test_morph_detector_finds_all_three_vertical_columns() -> None:
    page = _make_synthetic_book_page()
    det = MorphProjectionDetector(auto_deskew=False)
    _, lines, _ = det.detect(page)
    assert len(lines) == 3
    xs = [ln.bbox[0] for ln in lines]
    assert xs == sorted(xs)  # Strictly Left -> Right


def test_lm_and_postprocessor_disambiguate_homographs(tmp_path: Path) -> None:
    corpus = [
        f"ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ ᠰᠤᠷᠭᠠᠭᠤᠯᠢ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
        f"ᠮᠣᠩᠭᠣᠯ{NNBSP}ᠤᠨ ᠨᠤᠲᠤᠭ{NNBSP}ᠲᠤ ᠨᠣᠮ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    ] * 10
    lm = SimpleCharNGramLM(order=4).fit(corpus, min_count=1)
    lm_path = lm.save(tmp_path / "lm.json.gz")
    lm_loaded = SimpleCharNGramLM.load(lm_path)
    assert lm_loaded.score("ᠮᠣᠩᠭᠣᠯ") > lm_loaded.score("ᠮᠤᠩᠭᠤᠯ")

    pp = MongolianPostProcessor(lm_path=lm_path, lm_weight=0.5, confidence_threshold=0.90)
    # Two candidates with equal OCR log-prob: one has correct vowel harmony & LM match, one swaps o->u
    good_text = f"ᠮᠣᠩᠭᠣᠯ{NNBSP}ᠤᠨ"
    bad_text = f"ᠮᠤᠩᠭᠤᠯ{NNBSP}ᠤᠨ"
    res = pp.rerank_and_validate(
        [
            (bad_text, -1.0, [0.85] * len(bad_text)),
            (good_text, -1.0, [0.85] * len(good_text)),
        ]
    )
    assert res.text == good_text
    assert bad_text in res.alternatives
    assert res.word_flags[0].flagged  # 0.85 < 0.90 threshold
    assert bad_text in res.word_flags[0].alternatives


def test_fastapi_web_service_endpoints() -> None:
    pipe = MongoliaOCRPipeline(checkpoint_path=None, device="cpu")
    app = create_app(pipeline=pipe)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Mongolia-OCR" in r_home.text

    r_fonts = client.get("/api/fonts")
    assert r_fonts.status_code == 200
    assert isinstance(r_fonts.json(), list)

    buf = BytesIO()
    _make_synthetic_book_page().save(buf, format="PNG")
    r_ocr = client.post(
        "/api/ocr",
        files={"file": ("book_page.png", buf.getvalue(), "image/png")},
        data={"decode_mode": "decoder"},
    )
    assert r_ocr.status_code == 200
    payload = r_ocr.json()
    assert payload["num_pages"] == 1
    assert len(payload["pages"][0]["lines"]) == 3
    assert payload["pages"][0]["image_data_url"].startswith("data:image/jpeg;base64,")

    # Verify SSE streaming endpoint emits meta -> page_detected -> 3 line events -> page_done -> done
    import json

    r_stream = client.post(
        "/api/ocr/stream",
        files={"file": ("book_page.png", buf.getvalue(), "image/png")},
        data={"decode_mode": "hybrid_fast"},
    )
    assert r_stream.status_code == 200
    events = [
        json.loads(line[6:])
        for line in r_stream.text.splitlines()
        if line.startswith("data: ")
    ]
    types = [ev["type"] for ev in events]
    assert types[0] == "meta"
    assert "page_detected" in types
    assert types.count("line") == 3
    assert types[-1] == "done"
    assert "total_ms" in events[-1] and "detect_ms" in events[-1]


def test_split_long_vertical_crop_splits_at_whitespace_gaps() -> None:
    # Build a tall vertical crop (w=48, h=1200) with 3 distinct dark word blocks & clean gaps
    img = Image.new("RGB", (48, 1200), (245, 240, 230))
    draw = ImageDraw.Draw(img)
    for y0, y1 in [(20, 360), (420, 760), (820, 1160)]:
        draw.rectangle([16, y0, 32, y1], fill=(20, 20, 20))
    chunks = split_long_vertical_crop(img, target_height=48, max_chunk_strip_width=520)
    assert len(chunks) >= 2
    assert all(c.width == 48 for c in chunks)


def test_pad_vertical_crop_to_training_margin_restores_scale() -> None:
    # Tight crop where ink fills 30/36 = 83% of width -> padded to ~52% ink ratio
    tight = Image.new("RGB", (36, 400), (248, 246, 240))
    draw = ImageDraw.Draw(tight)
    draw.rectangle([3, 10, 33, 390], fill=(20, 20, 20))
    padded = pad_vertical_crop_to_training_margin(tight)
    assert padded.width > tight.width
    assert 52 <= padded.width <= 68
    # Already-padded crop (ink fills 20/48 = 42%) -> untouched
    already = Image.new("RGB", (48, 400), (248, 246, 240))
    draw2 = ImageDraw.Draw(already)
    draw2.rectangle([14, 10, 34, 390], fill=(20, 20, 20))
    assert pad_vertical_crop_to_training_margin(already).size == already.size


def test_detector_erases_horizontal_page_header_rule_from_rgb() -> None:
    page = _make_synthetic_book_page()
    draw = ImageDraw.Draw(page)
    # Draw a full-width black header ruling line right above the 3 columns (at y=34)
    draw.rectangle([10, 33, 410, 35], fill=(15, 15, 15))
    det = MorphProjectionDetector(auto_deskew=False)
    deskewed, lines, _ = det.detect(page)
    assert len(lines) == 3
    # The ruling line at y=34 must be erased to paper color in deskewed RGB!
    px = deskewed.getpixel((200, 34))
    assert isinstance(px, tuple) and min(px) > 200


def test_detector_rejects_faint_margin_dust_specks() -> None:
    page = _make_synthetic_book_page()
    draw = ImageDraw.Draw(page)
    # Add faint dust specks in blank left margin that could be bridged vertically
    for y in (80, 100, 120, 140):
        draw.rectangle([15, y, 17, y + 2], fill=(215, 210, 200))
    det = MorphProjectionDetector(auto_deskew=False)
    _, lines, _ = det.detect(page)
    assert len(lines) == 3  # Only the 3 real columns; dust specks rejected!


def test_detector_erases_decorative_chain_border_and_rejects_illustration_and_bleedthrough() -> None:
    page = _make_synthetic_book_page()
    draw = ImageDraw.Draw(page)
    # 1. Decorative dotted/chain border along top (y=22) and bottom (y=462)
    for x in range(12, 408, 10):
        draw.ellipse([x, 19, x + 6, 25], outline=(20, 20, 20), width=2)
        draw.ellipse([x, 459, x + 6, 465], outline=(20, 20, 20), width=2)
    # 2. Faint reverse-side bleed-through ghost column between col 1 and col 2 (x=120)
    draw.rectangle([120, 80, 126, 360], fill=(208, 203, 190))
    for y in range(95, 350, 18):
        draw.rectangle([114, y, 132, y + 4], fill=(208, 203, 190))
    # 3. Large solid decorative illustration / emblem box on right margin
    page_wide = Image.new("RGB", (620, 500), (242, 236, 222))
    page_wide.paste(page, (0, 0))
    dw = ImageDraw.Draw(page_wide)
    dw.ellipse([440, 120, 580, 280], fill=(35, 35, 35))

    det = MorphProjectionDetector(auto_deskew=False)
    deskewed, lines, _ = det.detect(page_wide)
    assert len(lines) == 3  # Only the 3 real text columns; border, bleed-through & illustration rejected!
    # Decorative chain border erased to paper color in deskewed RGB
    px_top = deskewed.getpixel((102, 22))
    assert isinstance(px_top, tuple) and min(px_top) > 200


def test_detector_erases_isolated_bottom_horizontal_page_number() -> None:
    page = _make_synthetic_book_page()
    draw = ImageDraw.Draw(page)
    # Draw an isolated horizontal footer page number (w=36, h=12) cleanly below all 3 columns (y=468..480)
    for dx in (0, 12, 24):
        draw.rectangle([285 + dx, 468, 293 + dx, 480], fill=(25, 25, 25))
    det = MorphProjectionDetector(auto_deskew=False)
    deskewed, lines, _ = det.detect(page)
    assert len(lines) == 3
    # The third column must NOT absorb the footer page number at y=468..480
    assert lines[2].bbox[3] < 460
    px_footer = deskewed.getpixel((289, 474))
    assert isinstance(px_footer, tuple) and min(px_footer) > 200


def test_lm_visual_confusable_word_review_rescues_erte_and_protects_mvs(tmp_path: Path) -> None:
    corpus = [
        f"ᠡᠷᠲᠡ ᠨᠢᠭᠡᠨ ᠴᠠᠭ{NNBSP}ᠲᠤ ᠨᠢᠭᠡ ᠬᠠᠭᠠᠨ ᠪᠠᠢᠵᠤ ᠪᠢᠯᠡ᠃",
        f"ᠡᠷᠲᠡ ᠨᠢᠭᠡᠨ ᠴᠠᠭ{NNBSP}ᠲᠤ ᠠᠷᠵᠢ ᠪᠣᠷᠵᠢ ᠨᠡᠷ{MVS}ᠡ{NNBSP}ᠲᠡᠶ ᠬᠠᠭᠠᠨ ᠪᠠᠢᠵᠠᠢ᠃",
        f"ᠶᠠᠪᠤᠳᠠᠯ ᠶᠡᠬᠡ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    ] * 25
    lm = SimpleCharNGramLM(order=5).fit(corpus, min_count=1)
    lm_path = lm.save(tmp_path / "lm_review.json.gz")
    pp = MongolianPostProcessor(lm_path=lm_path, lm_weight=0.25)

    # Single beam containing visual-twin error `ᠡᠷᠦᠨ` instead of `ᠡᠷᠲᠡ`
    broken = f"ᠡᠷᠦᠨ ᠨᠢᠭᠡᠨ ᠴᠠᠭ{NNBSP}ᠲᠤ"
    res = pp.rerank_and_validate([(broken, -1.0, [0.95] * len(broken))])
    assert res.text == f"ᠡᠷᠲᠡ ᠨᠢᠭᠡᠨ ᠴᠠᠭ{NNBSP}ᠲᠤ"
    assert "ᠡᠷᠦᠨ" in res.word_flags[0].alternatives  # Original OCR preserved as 1-click fallback

    # MVS converb word `ᠶᠠᠪᠤᠲᠠᠯ᠎ᠠ` must NEVER be auto-overwritten into `ᠶᠠᠪᠤᠳᠠᠯ᠎ᠠ`
    mvs_line = f"ᠶᠠᠪᠤᠲᠠᠯ{MVS}ᠠ ᠪᠠᠢᠨ{MVS}ᠠ᠃"
    res_mvs = pp.rerank_and_validate([(mvs_line, -1.0, [0.96] * len(mvs_line))])
    assert res_mvs.text == mvs_line


def test_suppress_crop_bleed_through_cleans_ghost_ink_and_keeps_foreground() -> None:
    # Aged yellowed paper (240, 234, 214) with real dark foreground word + detached bleed-through
    crop = Image.new("RGB", (44, 220), (240, 234, 214))
    draw = ImageDraw.Draw(crop)
    # Foreground dark strokes (top and bottom words)
    draw.rectangle([14, 18, 30, 82], fill=(28, 26, 24))
    draw.rectangle([14, 138, 30, 202], fill=(28, 26, 24))
    # Detached reverse-side bleed-through ghost stroke in inter-word whitespace (y=98..122)
    draw.rectangle([8, 98, 36, 122], fill=(198, 192, 174))

    cleaned = suppress_crop_bleed_through(crop)
    # Foreground core ink stays dark & crisp
    fg_px = cleaned.getpixel((22, 50))
    assert isinstance(fg_px, tuple) and max(fg_px) < 40
    # Detached ghost bleed-through in whitespace is washed back near paper brightness
    ghost_px = cleaned.getpixel((22, 110))
    assert isinstance(ghost_px, tuple) and min(ghost_px) > 210

    # Also verify pad_vertical_crop_to_training_margin ignores faint edge bleed-through
    tight_bleed = Image.new("RGB", (36, 200), (240, 234, 214))
    d2 = ImageDraw.Draw(tight_bleed)
    d2.rectangle([4, 16, 32, 184], fill=(25, 25, 25))
    d2.rectangle([0, 40, 3, 140], fill=(205, 198, 180))
    padded = pad_vertical_crop_to_training_margin(suppress_crop_bleed_through(tight_bleed))
    assert padded.width > tight_bleed.width


def test_reranker_penalizes_hallucinated_brackets_semicolon_and_ali_gali(tmp_path: Path) -> None:
    corpus = [
        f"ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ ᠨᠣᠮ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
        f"《ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ》 ᠨᠣᠮ ᠪᠠᠢᠨ{MVS}ᠠ᠃",
    ] * 15
    lm = SimpleCharNGramLM(order=5).fit(corpus, min_count=1)
    lm_path = lm.save(tmp_path / "lm_punct.json.gz")
    pp = MongolianPostProcessor(lm_path=lm_path, lm_weight=0.25)

    clean = f"ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ"
    noisy_bracket = f"ᠮᠣᠩᠭᠣᠯ 《 ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ"
    noisy_semi = f"ᠮᠣᠩᠭᠣᠯ; ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ"
    noisy_galik = f"\u1889ᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ{NNBSP}ᠦᠨ"

    # Even with slightly higher raw OCR log-prob, hallucinated symbols lose to clean beam
    res1 = pp.rerank_and_validate([
        (noisy_bracket, -1.0, [0.92] * len(noisy_bracket)),
        (clean, -1.5, [0.94] * len(clean)),
    ])
    assert res1.text == clean

    res2 = pp.rerank_and_validate([
        (noisy_semi, -1.0, [0.92] * len(noisy_semi)),
        (clean, -1.8, [0.94] * len(clean)),
    ])
    assert res2.text == clean

    res3 = pp.rerank_and_validate([
        (noisy_galik, -1.0, [0.92] * len(noisy_galik)),
        (clean, -1.5, [0.94] * len(clean)),
    ])
    assert res3.text == clean

    # Matched book title brackets must NOT be flagged as unmatched_bracket_check
    matched = "《ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ》"
    res_matched = pp.rerank_and_validate([(matched, -0.5, [0.98] * len(matched))])
    assert all("unmatched_bracket_check" not in wf.reason for wf in res_matched.word_flags)

    # Single remaining beam with stray semicolon is flagged for human review even if conf >= 0.90
    res_flag = pp.rerank_and_validate([(noisy_semi, -0.5, [0.95] * len(noisy_semi))])
    assert res_flag.word_flags[0].flagged
    assert "stray_punct_check" in res_flag.word_flags[0].reason
