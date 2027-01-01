"""Unit tests for Mongolia-OCR strict & diagnostic evaluation metrics."""

from mongolia_ocr.eval import evaluate_predictions
from mongolia_ocr.unicode_utils import FVS1, MVS, NNBSP


def test_exact_match_perfect_scores() -> None:
    refs = [
        f"\u182e\u1823\u1829\u182d\u1823\u182f{NNBSP}\u1824\u1828 \u182a\u1820\u1822\u1828{MVS}\u1820\u1803"
    ]
    res = evaluate_predictions(refs, refs)
    assert res.strict_cer == 0.0
    assert res.strict_wer == 0.0
    assert res.exact_line_acc == 1.0
    assert res.base_cer == 0.0
    assert res.visual_equiv_cer == 0.0
    assert res.nnbsp_scores.f1 == 1.0
    assert res.mvs_scores.f1 == 1.0


def test_error_attribution_separates_fvs_and_homographs() -> None:
    # Ref has FVS1 on A, pred drops FVS1 -> strict_cer > 0, base_cer == 0
    ref_fvs = [f"\u182a\u1820{FVS1}\u1828"]
    pred_fvs = ["\u182a\u1820\u1828"]
    res_fvs = evaluate_predictions(ref_fvs, pred_fvs)
    assert res_fvs.strict_cer > 0.0
    assert res_fvs.base_cer == 0.0
    assert res_fvs.visual_equiv_cer == 0.0
    assert res_fvs.fvs_error_share == res_fvs.strict_cer
    assert res_fvs.fvs_scores.fn == 1

    # Ref has O (1823), pred confuses with homograph U (1824) -> base_cer > 0, visual_equiv_cer == 0
    ref_hom = ["\u182e\u1823\u1829\u182d\u1823\u182f"]
    pred_hom = ["\u182e\u1824\u1829\u182d\u1824\u182f"]
    res_hom = evaluate_predictions(ref_hom, pred_hom)
    assert res_hom.base_cer > 0.0
    assert res_hom.visual_equiv_cer == 0.0
    assert res_hom.homograph_error_share == res_hom.base_cer


def test_control_char_aligned_f1() -> None:
    # Ref has NNBSP + MVS, pred replaces NNBSP with normal space and keeps MVS
    refs = [f"\u1820\u182a{NNBSP}\u1824\u1828 \u182a\u1820\u1822\u1828{MVS}\u1820"]
    preds = [f"\u1820\u182a \u1824\u1828 \u182a\u1820\u1822\u1828{MVS}\u1820"]
    res = evaluate_predictions(refs, preds)
    assert res.nnbsp_scores.tp == 0
    assert res.nnbsp_scores.fn == 1
    assert res.mvs_scores.tp == 1
    assert res.mvs_scores.f1 == 1.0
