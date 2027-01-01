"""Diagnostic OCR metrics separating strict Unicode accuracy from visual/homograph errors.

Key metrics tracked for Mongolia-OCR:
1. strict_cer / strict_wer / exact_line_acc:
   Exact Unicode codepoint match (including FVS1-4, MVS, NNBSP). This is our north-star KPI.
2. base_cer:
   CER after stripping FVS/ZWJ/ZWNJ. Gap (strict_cer - base_cer) isolates variation-selector errors.
3. visual_equiv_cer:
   CER after collapsing notorious Mongolian visual homographs (a/e, o/u, ö/ü, t/d) and FVS.
   Gap (base_cer - visual_equiv_cer) isolates language-model / spelling disambiguation errors
   versus pure vision recognition errors!
4. control_f1:
   Dedicated Precision / Recall / F1 for NNBSP (U+202F), MVS (U+180E), and FVS1-4.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mongolia_ocr.unicode_utils.constants import (
    FVS_CHARS,
    MVS,
    NNBSP,
    VISUAL_HOMOGRAPH_MAP,
    ZWJ,
    ZWNJ,
)

_FORMAT_STRIP_CHARS = FVS_CHARS | frozenset({ZWJ, ZWNJ})


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a
    if len_a < len_b:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len_b
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[len_b]


def strip_variation_controls(text: str) -> str:
    """Remove FVS1–4, ZWJ, and ZWNJ (keep MVS and NNBSP as structural word separators)."""
    return "".join(ch for ch in text if ch not in _FORMAT_STRIP_CHARS)


def to_visual_homograph_skeleton(text: str) -> str:
    """Collapse visual homograph groups (a/e, o/u, ö/ü, t/d) and FVS for error attribution."""
    return strip_variation_controls(text).translate(VISUAL_HOMOGRAPH_MAP)


@dataclass(frozen=True)
class ControlCharScores:
    """Precision, recall, and F1 for a specific control-character category."""

    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 1.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


@dataclass(frozen=True)
class OCREvalSummary:
    """Full diagnostic report across a batch/dataset of predictions and references."""

    num_samples: int
    strict_cer: float
    strict_wer: float
    exact_line_acc: float
    base_cer: float
    visual_equiv_cer: float
    nnbsp_scores: ControlCharScores
    mvs_scores: ControlCharScores
    fvs_scores: ControlCharScores

    @property
    def strict_char_acc(self) -> float:
        return max(0.0, 1.0 - self.strict_cer)

    @property
    def fvs_error_share(self) -> float:
        """Portion of strict CER attributable solely to FVS/ZWJ/ZWNJ differences."""
        return max(0.0, self.strict_cer - self.base_cer)

    @property
    def homograph_error_share(self) -> float:
        """Portion of strict CER attributable to homograph confusion (a/e, o/u, ö/ü, t/d)."""
        return max(0.0, self.base_cer - self.visual_equiv_cer)


def _count_aligned_control_matches(
    ref: str, pred: str, target_chars: frozenset[str]
) -> tuple[int, int, int]:
    """Compute position-aware TP/FP/FN for target control chars via character alignment."""
    # Align sequences with simple DP traceback so shifted/swapped control chars aren't falsely credited.
    m, n = len(ref), len(pred)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == pred[j - 1] else 1
            row[j] = min(prev_row[j] + 1, row[j - 1] + 1, prev_row[j - 1] + cost)

    tp = fp = fn = 0
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == pred[j - 1] else 1):
            r_in = ref[i - 1] in target_chars
            p_in = pred[j - 1] in target_chars
            if r_in and p_in and ref[i - 1] == pred[j - 1]:
                tp += 1
            else:
                if r_in:
                    fn += 1
                if p_in:
                    fp += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            if ref[i - 1] in target_chars:
                fn += 1
            i -= 1
        else:
            if pred[j - 1] in target_chars:
                fp += 1
            j -= 1
    return tp, fp, fn


def compute_control_char_scores(
    references: Sequence[str],
    predictions: Sequence[str],
    target_chars: frozenset[str],
) -> ControlCharScores:
    """Aggregate aligned precision/recall/F1 for a target control character set."""
    total_tp = total_fp = total_fn = 0
    for ref, pred in zip(references, predictions):
        tp, fp, fn = _count_aligned_control_matches(ref, pred, target_chars)
        total_tp += tp
        total_fp += fp
        total_fn += fn
    return ControlCharScores(tp=total_tp, fp=total_fp, fn=total_fn)


def evaluate_predictions(
    references: Sequence[str],
    predictions: Sequence[str],
) -> OCREvalSummary:
    """Evaluate OCR predictions against strict Unicode 12.1+ ground truth."""
    if len(references) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(predictions)} predictions."
        )
    if not references:
        zero = ControlCharScores(0, 0, 0)
        return OCREvalSummary(0, 0.0, 0.0, 1.0, 0.0, 0.0, zero, zero, zero)

    strict_edits = strict_ref_len = 0
    word_edits = word_ref_len = 0
    base_edits = base_ref_len = 0
    vis_edits = vis_ref_len = 0
    exact_matches = 0

    for ref, pred in zip(references, predictions):
        if ref == pred:
            exact_matches += 1

        strict_edits += levenshtein_distance(ref, pred)
        strict_ref_len += len(ref)

        ref_words = ref.split(" ") if ref else []
        pred_words = pred.split(" ") if pred else []
        word_edits += levenshtein_distance(ref_words, pred_words)
        word_ref_len += len(ref_words)

        ref_base = strip_variation_controls(ref)
        pred_base = strip_variation_controls(pred)
        base_edits += levenshtein_distance(ref_base, pred_base)
        base_ref_len += len(ref_base)

        ref_vis = to_visual_homograph_skeleton(ref)
        pred_vis = to_visual_homograph_skeleton(pred)
        vis_edits += levenshtein_distance(ref_vis, pred_vis)
        vis_ref_len += len(ref_vis)

    return OCREvalSummary(
        num_samples=len(references),
        strict_cer=strict_edits / strict_ref_len if strict_ref_len else 0.0,
        strict_wer=word_edits / word_ref_len if word_ref_len else 0.0,
        exact_line_acc=exact_matches / len(references),
        base_cer=base_edits / base_ref_len if base_ref_len else 0.0,
        visual_equiv_cer=vis_edits / vis_ref_len if vis_ref_len else 0.0,
        nnbsp_scores=compute_control_char_scores(references, predictions, frozenset({NNBSP})),
        mvs_scores=compute_control_char_scores(references, predictions, frozenset({MVS})),
        fvs_scores=compute_control_char_scores(references, predictions, FVS_CHARS),
    )
