"""Post-processing: N-best beam reranking (LM + Unicode 12.1+ rules) & confidence flagging.

Solves the final ~1% Traditional Mongolian OCR accuracy gap:
1. Visual homograph disambiguation (`o/u`, `ö/ü`, `t/d`, `a/e`) via character N-gram LM (or KenLM)
   + vowel-harmony penalty across Top-K beam hypotheses.
2. Strict Unicode 12.1+ canonicalization (`normalize_mongolian`) and control-char validation.
3. Word-level confidence & Top-K alternative extraction for 1-click proofreading in the Web UI.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from mongolia_ocr.unicode_utils import NNBSP, normalize_mongolian, validate_mongolian
from mongolia_ocr.unicode_utils.normalizer import check_word_vowel_harmony

_ARABIC_DIGIT_RE = re.compile(r"[0-9]")
_MONG_DIGIT_RE = re.compile(r"[\u1810-\u1819]")
# Strictly native Mongolian stem letters (no MVS, no digits, no Galik/foreign letters ᠸ-ᡀ)
_MONG_PLAIN_STEM_RE = re.compile(r"^[\u1820-\u183a\u180b-\u180d\u180f]+$")
_ALI_GALI_RE = re.compile(r"[\u1880-\u18aa]")
_STRAY_ASCII_SEMI_RE = re.compile(r"(?<=[\u1820-\u1842\u180b-\u180f]);|;(?=[\u1820-\u1842])")
_PAIRED_BRACKETS: tuple[tuple[str, str], ...] = (
    ("《", "》"),
    ("〈", "〉"),
    ("〔", "〕"),
    ("【", "】"),
    ("（", "）"),
    ("(", ")"),
    ("[", "]"),
    ("「", "」"),
    ("『", "』"),
)
_EDGE_PUNCT_RE = re.compile(
    r"^([《〈（(「『【\[“‘\"'«›—\-]*)(.+?)([》〉）)」』】\]”’\"'»›\u1800-\u1805.,;:!?—\-]*)$"
)

_SINGLE_VISUAL_TWINS: dict[str, tuple[str, ...]] = {
    "\u1823": ("\u1824", "\u1832", "\u1833"),  # ᠣ -> ᠤ, ᠲ, ᠳ
    "\u1824": ("\u1823", "\u1832", "\u1833"),  # ᠤ -> ᠣ, ᠲ, ᠳ
    "\u1825": ("\u1826", "\u1832", "\u1833"),  # ᠥ -> ᠦ, ᠲ, ᠳ
    "\u1826": ("\u1825", "\u1832", "\u1833"),  # ᠦ -> ᠥ, ᠲ, ᠳ
    "\u1832": ("\u1833", "\u1823", "\u1824", "\u1825", "\u1826"),  # ᠲ -> ᠳ, ᠣ, ᠤ, ᠥ, ᠦ
    "\u1833": ("\u1832", "\u1823", "\u1824", "\u1825", "\u1826"),  # ᠳ -> ᠲ, ᠣ, ᠤ, ᠥ, ᠦ
    "\u1820": ("\u1821", "\u1828"),  # ᠠ -> ᠡ, ᠨ
    "\u1821": ("\u1820", "\u1828"),  # ᠡ -> ᠠ, ᠨ
    "\u1828": ("\u1820", "\u1821"),  # ᠨ -> ᠠ, ᠡ
    "\u182d": ("\u182c",),  # ᠭ -> ᠬ
    "\u182c": ("\u182d",),  # ᠬ -> ᠭ
    "\u1822": ("\u1836",),  # ᠢ -> ᠶ
    "\u1836": ("\u1822",),  # ᠶ -> ᠢ
}

# Word-final 2-char visual twins (round belly + final sweeping tail: ᠦᠨ/ᠥᠨ <-> ᠲᠡ/ᠳᠡ, ᠤᠨ/ᠣᠨ <-> ᠲᠠ/ᠳᠠ)
_FINAL_2_VISUAL_TWINS: dict[str, tuple[str, ...]] = {
    "\u1826\u1828": ("\u1832\u1821", "\u1833\u1821", "\u1825\u1828"),
    "\u1825\u1828": ("\u1832\u1821", "\u1833\u1821", "\u1826\u1828"),
    "\u1824\u1828": ("\u1832\u1820", "\u1833\u1820", "\u1823\u1828"),
    "\u1823\u1828": ("\u1832\u1820", "\u1833\u1820", "\u1824\u1828"),
    "\u1832\u1821": ("\u1826\u1828", "\u1833\u1821"),
    "\u1833\u1821": ("\u1826\u1828", "\u1832\u1821"),
    "\u1832\u1820": ("\u1824\u1828", "\u1833\u1820"),
    "\u1833\u1820": ("\u1824\u1828", "\u1832\u1820"),
}


def _generate_visual_twin_stems(stem: str) -> set[str]:
    """Generate visually near-identical Traditional Mongolian spelling variants for a stem."""
    cands: set[str] = set()
    for i, ch in enumerate(stem):
        for rep in _SINGLE_VISUAL_TWINS.get(ch, ()):
            cands.add(stem[:i] + rep + stem[i + 1 :])
    if len(stem) >= 3 and stem[-2:] in _FINAL_2_VISUAL_TWINS:
        for rep in _FINAL_2_VISUAL_TWINS[stem[-2:]]:
            cands.add(stem[:-2] + rep)
    cands.discard(stem)
    return cands


def _mask_digits_for_lm(text: str) -> str:
    """Replace concrete digits with class placeholders ('0' / '᠐') for LM scoring.

    A character LM should reward valid numeric syntax (e.g. a 4-digit year before `ᠣᠨ ᠤ`),
    but must NEVER bias one concrete number (e.g. `2010`) over another visually observed
    number (e.g. `2200` or `2280`).
    """
    return _MONG_DIGIT_RE.sub("\u1810", _ARABIC_DIGIT_RE.sub("0", text))


@dataclass
class WordFlag:
    """Word-level confidence, proofreading flag, and Top-K alternatives."""

    word: str
    confidence: float
    flagged: bool
    reason: str = ""
    alternatives: list[str] = field(default_factory=list)


@dataclass
class PostProcessedLine:
    """Final strict Unicode 12.1+ OCR line with confidence and proofreading diagnostics."""

    text: str
    confidence: float
    alternatives: list[str]
    word_flags: list[WordFlag]
    warnings: list[str]


class SimpleCharNGramLM:
    """Zero-dependency smoothed character N-gram LM for fast Traditional Mongolian reranking.

    Can be trained in seconds from `data/corpus/clean_lines.txt` and saved to `.json.gz`.
    """

    def __init__(self, order: int = 5, alpha: float = 0.05, mask_digits: bool = True) -> None:
        self.order = order
        self.alpha = alpha
        self.mask_digits = mask_digits
        self.vocab_size = 175
        self.ngram_counts: dict[str, int] = {}
        self.context_counts: dict[str, int] = {}

    def fit(self, lines: Iterable[str], *, min_count: int = 2) -> SimpleCharNGramLM:
        """Fit character N-gram counts over strict Unicode Mongolian corpus lines."""
        ngrams: Counter[str] = Counter()
        contexts: Counter[str] = Counter()
        vocab: set[str] = set()
        pad = "^" * (self.order - 1)

        for raw in lines:
            text = normalize_mongolian(raw)
            if not text:
                continue
            if self.mask_digits:
                text = _mask_digits_for_lm(text)
            vocab.update(text)
            padded = pad + text + "$"
            for i in range(len(padded) - self.order + 1):
                ng = padded[i : i + self.order]
                ctx = ng[:-1]
                ngrams[ng] += 1
                contexts[ctx] += 1

        self.vocab_size = max(128, len(vocab) + 4)
        self.ngram_counts = {k: v for k, v in ngrams.items() if v >= min_count}
        # Recompute context totals consistent with kept n-grams
        ctx_sum: defaultdict[str, int] = defaultdict(int)
        for ng, cnt in self.ngram_counts.items():
            ctx_sum[ng[:-1]] += cnt
        self.context_counts = dict(ctx_sum)
        return self

    def score(self, text: str) -> float:
        """Return total natural log-probability of a Mongolian text string."""
        if not text:
            return 0.0
        scored_text = _mask_digits_for_lm(text) if self.mask_digits else text
        padded = ("^" * (self.order - 1)) + scored_text + "$"
        log_p = 0.0
        denom_add = self.alpha * self.vocab_size
        for i in range(len(padded) - self.order + 1):
            ng = padded[i : i + self.order]
            ctx = ng[:-1]
            c_ng = self.ngram_counts.get(ng, 0)
            c_ctx = self.context_counts.get(ctx, 0)
            p = (c_ng + self.alpha) / (c_ctx + denom_add)
            log_p += math.log(p)
        return log_p

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "order": self.order,
            "alpha": self.alpha,
            "mask_digits": self.mask_digits,
            "vocab_size": self.vocab_size,
            "ngram_counts": self.ngram_counts,
            "context_counts": self.context_counts,
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if out.suffix == ".gz":
            out.write_bytes(gzip.compress(raw))
        else:
            out.write_bytes(raw)
        return out

    @classmethod
    def load(cls, path: str | Path) -> SimpleCharNGramLM:
        p = Path(path)
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        lm = cls(
            order=int(data["order"]),
            alpha=float(data["alpha"]),
            mask_digits=bool(data.get("mask_digits", False)),
        )
        lm.vocab_size = int(data["vocab_size"])
        lm.ngram_counts = {str(k): int(v) for k, v in data["ngram_counts"].items()}
        lm.context_counts = {str(k): int(v) for k, v in data["context_counts"].items()}
        return lm


class MongolianPostProcessor:
    """Reranks Top-K OCR hypotheses using LM + Unicode 12.1+ validation and flags uncertain words."""

    def __init__(
        self,
        *,
        lm_path: str | Path | None = None,
        lm_weight: float = 0.25,
        error_penalty: float = 3.0,
        harmony_penalty: float = 0.65,
        unmatched_bracket_penalty: float = 1.6,
        stray_punct_penalty: float = 2.2,
        ali_gali_penalty: float = 1.4,
        confidence_threshold: float = 0.90,
    ) -> None:
        self.lm_weight = lm_weight
        self.error_penalty = error_penalty
        self.harmony_penalty = harmony_penalty
        self.unmatched_bracket_penalty = unmatched_bracket_penalty
        self.stray_punct_penalty = stray_punct_penalty
        self.ali_gali_penalty = ali_gali_penalty
        self.confidence_threshold = confidence_threshold
        self.lm: SimpleCharNGramLM | None = None

        if lm_path is not None and Path(lm_path).exists():
            self.lm = SimpleCharNGramLM.load(lm_path)

    @staticmethod
    def _count_unmatched_brackets(text: str) -> int:
        return sum(abs(text.count(op) - text.count(cl)) for op, cl in _PAIRED_BRACKETS)

    def _score_candidate(self, text: str, ocr_log_prob: float) -> tuple[float, list[str]]:
        rep = validate_mongolian(text, check_harmony=True)
        n_err = len(rep.errors)
        n_harm = sum(1 for w in rep.warnings if w.code == "VOWEL_HARMONY_MIXED")
        n_unmatched = self._count_unmatched_brackets(text)
        n_stray_semi = len(_STRAY_ASCII_SEMI_RE.findall(text))
        n_ali_gali = len(_ALI_GALI_RE.findall(text))
        lm_score = self.lm.score(text) if self.lm is not None else 0.0
        total = (
            ocr_log_prob
            + self.lm_weight * lm_score
            - self.error_penalty * n_err
            - self.harmony_penalty * n_harm
            - self.unmatched_bracket_penalty * n_unmatched
            - self.stray_punct_penalty * n_stray_semi
            - self.ali_gali_penalty * n_ali_gali
        )
        warnings = [f"[{i.code}] {i.message}" for i in rep.issues]
        return total, warnings

    def _review_visual_confusable_words(
        self,
        text: str,
    ) -> tuple[str, dict[int, list[str]]]:
        """Rescue isolated visual-twin OCR errors pruned from long-column beams via 5-gram LM.

        Uses strict two-tier safety gates to achieve near-zero false over-corrections:
        - Tier 1 (Auto-fix): broken native stem (`orig_avg <= -3.45` or mixed harmony) with a
          rock-solid visual twin (`best_avg >= -2.45`) that improves local context LM by >= +8.0.
        - Tier 2 (1-click suggestion only): moderate anomaly (`orig_avg <= -2.95`, gain >= +6.5)
          injected into `word_flags.alternatives` without overwriting the recognized text.
        """
        if not text or self.lm is None:
            return text, {}

        words = text.split(" ")
        new_words = list(words)
        extra_alts: dict[int, list[str]] = {}

        for idx, tok in enumerate(words):
            m_edge = _EDGE_PUNCT_RE.match(tok)
            if not m_edge:
                continue
            lead_p, core, trail_p = m_edge.groups()
            parts = core.split(NNBSP)
            stem = parts[0]
            if not (3 <= len(stem) <= 12 and _MONG_PLAIN_STEM_RE.match(stem)):
                continue

            orig_avg = self.lm.score(stem) / (len(stem) + 1)
            orig_harm = 1 if check_word_vowel_harmony(stem) == "mixed" else 0
            if orig_avg > -2.95 and orig_harm == 0:
                continue

            prev_ctx = new_words[idx - 1][-6:] if idx > 0 else ""
            next_ctx = words[idx + 1][:8] if idx + 1 < len(words) else ""
            orig_win = f"{prev_ctx} {tok} {next_ctx}".strip()
            orig_win_lp = self.lm.score(orig_win)

            best_tok = ""
            best_gain = 0.0
            best_avg = -99.0
            for cand_stem in _generate_visual_twin_stems(stem):
                if check_word_vowel_harmony(cand_stem) == "mixed" and orig_harm == 0:
                    continue
                cand_tok = lead_p + NNBSP.join([cand_stem, *parts[1:]]) + trail_p
                if not validate_mongolian(cand_tok, check_harmony=False).is_strict_valid:
                    continue
                cand_win = f"{prev_ctx} {cand_tok} {next_ctx}".strip()
                gain = self.lm.score(cand_win) - orig_win_lp
                if gain > best_gain:
                    cand_avg = self.lm.score(cand_stem) / (len(cand_stem) + 1)
                    if cand_avg >= -2.45:
                        best_gain = gain
                        best_tok = cand_tok
                        best_avg = cand_avg

            if not best_tok:
                continue

            if (orig_avg <= -3.45 or orig_harm == 1) and best_gain >= 8.0:
                new_words[idx] = best_tok
                extra_alts[idx] = [tok]  # Preserve original OCR spelling as 1-click fallback
            elif best_gain >= 6.5 and best_avg >= -2.45:
                extra_alts[idx] = [best_tok]

        return " ".join(new_words), extra_alts

    def _build_word_flags(
        self,
        best_text: str,
        token_probs: Sequence[float],
        alt_texts: list[str],
        extra_word_alts: dict[int, list[str]] | None = None,
    ) -> list[WordFlag]:
        """Compute per-word confidence, vowel-harmony check, and beam alternatives."""
        if not best_text:
            return []

        words = best_text.split(" ")
        alt_word_lists = [alt.split(" ") for alt in alt_texts]
        flags: list[WordFlag] = []

        cursor = 0
        for w_idx, word in enumerate(words):
            w_len = len(word)
            if token_probs:
                slice_probs = token_probs[cursor : cursor + w_len]
                w_conf = sum(slice_probs) / len(slice_probs) if slice_probs else 1.0
            else:
                w_conf = 1.0
            cursor += w_len + 1  # +1 for separating space

            rep = validate_mongolian(word, check_harmony=True)
            reasons: list[str] = []
            if w_conf < self.confidence_threshold:
                reasons.append(f"low_confidence({w_conf:.2f})")
            if not rep.is_strict_valid:
                reasons.append(rep.errors[0].code)
            elif any(w.code == "VOWEL_HARMONY_MIXED" for w in rep.warnings):
                reasons.append("vowel_harmony_check")
            if _ALI_GALI_RE.search(word):
                reasons.append("rare_ali_gali_check")
            if _STRAY_ASCII_SEMI_RE.search(word):
                reasons.append("stray_punct_check")
            elif any(
                (best_text.count(op) != best_text.count(cl)) and (op in word or cl in word)
                for op, cl in _PAIRED_BRACKETS
            ):
                reasons.append("unmatched_bracket_check")

            # Gather distinct alternative spellings at the same word slot from Top-K beams + LM review
            word_alts: list[str] = []
            if extra_word_alts and w_idx in extra_word_alts:
                for ea in extra_word_alts[w_idx]:
                    if ea != word and ea not in word_alts:
                        word_alts.append(ea)
            for aw in alt_word_lists:
                if len(aw) == len(words) and aw[w_idx] != word and aw[w_idx] not in word_alts:
                    word_alts.append(aw[w_idx])

            flags.append(
                WordFlag(
                    word=word,
                    confidence=round(float(w_conf), 4),
                    flagged=bool(reasons),
                    reason=", ".join(reasons),
                    alternatives=word_alts[:3],
                )
            )
        return flags

    def rerank_and_validate(
        self,
        candidates: Sequence[tuple[str, float, Sequence[float]]],
    ) -> PostProcessedLine:
        """Select the highest-scoring strict Unicode candidate and annotate word confidences.

        Args:
            candidates: List of `(raw_decoded_text, cumulative_log_prob, per_token_probs)`
        """
        if not candidates:
            return PostProcessedLine(text="", confidence=0.0, alternatives=[], word_flags=[], warnings=[])

        scored: list[tuple[float, str, Sequence[float], list[str]]] = []
        seen_texts: set[str] = set()
        for raw_txt, ocr_lp, tok_probs in candidates:
            norm_txt = normalize_mongolian(raw_txt)
            if norm_txt in seen_texts:
                continue
            seen_texts.add(norm_txt)
            sc, warns = self._score_candidate(norm_txt, ocr_lp)
            scored.append((sc, norm_txt, tok_probs, warns))

        scored.sort(key=lambda item: item[0], reverse=True)
        _, best_text, best_probs, best_warnings = scored[0]
        alt_texts = [item[1] for item in scored[1:4] if item[1]]

        reviewed_text, extra_word_alts = self._review_visual_confusable_words(best_text)
        if reviewed_text != best_text:
            if best_text not in alt_texts:
                alt_texts.insert(0, best_text)
            best_text = reviewed_text

        mean_conf = (
            sum(best_probs) / len(best_probs) if best_probs else 1.0
        )
        word_flags = self._build_word_flags(best_text, best_probs, alt_texts, extra_word_alts)

        return PostProcessedLine(
            text=best_text,
            confidence=round(float(mean_conf), 4),
            alternatives=alt_texts[:3],
            word_flags=word_flags,
            warnings=best_warnings,
        )
