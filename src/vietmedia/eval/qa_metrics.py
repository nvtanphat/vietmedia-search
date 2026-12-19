"""Provider-independent Vietnamese QA metrics: ANLS and Token-F1."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_answer_vi(text: str) -> str:
    """Normalize Vietnamese answer preserving accents (NFC, lower, strip punct/ws)."""
    nfc = unicodedata.normalize("NFC", text).lower()
    no_punct = _PUNCT_RE.sub(" ", nfc)
    return _WS_RE.sub(" ", no_punct).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_anls(prediction: str, ground_truth: str, threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (thresholded at 0.5)."""
    p = normalize_answer_vi(prediction)
    g = normalize_answer_vi(ground_truth)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    dist = _levenshtein(p, g)
    nl = dist / max(len(p), len(g))
    sim = 1.0 - nl
    return round(sim if sim >= threshold else 0.0, 6)


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 preserving Vietnamese diacritics."""
    p_toks = normalize_answer_vi(prediction).split()
    g_toks = normalize_answer_vi(ground_truth).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return round(2 * prec * rec / (prec + rec), 6)
