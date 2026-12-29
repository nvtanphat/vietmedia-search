"""Deterministic Vietnamese/English quantity parsing and numeric consistency checks.

Explicitly distinguishes exact evidence matches, full-set derived arithmetic, unit mismatches,
and year-bound contradictions WITHOUT arbitrary subset-sum bags or NLI entailment claims.
"""

from __future__ import annotations

import re

_CLAUSE_SPLIT_RE = re.compile(r"[\n|;]+|(?<=\D)\.(?=\s)|(?<=\d)\.(?=\s)")
_QTY_RE = re.compile(
    r"(?<![\w])([-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d+(?:[.,]\d+)?)"
    r"(?:\s*(%|nghìn|ngàn|triệu|tỷ|tỉ))?(?![\w])",
    re.IGNORECASE,
)
_UNIT_SCALES = {
    "%": ("percent", 1.0),
    "nghìn": ("mag", 1e3),
    "ngàn": ("mag", 1e3),
    "triệu": ("mag", 1e6),
    "tỷ": ("mag", 1e9),
    "tỉ": ("mag", 1e9),
}
_SUM_RE = re.compile(r"\b(?:tổng\s+(?:cộng|số|là|mức|=|:|\d+)|cộng\s+lại|sum|total)\b", re.IGNORECASE)
_DIFF_RE = re.compile(r"\b(?:chênh\s+lệch|hiệu\s+số|difference)\b", re.IGNORECASE)
_MEAN_RE = re.compile(r"\b(?:trung\s+bình|tbc|average|mean)\b", re.IGNORECASE)

Quantity = tuple[float, str, float]


def _is_thousands_grouped(raw: str, sep: str) -> bool:
    if raw.count(sep) > 1:
        return True
    if raw.count(sep) != 1:
        return False
    int_part, frac_part = raw.split(sep, 1)
    clean_int = int_part.lstrip("+-")
    return len(frac_part) == 3 and 1 <= len(clean_int) <= 3 and clean_int != "0"


def _normalize_numeric_raw(raw: str) -> str:
    if "." in raw and "," in raw:
        return raw.replace(".", "").replace(",", ".") if raw.rfind(",") > raw.rfind(".") else raw.replace(",", "")
    if _is_thousands_grouped(raw, "."):
        return raw.replace(".", "")
    if _is_thousands_grouped(raw, ","):
        return raw.replace(",", "")
    return raw.replace(",", ".")


def parse_quantities(text: str) -> list[Quantity]:
    """Return (scaled_value, unit_group, raw_value) preserving locale decimals and VI scales."""
    out: list[Quantity] = []
    for raw, unit in _QTY_RE.findall(str(text or "")):
        try:
            rv = float(_normalize_numeric_raw(raw))
        except ValueError:
            continue
        grp, scale = _UNIT_SCALES.get(unit.lower(), ("scalar", 1.0))
        out.append((rv * scale, grp, rv))
    return out


def parse_numeric_values(text: str) -> list[float]:
    """Parse Vietnamese/English numeric literals preserving thousands grouping and decimals."""
    return [rv for _sv, _grp, rv in parse_quantities(text)]


def _is_year(q: Quantity) -> bool:
    return q[1] == "scalar" and q[2].is_integer() and 1900 <= q[2] <= 2100


def _clause_year_vals(clause: str) -> tuple[int, list[Quantity]] | None:
    qs = parse_quantities(clause)
    yrs = {int(q[2]) for q in qs if _is_year(q)}
    vals = [q for q in qs if not _is_year(q)]
    return (next(iter(yrs)), vals) if len(yrs) == 1 and vals else None


def _year_value_map(texts: list[str]) -> dict[int, list[Quantity]]:
    ymap: dict[int, list[Quantity]] = {}
    for txt in texts:
        for cl in _CLAUSE_SPLIT_RE.split(str(txt or "")):
            if pair := _clause_year_vals(cl):
                ymap.setdefault(pair[0], []).extend(pair[1])
    return ymap


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, abs(b) * 1e-6)


def _qty_matches(cand: Quantity, ref: Quantity) -> bool:
    return _close(cand[0], ref[0]) if cand[1] == ref[1] else (cand[1] == "scalar" and _close(cand[2], ref[2]))


def _has_unit_mismatch(cand: Quantity, ev_qs: list[Quantity]) -> bool:
    for r in ev_qs:
        if not _close(cand[2], r[2]):
            continue
        if (cand[1] != "scalar" and r[1] != "scalar" and cand[1] != r[1]) or (
            cand[1] == "mag" and r[1] == "mag" and not _close(cand[0], r[0])
        ):
            return True
    return False


def _group_ops(grp: str, vals: list[float], flags: tuple[bool, bool, bool]) -> list[Quantity]:
    if len(vals) < 2:
        return []
    want_sum, want_mean, want_diff = flags
    out: list[Quantity] = []
    if want_sum:
        out.append((sum(vals), grp, sum(vals)))
    if want_mean:
        mean_v = sum(vals) / len(vals)
        out.append((mean_v, grp, mean_v))
    if want_diff and len(vals) == 2:
        diff_v = abs(vals[0] - vals[1])
        out.append((diff_v, grp, diff_v))
    return out


def _full_set_derived(ev_qs: list[Quantity], cue_text: str) -> list[Quantity]:
    flags = (bool(_SUM_RE.search(cue_text)), bool(_MEAN_RE.search(cue_text)), bool(_DIFF_RE.search(cue_text)))
    if not any(flags):
        return []
    by_grp: dict[str, list[float]] = {}
    for q in ev_qs:
        if not _is_year(q):
            by_grp.setdefault(q[1], []).append(q[0])
    return [item for grp, vals in by_grp.items() for item in _group_ops(grp, vals, flags)]


def _year_conflict(answer_vi: str, evidence_texts: list[str]) -> bool:
    ev_ymap = _year_value_map(evidence_texts)
    for y, qs in _year_value_map([answer_vi]).items():
        if (refs := ev_ymap.get(y)) and any(not any(_qty_matches(q, r) for r in refs) for q in qs):
            return True
    return False


def _classify_qty(qty: Quantity, ev_qs: list[Quantity], derived: list[Quantity]) -> str:
    if any(_qty_matches(qty, r) for r in ev_qs):
        return "consistent"
    if any(_qty_matches(qty, d) for d in derived):
        return "derived_exact"
    return "unit_mismatch" if _has_unit_mismatch(qty, ev_qs) else "numeric_mismatch"


def _merge_numeric_statuses(statuses: set[str]) -> str:
    for label in ("unit_mismatch", "numeric_mismatch", "derived_exact"):
        if label in statuses:
            return label
    return "consistent"


def assess_numeric_consistency(answer_vi: str, evidence_texts: list[str], *, question_vi: str = "") -> str:
    """Return structured numeric verdict without arbitrary subset-sum bags or NLI claims."""
    ev_qs = [q for t in evidence_texts for q in parse_quantities(t)]
    if not ev_qs:
        return "no_evidence_numbers"
    q_qs = parse_quantities(question_vi)
    ans_qs = [a for a in parse_quantities(answer_vi) if not any(_qty_matches(a, q) for q in q_qs)]
    if not ans_qs:
        return "no_answer_numbers"
    if _year_conflict(answer_vi, evidence_texts):
        return "numeric_mismatch"
    derived = _full_set_derived(ev_qs, f"{question_vi} {answer_vi}")
    return _merge_numeric_statuses({_classify_qty(a, ev_qs, derived) for a in ans_qs})


def has_numeric_conflict(answer_vi: str, evidence_texts: list[str], *, question_vi: str = "") -> bool:
    """True only when assess_numeric_consistency detects a unit or numeric contradiction."""
    return assess_numeric_consistency(answer_vi, evidence_texts, question_vi=question_vi) in (
        "numeric_mismatch",
        "unit_mismatch",
    )
