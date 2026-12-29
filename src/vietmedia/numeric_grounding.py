"""Structured Vietnamese/English quantity parsing and numeric consistency verification.

Enforces explicit contract separation across operation, operands, clause-bound entity labels,
unit groups, and provenance WITHOUT arbitrary subset-sum bags or NLI entailment claims.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_CLAUSE_SPLIT_RE = re.compile(r"[\n|;]+|(?<=\D)\.(?=\s)|(?<=\d)\.(?=\s)")
_QTY_RE = re.compile(
    r"(?<![\w])([-+])?(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:\s*(%|nghìn|ngàn|triệu|tỷ|tỉ)(?![\w]))?(?!\d|[.,]\d)",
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
_SUM_RE = re.compile(r"\b(?:tổng\s+(?:cộng|số|lượng|là|mức|=|:|\d+)|cộng\s+lại|sum|total)\b", re.IGNORECASE)
_DIFF_RE = re.compile(r"\b(?:chênh\s+lệch|hiệu\s+số|difference)\b", re.IGNORECASE)
_MEAN_RE = re.compile(r"\b(?:trung\s+bình|tbc|average|mean)\b", re.IGNORECASE)
_BIND_STOPWORDS = frozenset(
    {"là", "có", "đạt", "mức", "khoảng", "gần", "hơn", "năm", "và", "của", "trong", "the", "is", "was", "of", "in"}
)

Quantity = tuple[float, str, float]


@dataclass(frozen=True, slots=True)
class NumericVerdict:
    """Structured result distinguishing exact literal match, derived op, mismatch, and uncertainty."""

    status: str  # consistent | derived_exact | numeric_mismatch | unit_mismatch | unverified | no_*_numbers
    operation: str = "literal"  # literal | sum | mean | diff | none
    expected_values: tuple[float, ...] = ()
    reason: str = ""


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


def _is_range_hyphen(text: str, sign_idx: int) -> bool:
    """True when '-' joins two numeric/date bounds (e.g. '0,5%-1%', '26/7 -11/8') rather than negating."""
    j = sign_idx - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    return j >= 0 and (text[j].isdigit() or text[j] in "%°")


def parse_quantities(text: str) -> list[Quantity]:
    """Return (scaled_value, unit_group, raw_value) preserving locale decimals, attached units, and ranges."""
    src = str(text or "")
    out: list[Quantity] = []
    for m in _QTY_RE.finditer(src):
        sign, num, unit = m.group(1) or "", m.group(2), m.group(3) or ""
        if sign == "-" and _is_range_hyphen(src, m.start(1)):
            sign = ""
        try:
            rv = float(_normalize_numeric_raw(f"{sign}{num}"))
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


def _norm_label(text: str) -> str:
    clean = unicodedata.normalize("NFC", text).lower()
    toks = [t for t in re.findall(r"\w+", clean, re.UNICODE) if t not in _BIND_STOPWORDS and not t.isdigit()]
    return " ".join(toks[:5])


def _record_clause_binding(
    clause: str, by_year: dict[int, list[Quantity]], by_label: dict[str, list[Quantity]]
) -> None:
    qs = parse_quantities(clause)
    yrs = {int(q[2]) for q in qs if _is_year(q)}
    vals = [q for q in qs if not _is_year(q)]
    if len(yrs) == 1 and vals:
        by_year.setdefault(next(iter(yrs)), []).extend(vals)
    if len(vals) == 1:
        lbl = _norm_label(_QTY_RE.split(clause, maxsplit=1)[0])
        if len(lbl) >= 2:
            by_label.setdefault(lbl, []).append(vals[0])


def _extract_clause_bindings(texts: list[str]) -> tuple[dict[int, list[Quantity]], dict[str, list[Quantity]]]:
    """Extract both year-value and generic entity-label-value bindings from single-value clauses."""
    by_year: dict[int, list[Quantity]] = {}
    by_label: dict[str, list[Quantity]] = {}
    for txt in texts:
        for cl in _CLAUSE_SPLIT_RE.split(str(txt or "")):
            _record_clause_binding(cl, by_year, by_label)
    return by_year, by_label


def _map_conflict(ev_map: dict[Any, list[Quantity]], ans_map: dict[Any, list[Quantity]]) -> bool:
    for key, qs in ans_map.items():
        if (refs := ev_map.get(key)) and any(not any(_qty_matches(q, r) for r in refs) for q in qs):
            return True
    return False


def _binding_conflict(answer_vi: str, evidence_texts: list[str]) -> bool:
    ev_yr, ev_lbl = _extract_clause_bindings(evidence_texts)
    ans_yr, ans_lbl = _extract_clause_bindings([answer_vi])
    return _map_conflict(ev_yr, ans_yr) or _map_conflict(ev_lbl, ans_lbl)


def _detect_operation(text: str) -> str:
    if _SUM_RE.search(text):
        return "sum"
    if _MEAN_RE.search(text):
        return "mean"
    if _DIFF_RE.search(text):
        return "diff"
    return "literal"


def _compute_op(op: str, ev_qs: list[Quantity]) -> tuple[list[Quantity], str | None]:
    by_grp: dict[str, list[float]] = {}
    for q in ev_qs:
        if not _is_year(q):
            by_grp.setdefault(q[1], []).append(q[0])
    if len(by_grp) != 1:
        return [], "mixed_unit_groups" if len(by_grp) > 1 else "insufficient_operands"
    grp, vals = next(iter(by_grp.items()))
    if len(vals) < 2:
        return [], "insufficient_operands"
    if op == "diff" and len(vals) != 2:
        return [], "ambiguous_diff_operands"
    val = sum(vals) if op == "sum" else (sum(vals) / len(vals) if op == "mean" else abs(vals[0] - vals[1]))
    return [(val, grp, val)], None


def _qty_justified(a: Quantity, expected: Quantity, ev_qs: list[Quantity]) -> bool:
    return _qty_matches(a, expected) or any(_qty_matches(a, r) for r in ev_qs)


def _is_multi_metric_doc(txt: str) -> bool:
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(str(txt or "")) if c.strip()]
    text_only = sum(1 for c in clauses if not parse_quantities(c) and len(c) >= 3)
    non_year_vals = sum(1 for q in parse_quantities(txt) if not _is_year(q))
    return text_only >= 2 and non_year_vals >= 2


def _is_multi_metric_ocr(evidence_texts: list[str]) -> bool:
    """Detect structured multi-label OCR dumps where summing every number mixes competing metrics."""
    return any(_is_multi_metric_doc(txt) for txt in evidence_texts)


def _verify_operation_claim(
    op: str, ans_qs: list[Quantity], ev_qs: list[Quantity], *, multi_metric: bool = False
) -> NumericVerdict:
    expected, err = _compute_op(op, ev_qs)
    if err is not None:
        return NumericVerdict("unverified", op, (), err)
    exp_raw = tuple(q[2] for q in expected)
    # Never accept an operand merely because it appears literally, and never let one right claim mask a wrong one.
    if any(_has_unit_mismatch(a, expected) for a in ans_qs):
        return NumericVerdict("unit_mismatch", op, exp_raw, "operation_result_unit_mismatch")
    has_expected = any(_qty_matches(a, expected[0]) for a in ans_qs)
    all_justified = all(_qty_justified(a, expected[0], ev_qs) for a in ans_qs)
    if has_expected and all_justified:
        return NumericVerdict("derived_exact", op, exp_raw, "matches_full_set_operation")
    if multi_metric:
        return NumericVerdict("unverified", op, (), "multi_metric_operands_ambiguous")
    return NumericVerdict("numeric_mismatch", op, exp_raw, "contradicts_full_set_operation")


def _verify_literal_claim(ans_qs: list[Quantity], ev_qs: list[Quantity]) -> NumericVerdict:
    if any(_has_unit_mismatch(a, ev_qs) for a in ans_qs):
        return NumericVerdict("unit_mismatch", "literal", (), "unit_group_or_scale_mismatch")
    if all(any(_qty_matches(a, r) for r in ev_qs) for a in ans_qs):
        return NumericVerdict("consistent", "literal", (), "literal_evidence_match")
    return NumericVerdict("numeric_mismatch", "literal", (), "unmatched_numeric_value")


def _resolve_requested_operation(
    question_vi: str, answer_vi: str, ev_qs: list[Quantity]
) -> tuple[str, NumericVerdict | None]:
    q_op = _detect_operation(question_vi)
    a_op = _detect_operation(answer_vi)
    if q_op != "literal" and a_op != "literal" and q_op != a_op:
        expected, err = _compute_op(q_op, ev_qs)
        exp_raw = tuple(q[2] for q in expected) if err is None else ()
        return q_op, NumericVerdict("numeric_mismatch", q_op, exp_raw, f"operation_mismatch:{a_op}_vs_{q_op}")
    return (q_op if q_op != "literal" else a_op), None


def _verify_resolved_claim(
    question_vi: str, answer_vi: str, ans_qs: list[Quantity], ev_qs: list[Quantity], *, multi_metric: bool = False
) -> NumericVerdict:
    op, mismatch = _resolve_requested_operation(question_vi, answer_vi, ev_qs)
    if mismatch is not None:
        return mismatch
    if op != "literal":
        return _verify_operation_claim(op, ans_qs, ev_qs, multi_metric=multi_metric)
    return _verify_literal_claim(ans_qs, ev_qs)


def evaluate_numeric_claim(answer_vi: str, evidence_texts: list[str], *, question_vi: str = "") -> NumericVerdict:
    """Verify answer numbers against evidence under strict operation/entity/unit contract."""
    ev_qs = [q for t in evidence_texts for q in parse_quantities(t)]
    if not ev_qs:
        return NumericVerdict("no_evidence_numbers", "none")
    q_qs = parse_quantities(question_vi)
    ans_qs = [a for a in parse_quantities(answer_vi) if not any(_qty_matches(a, q) for q in q_qs)]
    if not ans_qs:
        return NumericVerdict("no_answer_numbers", "none")
    if _binding_conflict(answer_vi, evidence_texts):
        return NumericVerdict("numeric_mismatch", "literal", (), "entity_or_year_binding_conflict")
    return _verify_resolved_claim(
        question_vi, answer_vi, ans_qs, ev_qs, multi_metric=_is_multi_metric_ocr(evidence_texts)
    )


def assess_numeric_consistency(answer_vi: str, evidence_texts: list[str], *, question_vi: str = "") -> str:
    """Return canonical numeric consistency status string."""
    return evaluate_numeric_claim(answer_vi, evidence_texts, question_vi=question_vi).status


def has_numeric_conflict(answer_vi: str, evidence_texts: list[str], *, question_vi: str = "") -> bool:
    """True only when evaluate_numeric_claim detects a unit or numeric contradiction."""
    return assess_numeric_consistency(answer_vi, evidence_texts, question_vi=question_vi) in (
        "numeric_mismatch",
        "unit_mismatch",
    )
