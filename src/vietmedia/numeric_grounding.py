"""Structured Vietnamese/English quantity parsing and numeric consistency verification.

Enforces explicit contract separation across operation, operands, clause-bound entity labels,
unit groups, and provenance WITHOUT arbitrary subset-sum bags or NLI entailment claims.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from src.vietmedia.numeric_units import QTY_RE, Quantity, is_unsupported_group, parse_numeric_values, parse_quantities

__all__ = [
    "NumericVerdict",
    "Quantity",
    "assess_numeric_consistency",
    "evaluate_numeric_claim",
    "has_numeric_conflict",
    "parse_numeric_values",
    "parse_quantities",
]

_CLAUSE_SPLIT_RE = re.compile(r"[\n|;]+|(?<=\D)\.(?=\s)|(?<=\d)\.(?=\s)")

# Compound Vietnamese titles/nouns containing 'tổng' that do NOT ask for summation.
_NON_SUM_TONG_RE = re.compile(
    r"\btổng\s+(?:thống|giám\s+đốc|bí\s+thư|tư\s+lệnh|biên\s+tập|lãnh\s+sự|cục|công\s+ty|"
    r"đài|liên\s+đoàn|thư\s+ký|chỉ\s+huy|quản|thể|quan|kết|quát|duyệt|diện|sát|"
    r"tiến\s+công|tấn\s+công|biểu\s+tình)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_TONG_RE = re.compile(r"\btổng\s+hợp\b", re.IGNORECASE)
_SUM_EXPLICIT_RE = re.compile(
    r"\b(?:tổng\s+(?:cộng|số|lượng|là|mức|=|:|\d+)|tính\s+tổng|cộng\s+lại|sum|total)\b",
    re.IGNORECASE,
)
_SUM_STRUCTURAL_RE = re.compile(
    r"(?:^|[,.;:!?]\s*|\b(?:tính|cho\s+biết|hỏi|xác\s+định)\s+)tổng\s+\w+",
    re.IGNORECASE,
)
_DIFF_RE = re.compile(
    r"\b(?:chênh\s+lệch|hiệu\s+số|hiệu\s+giữa|(?:cao|thấp|nhiều|ít|lớn|nhỏ|tăng|giảm)\s+hơn\s+(?:\S+\s+){0,4}bao\s+nhiêu|difference)\b",
    re.IGNORECASE,
)
_MEAN_RE = re.compile(r"\b(?:trung\s+bình|bình\s+quân|tbc|average|mean)\b", re.IGNORECASE)
_BIND_STOPWORDS = frozenset(
    {"là", "có", "đạt", "mức", "khoảng", "gần", "hơn", "năm", "và", "của", "trong", "the", "is", "was", "of", "in"}
)


@dataclass(frozen=True, slots=True)
class NumericVerdict:
    """Structured result distinguishing exact literal match, derived op, mismatch, and uncertainty."""

    status: str  # consistent | derived_exact | numeric_mismatch | unit_mismatch | unverified | no_*_numbers
    operation: str = "literal"  # literal | sum | mean | diff | ambiguous | none
    expected_values: tuple[float, ...] = ()
    reason: str = ""


def _is_year(q: Quantity) -> bool:
    return q[1] == "scalar" and q[2].is_integer() and 1900 <= q[2] <= 2100


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, abs(b) * 1e-6)


def _qty_matches(cand: Quantity, ref: Quantity) -> bool:
    if is_unsupported_group(cand[1]) or is_unsupported_group(ref[1]):
        return False
    return cand[1] == ref[1] and _close(cand[0], ref[0])


def _is_supported_typed(group: str) -> bool:
    return group != "scalar" and not is_unsupported_group(group)


def _has_unit_mismatch(cand: Quantity, ev_qs: list[Quantity]) -> bool:
    if not _is_supported_typed(cand[1]):
        return False
    for r in ev_qs:
        if not _is_supported_typed(r[1]):
            continue
        if cand[1] != r[1] and _close(cand[2], r[2]):
            return True
        if cand[1] == r[1] and _close(cand[2], r[2]) and not _close(cand[0], r[0]):
            return True
    return False


def _has_missing_unit(ans_qs: list[Quantity], ev_qs: list[Quantity]) -> bool:
    return any(
        a[1] == "scalar" and any(_is_supported_typed(r[1]) and _close(a[2], r[2]) for r in ev_qs) for a in ans_qs
    )


def _has_unsupported_unit(ans_qs: list[Quantity], ev_qs: list[Quantity]) -> bool:
    if any(is_unsupported_group(q[1]) for q in ans_qs):
        return True
    return any(is_unsupported_group(r[1]) for r in ev_qs) and any(
        not any(_qty_matches(a, r) for r in ev_qs) for a in ans_qs
    )


def _norm_label(text: str) -> str:
    clean = unicodedata.normalize("NFC", text).lower()
    toks = [t for t in re.findall(r"\w+", clean, re.UNICODE) if t not in _BIND_STOPWORDS and not t.isdigit()]
    return " ".join(toks[:5])


def _record_clause_binding(
    clause: str, by_year: dict[int, list[Quantity]], by_label: dict[str, list[Quantity]]
) -> None:
    qs = parse_quantities(clause)
    yrs = {int(q[2]) for q in qs if _is_year(q)}
    vals = [q for q in qs if not _is_year(q) and not is_unsupported_group(q[1])]
    if len(yrs) == 1 and vals:
        by_year.setdefault(next(iter(yrs)), []).extend(vals)
    if len(vals) == 1:
        lbl = _norm_label(QTY_RE.split(clause, maxsplit=1)[0])
        if len(lbl) >= 2:
            by_label.setdefault(lbl, []).append(vals[0])


def _extract_clause_bindings(texts: list[str]) -> tuple[dict[int, list[Quantity]], dict[str, list[Quantity]]]:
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
    cleaned = _NON_SUM_TONG_RE.sub(" ", str(text or "")).strip()
    if _MEAN_RE.search(cleaned):
        return "mean"
    if _DIFF_RE.search(cleaned):
        return "diff"
    if _AMBIGUOUS_TONG_RE.search(cleaned):
        return "ambiguous"
    if _SUM_EXPLICIT_RE.search(cleaned) or _SUM_STRUCTURAL_RE.search(cleaned):
        return "sum"
    if re.search(r"\btổng\b", cleaned, re.IGNORECASE):
        return "ambiguous"
    return "literal"


def _group_non_year_quantities(ev_qs: list[Quantity]) -> tuple[dict[str, list[float]], str | None]:
    by_grp: dict[str, list[float]] = {}
    for q in ev_qs:
        if _is_year(q):
            continue
        if is_unsupported_group(q[1]):
            return {}, "unsupported_or_ambiguous_unit"
        by_grp.setdefault(q[1], []).append(q[0])
    return by_grp, None


def _compute_op(op: str, ev_qs: list[Quantity]) -> tuple[list[Quantity], str | None]:
    by_grp, err = _group_non_year_quantities(ev_qs)
    if err is not None:
        return [], err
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


def _check_op_unit_verdict(
    op: str, ans_qs: list[Quantity], ev_qs: list[Quantity], expected: list[Quantity]
) -> NumericVerdict | None:
    if _has_unsupported_unit(ans_qs, ev_qs):
        return NumericVerdict("unverified", op, (), "unsupported_or_ambiguous_unit")
    exp_raw = tuple(q[2] for q in expected)
    if any(_has_unit_mismatch(a, expected) for a in ans_qs):
        return NumericVerdict("unit_mismatch", op, exp_raw, "operation_result_unit_mismatch")
    if _has_missing_unit(ans_qs, expected):
        return NumericVerdict("unverified", op, exp_raw, "missing_unit_in_answer")
    return None


def _verify_operation_claim(
    op: str, ans_qs: list[Quantity], ev_qs: list[Quantity], *, multi_metric: bool = False
) -> NumericVerdict:
    expected, err = _compute_op(op, ev_qs)
    if err is not None:
        return NumericVerdict("unverified", op, (), err)
    if (u_err := _check_op_unit_verdict(op, ans_qs, ev_qs, expected)) is not None:
        return u_err
    exp_raw = tuple(q[2] for q in expected)
    has_expected = any(_qty_matches(a, expected[0]) for a in ans_qs)
    if has_expected and all(_qty_justified(a, expected[0], ev_qs) for a in ans_qs):
        return NumericVerdict("derived_exact", op, exp_raw, "matches_full_set_operation")
    if multi_metric:
        return NumericVerdict("unverified", op, (), "multi_metric_operands_ambiguous")
    return NumericVerdict("numeric_mismatch", op, exp_raw, "contradicts_full_set_operation")


def _verify_literal_claim(ans_qs: list[Quantity], ev_qs: list[Quantity]) -> NumericVerdict:
    if any(_has_unit_mismatch(a, ev_qs) for a in ans_qs):
        return NumericVerdict("unit_mismatch", "literal", (), "unit_group_or_scale_mismatch")
    if _has_unsupported_unit(ans_qs, ev_qs):
        return NumericVerdict("unverified", "literal", (), "unsupported_or_ambiguous_unit")
    if all(any(_qty_matches(a, r) for r in ev_qs) for a in ans_qs):
        return NumericVerdict("consistent", "literal", (), "literal_evidence_match")
    if _has_missing_unit(ans_qs, ev_qs):
        return NumericVerdict("unverified", "literal", (), "missing_unit_in_answer")
    return NumericVerdict("numeric_mismatch", "literal", (), "unmatched_numeric_value")


def _resolve_requested_operation(
    question_vi: str, answer_vi: str, ev_qs: list[Quantity]
) -> tuple[str, NumericVerdict | None]:
    q_op = _detect_operation(question_vi)
    a_op = _detect_operation(answer_vi)
    if q_op == "ambiguous" or (q_op == "literal" and a_op == "ambiguous"):
        return "ambiguous", NumericVerdict("unverified", "ambiguous", (), "ambiguous_operation")
    if q_op not in ("literal", "ambiguous") and a_op not in ("literal", "ambiguous") and q_op != a_op:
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
        question_vi, answer_vi, ans_qs, ev_qs, multi_metric=any(_is_multi_metric_doc(t) for t in evidence_texts)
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
