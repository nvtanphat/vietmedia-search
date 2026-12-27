"""Selective answering prompts, label parsers, logistic calibration, and risk-coverage metrics."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SUFFICIENT_LABELS = frozenset({"sufficient", "insufficient", "unknown"})
VERIFICATION_LABELS = frozenset({"supported", "contradicted", "insufficient", "unknown"})

_YES_TOKENS = ("sufficient", "đủ thông tin", "đủ bằng chứng", "có đủ")
_NO_TOKENS = ("insufficient", "không đủ", "thiếu thông tin", "thiếu bằng chứng", "không có thông tin")
_CONTRA_TOKENS = ("contradicted", "mâu thuẫn", "sai lệch", "không khớp", "bác bỏ")
_SUPP_TOKENS = ("supported", "được hỗ trợ", "chính xác", "phù hợp với hình ảnh", "đúng")


def _norm_vi(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).lower().split())


def build_sufficiency_prompt(question_vi: str, ocr_snippets: list[str] | None = None) -> str:
    """Prompt for A1: decide whether supplied images actually contain enough evidence to answer."""
    ocr_line = ""
    if ocr_snippets:
        joined = " || ".join(s[:220] for s in ocr_snippets if s.strip())
        if joined:
            ocr_line = f"\nTrích đoạn OCR tham khảo: {joined[:600]}"
    return (
        "Hãy kiểm tra xem các hình ảnh được cung cấp có ĐỦ bằng chứng trực tiếp để trả lời câu hỏi hay không.\n"
        "Không đoán nếu ảnh nói về chủ đề khác hoặc thiếu con số/thông tin cần thiết.\n"
        "Chỉ trả lời DUY NHẤT một từ: SUFFICIENT hoặc INSUFFICIENT.\n"
        f"Câu hỏi: {question_vi}{ocr_line}"
    )


def build_answer_verification_prompt(question_vi: str, candidate_answer: str) -> str:
    """Prompt for A2: classify candidate answer against supplied images."""
    return (
        "Kiểm tra câu trả lời dự kiến so với các hình ảnh được cung cấp.\n"
        "Chỉ trả lời DUY NHẤT một nhãn:\n"
        "- SUPPORTED (hình ảnh xác nhận trực tiếp câu trả lời)\n"
        "- CONTRADICTED (hình ảnh mâu thuẫn với câu trả lời)\n"
        "- INSUFFICIENT (hình ảnh không đủ thông tin để xác nhận)\n"
        f"Câu hỏi: {question_vi}\n"
        f"Câu trả lời dự kiến: {candidate_answer}"
    )


def parse_sufficiency_label(raw_text: str) -> str:
    t = _norm_vi(raw_text)
    if re.search(r"\binsufficient\b", t) or any(k in t for k in _NO_TOKENS):
        return "insufficient"
    if re.search(r"\bsufficient\b", t) or any(k in t for k in _YES_TOKENS):
        return "sufficient"
    return "unknown"


def parse_verification_label(raw_text: str) -> str:
    t = _norm_vi(raw_text)
    if re.search(r"\bcontradicted\b", t) or any(k in t for k in _CONTRA_TOKENS):
        return "contradicted"
    if re.search(r"\binsufficient\b", t) or any(k in t for k in _NO_TOKENS):
        return "insufficient"
    if re.search(r"\bsupported\b", t) or any(k in t for k in _SUPP_TOKENS):
        return "supported"
    return "unknown"


@dataclass(frozen=True)
class SelectiveAnswerPolicy:
    """Calibrated selective answering gate combining retrieval, sufficiency, and verification."""

    weights: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0
    threshold: float = 0.5
    feature_schema: tuple[str, ...] = ()

    def validate_required_features(self, signal: dict[str, Any]) -> None:
        """Fail closed when any required calibrated feature declared in feature_schema is missing or None."""
        missing = sorted(
            k for k in self.feature_schema if k in ("rerank_top1", "mean_logprob") and signal.get(k) is None
        )
        if missing:
            raise ValueError(f"missing_selective_feature:{','.join(missing)}")

    @staticmethod
    def featurize(signal: dict[str, Any]) -> dict[str, float]:
        suff = str(signal.get("sufficiency_label", "unknown"))
        ver = str(signal.get("verification_label", "unknown"))
        lp = signal.get("mean_logprob")
        lp_norm = max(-1.0, min(0.0, float(lp))) if lp is not None else -0.5
        return {
            "top1_visual": float(signal.get("top1_visual", 0.0)),
            "visual_margin": float(signal.get("visual_margin", 0.0)),
            "rerank_top1": float(signal.get("rerank_top1", 0.0)),
            "ocr_overlap": float(signal.get("ocr_overlap", 0.0)),
            "bm25_top1_norm": min(1.0, float(signal.get("bm25_top1", 0.0)) / 10.0),
            "mean_logprob": lp_norm,
            "evidence_agreement": float(signal.get("evidence_agreement", 0.0)),
            "source_coverage": float(signal.get("source_coverage", 0.0)),
            "is_sufficient": 1.0 if suff == "sufficient" else 0.0,
            "is_insufficient": 1.0 if suff == "insufficient" else 0.0,
            "is_supported": 1.0 if ver == "supported" else 0.0,
            "is_contradicted": 1.0 if ver == "contradicted" else 0.0,
            "is_ver_insufficient": 1.0 if ver == "insufficient" else 0.0,
        }

    def score(self, signal: dict[str, Any]) -> float:
        self.validate_required_features(signal)
        feats = self.featurize(signal)
        z = max(-30.0, min(30.0, self.bias + sum(self.weights.get(k, 0.0) * v for k, v in feats.items())))
        return round(1.0 / (1.0 + math.exp(-z)), 6)

    def should_answer(self, signal: dict[str, Any]) -> tuple[bool, float]:
        p = self.score(signal)
        return p >= self.threshold, p

    @classmethod
    def fit_logistic_calibrated(
        cls,
        signals: list[dict[str, Any]],
        labels: list[int],
        *,
        feature_keys: list[str] | None = None,
        l2: float = 1.0,
        lr: float = 0.25,
        steps: int = 300,
        min_coverage: float = 0.85,
        target_refusal_rate: float = 0.90,
    ) -> SelectiveAnswerPolicy:
        """Fit L2-regularized logistic scorer strictly on calibration split (pure NumPy, deterministic)."""
        if len(signals) != len(labels) or not signals:
            raise ValueError("signals and labels must be non-empty and same length")
        all_keys = list(cls.featurize(signals[0]).keys())
        keys = [k for k in feature_keys if k in all_keys] if feature_keys else all_keys
        if not keys:
            raise ValueError("feature_keys must intersect SelectiveAnswerPolicy feature schema")
        x = np.array([[cls.featurize(s)[k] for k in keys] for s in signals], dtype=np.float64)
        y = np.array(labels, dtype=np.float64)
        w, b = _fit_logistic_weights(x, y, l2, lr, steps)
        probs = 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -30.0, 30.0)))
        best_thr = _best_coverage_threshold(probs, y, min_coverage, target_refusal_rate)
        return cls(
            weights={k: round(float(val), 6) for k, val in zip(keys, w, strict=True)},
            bias=round(b, 6),
            threshold=best_thr,
        )


def _best_coverage_threshold(
    probs: np.ndarray, y: np.ndarray, min_coverage: float, target_refusal_rate: float
) -> float:
    best_thr, best_score = 0.5, -1.0
    pos_mask, neg_mask = y == 1.0, y == 0.0
    for thr in np.linspace(0.05, 0.95, 91):
        pred_ans = probs >= thr
        cov = float(pred_ans[pos_mask].mean()) if pos_mask.any() else 1.0
        ref = float((~pred_ans[neg_mask]).mean()) if neg_mask.any() else 1.0
        obj = (2.0 if (cov >= min_coverage and ref >= target_refusal_rate) else 0.0) + 0.5 * (cov + ref)
        if obj > best_score:
            best_score, best_thr = obj, float(round(thr, 4))
    return best_thr


def _fit_logistic_weights(x: np.ndarray, y: np.ndarray, l2: float, lr: float, steps: int) -> tuple[np.ndarray, float]:
    w = np.zeros(x.shape[1], dtype=np.float64)
    b = 0.0
    n = float(len(y))
    for _ in range(steps):
        err = (1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -30.0, 30.0)))) - y
        w -= lr * ((x.T @ err) / n + (l2 / n) * w)
        b -= lr * float(err.mean())
    return w, b


def _summarize_risk_at_targets(coverages: list[float], risks: list[float]) -> tuple[dict[str, float], dict[str, float]]:
    n = len(coverages)
    risk_at_cov = {
        f"{tc:.2f}": round(risks[next((i for i, c in enumerate(coverages) if c >= tc - 1e-9), n - 1)], 4)
        for tc in (0.5, 0.7, 0.8, 0.85, 0.9, 1.0)
    }
    cov_at_risk = {}
    for tr in (0.1, 0.2, 0.3, 0.4):
        valid = [c for c, r in zip(coverages, risks, strict=True) if r <= tr + 1e-9]
        cov_at_risk[f"{tr:.2f}"] = round(max(valid), 4) if valid else 0.0
    return risk_at_cov, cov_at_risk


def compute_risk_coverage(confidences: list[float], candidate_losses: list[float]) -> dict[str, Any]:
    """Compute true selective risk-coverage curve & AURC from PRE-ABSTENTION candidate losses."""
    if len(confidences) != len(candidate_losses) or not confidences:
        return {"aurc": 0.0, "points": [], "risk_at_coverage": {}, "coverage_at_risk": {}}
    order = sorted(range(len(confidences)), key=lambda i: (-float(confidences[i]), i))
    cum_loss, points, risks, coverages, n = 0.0, [], [], [], len(order)
    for k, idx in enumerate(order, start=1):
        cum_loss += float(candidate_losses[idx])
        risk, cov = cum_loss / k, k / n
        risks.append(risk)
        coverages.append(cov)
        if k == n or k % max(1, n // 10) == 0:
            points.append(
                {"coverage": round(cov, 4), "risk": round(risk, 4), "threshold": round(float(confidences[idx]), 4)}
            )
    risk_at_cov, cov_at_risk = _summarize_risk_at_targets(coverages, risks)
    return {
        "aurc": round(sum(risks) / n, 4),
        "points": points,
        "risk_at_coverage": risk_at_cov,
        "coverage_at_risk": cov_at_risk,
    }


def _bin_ece_contribution(probs: list[float], labels: list[int], b: int, num_bins: int) -> float:
    lo, hi = b / num_bins, (b + 1) / num_bins
    bucket: list[tuple[float, float]] = []
    for p, y in zip(probs, labels, strict=True):
        fp = float(p)
        if lo <= fp < hi or (b == num_bins - 1 and fp == 1.0):
            bucket.append((fp, float(y)))
    if not bucket:
        return 0.0
    avg_p = sum(p for p, _ in bucket) / len(bucket)
    avg_y = sum(y for _, y in bucket) / len(bucket)
    return (len(bucket) / len(probs)) * abs(avg_p - avg_y)


def compute_ece_and_brier(probs: list[float], labels: list[int], num_bins: int = 10) -> dict[str, float]:
    """Compute Expected Calibration Error (ECE) and Brier score."""
    if len(probs) != len(labels) or not probs:
        return {"ece": 0.0, "brier": 0.0}
    brier = sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels, strict=True)) / len(probs)
    ece = sum(_bin_ece_contribution(probs, labels, b, num_bins) for b in range(num_bins))
    return {"ece": round(ece, 4), "brier": round(brier, 4)}


def fit_conformal_risk_threshold(
    cal_confidences: list[float],
    cal_losses: list[float],
    *,
    alpha: float = 0.20,
    bound_b: float = 1.0,
) -> dict[str, Any]:
    """Select threshold via Conformal Risk Control (Angelopoulos et al., ICLR 2024)."""
    n = len(cal_confidences)
    if n == 0 or n != len(cal_losses):
        return {
            "threshold": 1.0,
            "alpha": alpha,
            "n_cal": 0,
            "empirical_risk": 1.0,
            "crc_bound": 1.0,
            "feasible": False,
        }
    best_thr, best_emp, best_crc, feasible = 1.01, 0.0, bound_b / (n + 1.0), False
    for lam in sorted({round(float(c), 6) for c in cal_confidences}):
        loss_sum = sum(float(lv) for cv, lv in zip(cal_confidences, cal_losses, strict=True) if float(cv) >= lam)
        emp_r, crc_r = loss_sum / n, (loss_sum + bound_b) / (n + 1.0)
        if crc_r <= alpha + 1e-12:
            best_thr, best_emp, best_crc, feasible = lam, emp_r, crc_r, True
            break
    return {
        "threshold": round(best_thr, 6),
        "alpha": alpha,
        "bound_b": bound_b,
        "n_cal": n,
        "empirical_risk": round(best_emp, 4),
        "crc_bound": round(best_crc, 4),
        "feasible": feasible,
        "assumption_note": "Finite-sample bound assumes exchangeability; with small n or distribution shift treat as empirical risk control.",
    }
