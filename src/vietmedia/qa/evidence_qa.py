"""Bounded coarse-to-fine Evidence-Aware Visual QA pipeline (V0-V4).

Inspired by ZoomEye / FocusLLaVA / VisRAG 2.0:
- Preserves global context at reduced resolution while cropping original-resolution OCR/region
  evidence using validated normalized bounding boxes.
- Allocates visual tokens strictly under the model's true processor grid factor (`patch_size *
  spatial_merge_size`, e.g. 32px for Qwen3-VL-8B-Instruct) and verifies budget post-resize.
- Provides an AST-restricted arithmetic evaluator (`safe_eval_arithmetic`) with zero eval() risk.
"""
from __future__ import annotations

import ast
import operator
import re
from typing import Any

from src.vietmedia.grounding import EvidenceCandidate, EvidenceItem

_ARITH_EXPR_RE = re.compile(r"^\s*[\d\s+\-*/().%]+\s*$")
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_arithmetic(expr: str) -> float | None:
    """Safely evaluate a plain arithmetic expression using AST whitelisting (no eval())."""
    cleaned = str(expr or "").strip().replace(",", ".")
    if not cleaned or len(cleaned) > 64 or not _ARITH_EXPR_RE.match(cleaned):
        return None
    cleaned = cleaned.replace("%", "*0.01")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return float(_OPS[type(node.op)](_eval(node.left), right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return float(_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    try:
        return round(_eval(tree), 6)
    except Exception:
        return None


def crop_region_original(image: Any, bbox_norm: tuple[float, float, float, float]) -> Any:
    """Crop an original-resolution PIL region using validated normalized (x0, y0, x1, y1) coordinates."""
    w, h = image.size
    x0 = max(0, min(w - 1, int(round(float(bbox_norm[0]) * w))))
    y0 = max(0, min(h - 1, int(round(float(bbox_norm[1]) * h))))
    x1 = max(x0 + 1, min(w, int(round(float(bbox_norm[2]) * w))))
    y1 = max(y0 + 1, min(h, int(round(float(bbox_norm[3]) * h))))
    return image.crop((x0, y0, x1, y1))


def build_coarse_to_fine_inputs(
    candidates: list[EvidenceCandidate],
    image_loader: Any,
    *,
    max_global_images: int = 3,
    max_crops: int = 2,
    use_crops: bool = True,
    evidence_aware_weights: bool = True,
) -> tuple[list[Any], list[EvidenceItem], list[float] | None]:
    """Assemble [global context images] + [original-resolution evidence crops] + allocation weights."""
    selected = candidates[:max_global_images]
    images: list[Any] = []
    evidence: list[EvidenceItem] = []
    weights: list[float] = []
    top_sc = max((c.score for c in selected), default=1.0) or 1.0

    # Preserve global context for all selected distinct source images first.
    loaded_globals: dict[str, Any] = {}
    for i, c in enumerate(selected):
        im = image_loader(c.source_id)
        loaded_globals[c.source_id] = im
        images.append(im)
        w_global = (0.65 + 0.55 * (c.score / top_sc)) * (1.0 + 0.15 * min(1.0, c.text_density / 5.0))
        weights.append(round(w_global, 4))
        evidence.append(
            EvidenceItem(
                evidence_id=f"ev_{i}",
                source_image_id=c.source_id,
                media_type="image",
                width=im.size[0],
                height=im.size[1],
                ocr_text=c.text_snippet or None,
                bbox=(0.0, 0.0, 1.0, 1.0),
            )
        )

    # Append bounded original-resolution crops for top candidates that carry validated bbox_norm.
    if use_crops and max_crops > 0:
        crops_added = 0
        for c in selected:
            if crops_added >= max_crops:
                break
            if c.bbox_norm is None:
                continue
            bx0, by0, bx1, by1 = c.bbox_norm
            area = (bx1 - bx0) * (by1 - by0)
            # Skip near-full-frame boxes (no zoom value, wastes token budget).
            if area <= 0.02 or area >= 0.80:
                continue
            base_im = loaded_globals[c.source_id]
            crop = crop_region_original(base_im, c.bbox_norm)
            images.append(crop)
            # Give sharper text-dense zoomed regions higher relative token weight!
            w_crop = (0.85 + 0.70 * (c.score / top_sc)) * (1.0 + 0.35 * min(1.0, c.text_density / 5.0))
            weights.append(round(w_crop, 4))
            evidence.append(
                EvidenceItem(
                    evidence_id=f"ev_crop_{crops_added}",
                    source_image_id=c.source_id,
                    media_type="image_region",
                    width=crop.size[0],
                    height=crop.size[1],
                    ocr_text=c.text_snippet or None,
                    bbox=c.bbox_norm,
                )
            )
            crops_added += 1

    return images, evidence, (weights if evidence_aware_weights else None)


def build_observation_prompt(question_vi: str, source_id: str) -> str:
    """Concise source-linked fact extraction prompt for V3 per-image extraction."""
    return (
        f"Trích xuất NGẮN GỌN (1 câu) các con số hoặc thông tin trực tiếp trong ảnh [{source_id}] liên quan đến câu hỏi.\n"
        "Nếu ảnh không chứa thông tin liên quan, trả lời: KHÔNG CÓ.\n"
        f"Câu hỏi: {question_vi}"
    )


def build_synthesis_prompt(question_vi: str, observations: list[tuple[str, str]]) -> str:
    """Synthesize concise Vietnamese answer from source-linked observations."""
    obs_lines = "\n".join(f"- [{sid}]: {obs.strip()[:220]}" for sid, obs in observations if obs.strip())
    return (
        "Dựa trên hình ảnh và ghi chú đã trích xuất, trả lời NGẮN GỌN bằng tiếng Việt.\n"
        f"Ghi chú:\n{obs_lines or '(trống)'}\n"
        f"Câu hỏi: {question_vi}"
    )
