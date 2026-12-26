"""Canonical overlapping multi-scale image region generation and normalized bbox cropping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ImageRegionCrop:
    """Normalized image sub-region bound to a stable unit_key and scale label."""

    unit_key: str
    bbox_norm: tuple[float, float, float, float]
    scale_label: str
    image: Any | None = None


def clamp_normalized_bbox(bbox: tuple[float, float, float, float] | list[float]) -> tuple[float, float, float, float]:
    """Clamp bbox coordinates to [0, 1] and enforce non-degenerate x2 > x1, y2 > y1."""
    if len(bbox) != 4:
        raise ValueError(f"Expected 4 bbox coordinates, got {len(bbox)}")
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid degenerate bbox_norm={(x1, y1, x2, y2)}")
    return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))


def crop_normalized_bbox(pil_image: Any, bbox_norm: tuple[float, float, float, float] | list[float]) -> Any:
    """Crop an RGB PIL image using normalized [x1, y1, x2, y2] coordinates."""
    rgb = pil_image.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = clamp_normalized_bbox(bbox_norm)
    left = int(round(x1 * w))
    top = int(round(y1 * h))
    right = max(left + 1, min(w, int(round(x2 * w))))
    bottom = max(top + 1, min(h, int(round(y2 * h))))
    return rgb.crop((left, top, right, bottom))


def _quadrant_specs(overlap: float) -> list[tuple[str, tuple[float, float, float, float], str]]:
    half = min(0.8, 0.5 + max(0.0, overlap) * 0.5)
    start = round(1.0 - half, 4)
    end = round(half, 4)
    return [
        ("region_q0", (0.0, 0.0, end, end), "quad_tl"),
        ("region_q1", (start, 0.0, 1.0, end), "quad_tr"),
        ("region_q2", (0.0, start, end, 1.0), "quad_bl"),
        ("region_q3", (start, start, 1.0, 1.0), "quad_br"),
    ]


def _aspect_split_specs(width: int, height: int) -> list[tuple[str, tuple[float, float, float, float], str]]:
    ratio = width / max(1, height)
    if ratio > 1.6:
        return [
            ("region_strip_a", (0.0, 0.0, 0.55, 1.0), "wide_left"),
            ("region_strip_b", (0.45, 0.0, 1.0, 1.0), "wide_right"),
        ]
    if height / max(1, width) > 1.6:
        return [
            ("region_strip_a", (0.0, 0.0, 1.0, 0.55), "tall_top"),
            ("region_strip_b", (0.0, 0.45, 1.0, 1.0), "tall_bot"),
        ]
    return []


def generate_multiscale_regions(
    pil_image: Any,
    *,
    overlap: float = 0.15,
    max_regions: int = 6,
    min_side: int = 128,
) -> list[ImageRegionCrop]:
    """Generate deterministic overlapping multi-scale crops for fine-grained visual retrieval."""
    if max_regions <= 0:
        return []
    rgb = pil_image.convert("RGB")
    w, h = rgb.size
    if min(w, h) < min_side:
        return []
    specs = [
        *_quadrant_specs(overlap),
        ("region_center", (0.15, 0.15, 0.85, 0.85), "center_70"),
        *_aspect_split_specs(w, h),
    ]
    out: list[ImageRegionCrop] = []
    for unit_key, bbox, label in specs[:max_regions]:
        norm_bbox = clamp_normalized_bbox(bbox)
        out.append(
            ImageRegionCrop(
                unit_key=unit_key, bbox_norm=norm_bbox, scale_label=label, image=crop_normalized_bbox(rgb, norm_bbox)
            )
        )
    return out
