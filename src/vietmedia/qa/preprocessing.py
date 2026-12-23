"""Canonical multimodal image preprocessing shared by training, evaluation, and production inference.

Derives spatial grid alignment (patch_size * spatial_merge_size) from the actual Qwen3-VL
processor/vision config rather than hardcoding Qwen2-VL's 28px factor.
For Qwen/Qwen3-VL-8B-Instruct (rev 0c351dd0): patch_size=16, spatial_merge_size=2 => factor=32.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_QWEN3_VL_PATCH_SIZE = 16
DEFAULT_QWEN3_VL_MERGE_SIZE = 2
DEFAULT_QWEN3_VL_FACTOR = DEFAULT_QWEN3_VL_PATCH_SIZE * DEFAULT_QWEN3_VL_MERGE_SIZE


@dataclass(frozen=True)
class VisionGridSpec:
    """Processor-derived spatial/temporal grid specification for accurate visual token budgeting."""

    patch_size: int = DEFAULT_QWEN3_VL_PATCH_SIZE
    spatial_merge_size: int = DEFAULT_QWEN3_VL_MERGE_SIZE
    temporal_patch_size: int = 2

    @property
    def spatial_factor(self) -> int:
        return self.patch_size * self.spatial_merge_size

    @property
    def merge_area(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    def estimate_tokens(self, width: int, height: int) -> int:
        gw = max(1, (max(1, width) + self.patch_size - 1) // self.patch_size)
        gh = max(1, (max(1, height) + self.patch_size - 1) // self.patch_size)
        return max(1, (gw * gh) // max(1, self.merge_area))


def resolve_vision_grid_spec(processor: Any = None, model_config: Any = None) -> VisionGridSpec:
    """Read patch_size, spatial_merge_size, and temporal_patch_size from processor or model config."""
    patch_size = DEFAULT_QWEN3_VL_PATCH_SIZE
    merge_size = DEFAULT_QWEN3_VL_MERGE_SIZE
    temporal = 2

    img_proc = getattr(processor, "image_processor", None) if processor is not None else None
    if img_proc is not None:
        ps = getattr(img_proc, "patch_size", None)
        ms = getattr(img_proc, "merge_size", None) or getattr(img_proc, "spatial_merge_size", None)
        tp = getattr(img_proc, "temporal_patch_size", None)
        if ps:
            patch_size = int(ps)
        if ms:
            merge_size = int(ms)
        if tp:
            temporal = int(tp)

    vc = getattr(model_config, "vision_config", None) if model_config is not None else None
    if vc is not None:
        ps = getattr(vc, "patch_size", None)
        ms = getattr(vc, "spatial_merge_size", None) or getattr(vc, "merge_size", None)
        tp = getattr(vc, "temporal_patch_size", None)
        if ps:
            patch_size = int(ps)
        if ms:
            merge_size = int(ms)
        if tp:
            temporal = int(tp)

    return VisionGridSpec(patch_size=patch_size, spatial_merge_size=merge_size, temporal_patch_size=temporal)


def compute_visual_tokens_from_grid(image_grid_thw: Any, spatial_merge_size: int = DEFAULT_QWEN3_VL_MERGE_SIZE) -> int:
    """Compute exact visual tokens emitted to the LLM backbone from processor `image_grid_thw`."""
    if image_grid_thw is None:
        return 0
    merge_area = max(1, int(spatial_merge_size) ** 2)
    try:
        return int((image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).sum().item()) // merge_area
    except Exception:
        total = 0
        for row in image_grid_thw:
            total += int(row[0]) * int(row[1]) * int(row[2])
        return total // merge_area


def resize_image_max_side(img: Any, max_side: int = 768) -> Any:
    """Resize a PIL image so max(width, height) <= max_side, preserving aspect ratio."""
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def allocate_dynamic_image_sizes(
    image_sizes: list[tuple[int, int]],
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    per_image_max_pixels: int = 1_003_520,
    patch_multiple: int = DEFAULT_QWEN3_VL_FACTOR,
    weights: list[float] | None = None,
) -> list[tuple[int, int]]:
    """Allocate deterministic, aspect-ratio-preserving (width, height) targets under a shared pixel budget.

    Snaps dimensions to multiples of the model's true `patch_size * spatial_merge_size` grid (32px
    for Qwen3-VL-8B-Instruct). Optional positive `weights` enable evidence-aware allocation (V2)
    at an identical total pixel/visual-token budget.
    """
    if not image_sizes:
        raise ValueError("image_sizes must be non-empty")
    if total_pixel_budget <= 0 or patch_multiple <= 0:
        raise ValueError("total_pixel_budget and patch_multiple must be positive")
    n = len(image_sizes)
    min_px = max(patch_multiple * patch_multiple, int(per_image_min_pixels))
    max_px = max(min_px, int(per_image_max_pixels))

    if weights is not None and len(weights) == n and sum(max(0.0, float(w)) for w in weights) > 0.0:
        pos_w = [max(0.05, float(w)) for w in weights]
        w_sum = sum(pos_w)
        raw_budgets = [total_pixel_budget * (w / w_sum) for w in pos_w]
        targets_px = [min(max_px, max(min_px, int(b))) for b in raw_budgets]
    else:
        uniform = min(max_px, max(min_px, total_pixel_budget // n))
        targets_px = [uniform] * n

    # Enforce hard total_pixel_budget ceiling strictly across all images.
    tot_px = sum(targets_px)
    if tot_px > total_pixel_budget:
        scale_b = total_pixel_budget / tot_px
        floor_px = patch_multiple * patch_multiple
        targets_px = [max(floor_px, int(b * scale_b)) for b in targets_px]

    out: list[tuple[int, int]] = []
    for (w, h), target_px in zip(image_sizes, targets_px, strict=True):
        w = max(1, int(w))
        h = max(1, int(h))
        area = w * h
        scale = 1.0 if area <= target_px else (target_px / area) ** 0.5
        tw = max(patch_multiple, int(round((w * scale) / patch_multiple)) * patch_multiple)
        th = max(patch_multiple, int(round((h * scale) / patch_multiple)) * patch_multiple)
        # Snap down if rounding pushed image above its allocated pixel budget.
        while tw * th > target_px and max(tw, th) > patch_multiple:
            if tw >= th and tw > patch_multiple:
                tw -= patch_multiple
            elif th > patch_multiple:
                th -= patch_multiple
            else:
                break
        out.append((tw, th))
    return out


def resize_images_dynamic(
    images: list[Any],
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    per_image_max_pixels: int = 1_003_520,
    patch_multiple: int = DEFAULT_QWEN3_VL_FACTOR,
    weights: list[float] | None = None,
) -> list[Any]:
    """Resize PIL images using allocate_dynamic_image_sizes() (same contract for train & inference)."""
    targets = allocate_dynamic_image_sizes(
        [im.size for im in images],
        total_pixel_budget=total_pixel_budget,
        per_image_min_pixels=per_image_min_pixels,
        per_image_max_pixels=per_image_max_pixels,
        patch_multiple=patch_multiple,
        weights=weights,
    )
    return [im if im.size == (tw, th) else im.resize((tw, th)) for im, (tw, th) in zip(images, targets, strict=True)]


def preprocess_qa_images(
    images: list[Any],
    *,
    dynamic_resolution: bool = True,
    max_image_side: int = 768,
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    per_image_max_pixels: int = 1_003_520,
    patch_multiple: int = DEFAULT_QWEN3_VL_FACTOR,
    weights: list[float] | None = None,
) -> list[Any]:
    """Single canonical preprocessing entrypoint for Qwen3-VL training, eval, and serving."""
    if not images:
        raise ValueError("images must be non-empty")
    if dynamic_resolution:
        return resize_images_dynamic(
            images,
            total_pixel_budget=total_pixel_budget,
            per_image_min_pixels=per_image_min_pixels,
            per_image_max_pixels=per_image_max_pixels,
            patch_multiple=patch_multiple,
            weights=weights,
        )
    return [resize_image_max_side(im, max_side=max_image_side) for im in images]
