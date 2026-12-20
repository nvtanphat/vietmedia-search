"""Canonical multimodal image preprocessing shared by training, evaluation, and production inference."""
from __future__ import annotations

from typing import Any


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
    patch_multiple: int = 28,
) -> list[tuple[int, int]]:
    """Allocate deterministic, aspect-ratio-preserving (width, height) targets under a shared pixel budget.

    Snaps dimensions to multiples of Qwen3-VL's spatial patch grid (28px). Preserves crisp
    infographic text for single images while keeping multi-image batches within T4 16GB VRAM.
    """
    if not image_sizes:
        raise ValueError("image_sizes must be non-empty")
    if total_pixel_budget <= 0 or patch_multiple <= 0:
        raise ValueError("total_pixel_budget and patch_multiple must be positive")
    n = len(image_sizes)
    target_per_img = min(per_image_max_pixels, max(per_image_min_pixels, total_pixel_budget // n))
    if target_per_img * n > total_pixel_budget:
        target_per_img = max(patch_multiple * patch_multiple, total_pixel_budget // n)

    out: list[tuple[int, int]] = []
    for w, h in image_sizes:
        w = max(1, int(w))
        h = max(1, int(h))
        area = w * h
        scale = 1.0 if area <= target_per_img else (target_per_img / area) ** 0.5
        tw = max(patch_multiple, int(round((w * scale) / patch_multiple)) * patch_multiple)
        th = max(patch_multiple, int(round((h * scale) / patch_multiple)) * patch_multiple)
        out.append((tw, th))
    return out


def resize_images_dynamic(
    images: list[Any],
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    per_image_max_pixels: int = 1_003_520,
    patch_multiple: int = 28,
) -> list[Any]:
    """Resize PIL images using allocate_dynamic_image_sizes() (same contract for train & inference)."""
    targets = allocate_dynamic_image_sizes(
        [im.size for im in images],
        total_pixel_budget=total_pixel_budget,
        per_image_min_pixels=per_image_min_pixels,
        per_image_max_pixels=per_image_max_pixels,
        patch_multiple=patch_multiple,
    )
    return [im if im.size == (tw, th) else im.resize((tw, th)) for im, (tw, th) in zip(images, targets)]


def preprocess_qa_images(
    images: list[Any],
    *,
    dynamic_resolution: bool = True,
    max_image_side: int = 768,
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    per_image_max_pixels: int = 1_003_520,
    patch_multiple: int = 28,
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
        )
    return [resize_image_max_side(im, max_side=max_image_side) for im in images]
