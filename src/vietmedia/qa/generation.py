"""Chat-input preparation, token estimation, and logprob helpers for Qwen3-VL inference."""

from __future__ import annotations

import logging
from typing import Any

from src.vietmedia.config import QAConfig

from .preprocessing import VisionGridSpec, compute_visual_tokens_from_grid, preprocess_qa_images

logger = logging.getLogger(__name__)


def prepare_chat_inputs(
    processor: Any,
    config: QAConfig,
    grid_spec: VisionGridSpec,
    prompt: str,
    images: list[Any],
    *,
    total_pixel_budget: int | None = None,
    allocation_weights: list[float] | None = None,
) -> tuple[dict[str, Any], list[Any], int, int, int]:
    """Preprocess images on true grid factor and run processor tokenization on CPU."""
    budget = total_pixel_budget if total_pixel_budget is not None else config.total_pixel_budget
    grid_factor = grid_spec.spatial_factor
    processed_images = (
        preprocess_qa_images(
            images,
            dynamic_resolution=config.dynamic_resolution,
            max_image_side=config.max_image_side,
            total_pixel_budget=budget,
            per_image_min_pixels=config.per_image_min_pixels,
            per_image_max_pixels=config.per_image_max_pixels,
            patch_multiple=grid_factor,
            weights=allocation_weights,
        )
        if images
        else []
    )
    content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in processed_images]
    content.append({"type": "text", "text": prompt})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_tokens = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else 0
    visual_tokens = compute_visual_tokens_from_grid(
        inputs.get("image_grid_thw"), spatial_merge_size=grid_spec.spatial_merge_size
    )
    total_pixels = sum(im.size[0] * im.size[1] for im in processed_images)
    return inputs, processed_images, input_tokens, visual_tokens, total_pixels


def estimate_tokens(
    processor: Any,
    config: QAConfig,
    grid_spec: VisionGridSpec,
    prompt: str,
    images: list[Any],
    *,
    total_pixel_budget: int | None = None,
    allocation_weights: list[float] | None = None,
) -> dict[str, Any]:
    """Compute exact processor/tokenizer token counts for scheduler cost estimation."""
    budget = total_pixel_budget if total_pixel_budget is not None else config.total_pixel_budget
    grid_factor = grid_spec.spatial_factor
    if processor is not None and images:
        try:
            _inp, _pimgs, input_tokens, visual_tokens, total_pixels = prepare_chat_inputs(
                processor,
                config,
                grid_spec,
                prompt,
                images,
                total_pixel_budget=budget,
                allocation_weights=allocation_weights,
            )
            return {
                "exact": True,
                "input_tokens": input_tokens,
                "visual_tokens": visual_tokens,
                "text_tokens": max(0, input_tokens - visual_tokens),
                "total_pixels": total_pixels,
                "spatial_factor": grid_factor,
            }
        except Exception as exc:
            logger.warning("processor token estimation failed, using fallback: %s", exc)
    est_vis = 0
    tot_px = 0
    if images:
        processed_images = preprocess_qa_images(
            images,
            dynamic_resolution=config.dynamic_resolution,
            max_image_side=config.max_image_side,
            total_pixel_budget=budget,
            per_image_min_pixels=config.per_image_min_pixels,
            per_image_max_pixels=config.per_image_max_pixels,
            patch_multiple=grid_factor,
            weights=allocation_weights,
        )
        for im in processed_images:
            est_vis += grid_spec.estimate_tokens(im.size[0], im.size[1])
            tot_px += im.size[0] * im.size[1]
    est_txt = max(1, len(prompt.split()) * 2)
    return {
        "exact": False,
        "input_tokens": est_vis + est_txt,
        "visual_tokens": est_vis,
        "text_tokens": est_txt,
        "total_pixels": tot_px,
        "spatial_factor": grid_factor,
    }


def extract_trimmed_and_logprob(
    input_ids: Any, gen_out: Any, *, return_logprobs: bool, functional_mod: Any
) -> tuple[list[Any], float | None]:
    """Slice newly generated token IDs and compute mean token log-probability when requested."""
    if not return_logprobs:
        return [out[len(inp) :] for inp, out in zip(input_ids, gen_out, strict=True)], None
    sequences = gen_out.sequences
    scores = list(gen_out.scores or ())
    trimmed = [out[len(inp) :] for inp, out in zip(input_ids, sequences, strict=True)]
    if not (scores and trimmed and len(trimmed[0]) > 0):
        return trimmed, None
    tok_lps = [
        float(functional_mod.log_softmax(step_logits[0].float(), dim=-1)[tok_id].item())
        for step_logits, tok_id in zip(scores, trimmed[0].tolist(), strict=False)
    ]
    return trimmed, (round(sum(tok_lps) / len(tok_lps), 6) if tok_lps else None)
