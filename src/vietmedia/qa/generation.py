"""Chat-input preparation, token estimation, and logprob helpers for Qwen3-VL inference."""

from __future__ import annotations

import logging
from typing import Any

from src.vietmedia.config import QAConfig

from .preprocessing import VisionGridSpec, compute_visual_tokens_from_grid, preprocess_qa_images

logger = logging.getLogger(__name__)


def _preprocess_for_grid(
    config: QAConfig,
    grid_spec: VisionGridSpec,
    images: list[Any],
    total_pixel_budget: int | None,
    allocation_weights: list[float] | None,
) -> list[Any]:
    if not images:
        return []
    budget = total_pixel_budget if total_pixel_budget is not None else config.total_pixel_budget
    processed: list[Any] = preprocess_qa_images(
        images,
        dynamic_resolution=config.dynamic_resolution,
        max_image_side=config.max_image_side,
        total_pixel_budget=budget,
        per_image_min_pixels=config.per_image_min_pixels,
        per_image_max_pixels=config.per_image_max_pixels,
        patch_multiple=grid_spec.spatial_factor,
        weights=allocation_weights,
    )
    return processed


def _build_user_content(
    prompt: str, processed_images: list[Any], image_labels: list[str] | None = None
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for idx, img in enumerate(processed_images):
        if image_labels and idx < len(image_labels) and image_labels[idx]:
            content.append({"type": "text", "text": image_labels[idx]})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": prompt})
    return content


def prepare_chat_inputs(
    processor: Any,
    config: QAConfig,
    grid_spec: VisionGridSpec,
    prompt: str,
    images: list[Any],
    *,
    total_pixel_budget: int | None = None,
    allocation_weights: list[float] | None = None,
    image_labels: list[str] | None = None,
) -> tuple[dict[str, Any], list[Any], int, int, int]:
    """Preprocess images on true grid factor (or text-only for audio QA) and tokenize on CPU."""
    processed_images = _preprocess_for_grid(config, grid_spec, images, total_pixel_budget, allocation_weights)
    content = _build_user_content(prompt, processed_images, image_labels=image_labels)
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


def _exact_processor_token_count(
    processor: Any,
    config: QAConfig,
    grid_spec: VisionGridSpec,
    prompt: str,
    images: list[Any],
    total_pixel_budget: int | None,
    allocation_weights: list[float] | None,
) -> dict[str, Any]:
    _inp, _pimgs, in_tok, vis_tok, tot_px = prepare_chat_inputs(
        processor,
        config,
        grid_spec,
        prompt,
        images,
        total_pixel_budget=total_pixel_budget,
        allocation_weights=allocation_weights,
    )
    return {
        "exact": True,
        "input_tokens": in_tok,
        "visual_tokens": vis_tok,
        "text_tokens": max(0, in_tok - vis_tok),
        "total_pixels": tot_px,
        "spatial_factor": grid_spec.spatial_factor,
    }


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
    if processor is not None and images:
        try:
            return _exact_processor_token_count(
                processor, config, grid_spec, prompt, images, total_pixel_budget, allocation_weights
            )
        except Exception as exc:
            logger.warning("processor token estimation failed, using fallback: %s", exc)
    processed = _preprocess_for_grid(config, grid_spec, images, total_pixel_budget, allocation_weights)
    est_vis = sum(grid_spec.estimate_tokens(im.size[0], im.size[1]) for im in processed)
    tot_px = sum(im.size[0] * im.size[1] for im in processed)
    est_txt = max(1, len(prompt.split()) * 2)
    return {
        "exact": False,
        "input_tokens": est_vis + est_txt,
        "visual_tokens": est_vis,
        "text_tokens": est_txt,
        "total_pixels": tot_px,
        "spatial_factor": grid_spec.spatial_factor,
    }


def build_image_labels(images: list[Any], evidence: list[Any]) -> list[str] | None:
    """Emit timestamp or region labels aligned strictly to visual items in mixed-modality evidence."""
    visual_ev = [e for e in evidence if getattr(e, "media_type", "") != "audio_chunk"]
    if not images or len(images) != len(visual_ev):
        return None
    labels: list[str] = []
    has_meta = False
    for item in visual_ev:
        if item.timestamp_ms is not None:
            has_meta = True
            labels.append(f"[{item.evidence_id} @ {item.timestamp_ms / 1000.0:.1f}s]")
        elif item.media_type == "image_region" and item.bbox is not None:
            has_meta = True
            labels.append(f"[{item.evidence_id} region]")
        else:
            labels.append(f"[{item.evidence_id}]")
    return labels if has_meta else None


def has_text_proxy_evidence(evidence: list[Any]) -> bool:
    """Return True if any evidence item carries OCR, ASR, or acoustic event text."""
    return any(bool((e.ocr_text or "").strip() or (e.asr_text or "").strip() or e.audio_events) for e in evidence)


def build_qa_prompt_for_config(
    config: QAConfig,
    question_vi: str,
    evidence: list[Any],
    *,
    include_evidence_context: bool,
    has_images: bool,
    max_ocr_chars: int,
    max_asr_chars: int,
) -> tuple[bool, str]:
    """Resolve locked Option-C or structured JSON QA prompt for Qwen3VLAdapter."""
    from .contracts import build_direct_multimodal_prompt, build_grounded_qa_prompt

    if config.response_strategy != "option_c_direct_wrapper":
        return False, build_grounded_qa_prompt(question_vi, evidence, prompt_version=config.prompt_version)
    prompt = build_direct_multimodal_prompt(
        question_vi,
        evidence,
        include_evidence_context=include_evidence_context,
        has_images=has_images,
        max_ocr_chars=max_ocr_chars,
        max_asr_chars=max_asr_chars,
    )
    return True, prompt


def finalize_qa_response(
    use_option_c: bool,
    raw_text: str,
    evidence: list[Any],
    qa_mode: str,
    latency_ms: float,
    annotated_relevant_sources: set[str] | None,
    question_vi: str,
    use_selective_citations: bool,
    allow_visual_fallback: bool,
) -> Any:
    """Parse structured JSON or wrap direct answer into QAResponse."""
    from .contracts import parse_structured_qa_output, wrap_direct_answer_as_grounded_response

    if use_option_c:
        return wrap_direct_answer_as_grounded_response(
            raw_text,
            evidence,
            qa_mode=qa_mode,
            latency_ms=latency_ms,
            annotated_relevant_sources=annotated_relevant_sources,
            question_vi=question_vi,
            use_selective_citations=use_selective_citations,
            allow_visual_fallback=allow_visual_fallback,
        )
    return parse_structured_qa_output(
        raw_text,
        evidence,
        qa_mode=qa_mode,
        latency_ms=latency_ms,
        annotated_relevant_sources=annotated_relevant_sources,
    )


def _generate_with_prompt(
    adapter: Any, prompt: str, images: list[Any], evidence: list[Any], opts: dict[str, Any]
) -> tuple[str, float, dict[str, Any]]:
    raw, ms, stats = adapter.generate_text(
        prompt=prompt,
        images=images,
        use_adapter=True,
        cancel_event=opts.get("cancel_event"),
        total_pixel_budget=opts.get("total_pixel_budget"),
        allocation_weights=opts.get("allocation_weights"),
        image_labels=build_image_labels(images, evidence),
        return_logprobs=bool(opts.get("return_logprobs", False)),
    )
    return str(raw), float(ms), dict(stats)


def execute_adapter_answer(
    adapter: Any, question_vi: str, images: list[Any], evidence: list[Any], qa_mode: str, opts: dict[str, Any]
) -> Any:
    """Resolve prompt, run Qwen3-VL generation, and assemble grounded QAResponse."""
    inc_ctx = bool(opts.get("include_evidence_context", False))
    use_c, prompt = build_qa_prompt_for_config(
        adapter.config,
        question_vi,
        evidence,
        include_evidence_context=inc_ctx or (not images),
        has_images=bool(images),
        max_ocr_chars=int(opts.get("max_ocr_chars", 600)),
        max_asr_chars=int(opts.get("max_asr_chars", 600)),
    )
    raw, ms, stats = _generate_with_prompt(adapter, prompt, images, evidence, opts)
    resp = finalize_qa_response(
        use_c,
        raw,
        evidence,
        qa_mode,
        ms,
        opts.get("annotated_relevant_sources"),
        question_vi,
        bool(opts.get("use_selective_citations", False)),
        bool(opts.get("allow_visual_fallback", False)),
    )
    resp.mean_logprob = stats.get("mean_logprob")
    return resp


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
