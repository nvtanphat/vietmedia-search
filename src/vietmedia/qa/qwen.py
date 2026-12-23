"""Canonical Qwen/Qwen3-VL-8B-Instruct adapter consuming unified QAConfig (4-bit NF4, FP16 on T4).

Zero duplicate configuration class: uses src.vietmedia.config.QAConfig directly.
Supports explicit 'base' and 'qlora' modes with strict SHA-256 verification
and zero silent fallback from a required LoRA adapter to the base model.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from pathlib import Path
from typing import Any

from src.vietmedia.config import QAConfig
from src.vietmedia.grounding import EvidenceItem

logger = logging.getLogger(__name__)

from .contracts import (
    QAResponse,
    build_grounded_qa_prompt,
    parse_structured_qa_output,
    wrap_direct_answer_as_grounded_response,
)
from .preprocessing import (
    VisionGridSpec,
    compute_visual_tokens_from_grid,
    preprocess_qa_images,
    resolve_vision_grid_spec,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"


class AdapterVerificationError(RuntimeError):
    """Raised when a required LoRA adapter is missing, incompatible, or fails checksum."""


class Qwen3VLAdapter:
    """Lazy-loaded Transformers adapter compatible with Kaggle NVIDIA T4 (no BF16/FA2)."""

    def __init__(self, config: QAConfig | None = None) -> None:
        self.config = config or QAConfig()
        self.model: Any = None
        self.processor: Any = None
        self.load_time_s: float = 0.0
        self.loaded_adapter_sha256: str | None = None
        self.adapter_active: bool = False
        self.grid_spec: VisionGridSpec = VisionGridSpec()

    def _validate_adapter_if_required(self, base_dir: Path | None = None) -> Path | None:
        if self.config.mode == "base":
            return None
        if self.config.mode != "qlora":
            raise AdapterVerificationError(f"Unsupported QA mode: {self.config.mode!r}")
        if self.config.adapter is None:
            raise AdapterVerificationError("mode='qlora' requires an explicit LoRAAdapterSpec (no fallback to base)")
        if self.config.adapter.base_model_id != self.config.model_id:
            raise AdapterVerificationError(
                f"Adapter base_model_id={self.config.adapter.base_model_id!r} != {self.config.model_id!r}"
            )
        try:
            return self.config.adapter.verify_on_disk(base_dir)
        except (FileNotFoundError, ValueError) as exc:
            raise AdapterVerificationError(str(exc)) from exc

    def load(self, base_dir: Path | None = None) -> None:
        self.config.validate(verify_adapter_files=False)
        adapter_path = self._validate_adapter_if_required(base_dir)

        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        compute_dtype = getattr(torch, self.config.bnb_4bit_compute_dtype, torch.float16)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
        )
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(self.config.model_id, revision=self.config.processor_revision)
        # Respect single-GPU placement when CUDA_VISIBLE_DEVICES restricts visibility to one GPU.
        # On 1x T4, device_map={"": 0} avoids accidental CPU offloading inside Transformers/accelerate.
        if torch.cuda.is_available() and torch.cuda.device_count() == 1:
            device_map: Any = {"": 0}
        else:
            device_map = "auto"
        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.config.model_id,
            revision=self.config.model_revision,
            quantization_config=bnb_config,
            dtype=compute_dtype,
            attn_implementation=self.config.attn_implementation,
            device_map=device_map,
        )
        if adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base_model, str(adapter_path.parent))
            if not getattr(self.model, "peft_config", None):
                raise AdapterVerificationError(f"PEFT adapter failed to attach from {adapter_path.parent}")
            self.loaded_adapter_sha256 = self.config.adapter.sha256 if self.config.adapter else None
            self.adapter_active = True
        else:
            self.model = base_model
            self.adapter_active = False
        self.model.eval()
        self.grid_spec = resolve_vision_grid_spec(self.processor, getattr(self.model, "config", None))
        self.load_time_s = time.perf_counter() - t0

    def unload(self) -> None:
        """Explicitly release model references to free GPU memory."""
        self.model = None
        self.processor = None
        self.loaded_adapter_sha256 = None
        self.adapter_active = False

    def _prepare_chat_inputs(
        self,
        prompt: str,
        images: list[Any],
        *,
        total_pixel_budget: int | None = None,
        allocation_weights: list[float] | None = None,
    ) -> tuple[dict[str, Any], list[Any], int, int, int]:
        """Preprocess images on true grid factor and run processor tokenization on CPU."""
        budget = total_pixel_budget if total_pixel_budget is not None else self.config.total_pixel_budget
        grid_factor = self.grid_spec.spatial_factor
        processed_images = (
            preprocess_qa_images(
                images,
                dynamic_resolution=self.config.dynamic_resolution,
                max_image_side=self.config.max_image_side,
                total_pixel_budget=budget,
                per_image_min_pixels=self.config.per_image_min_pixels,
                per_image_max_pixels=self.config.per_image_max_pixels,
                patch_multiple=grid_factor,
                weights=allocation_weights,
            )
            if images
            else []
        )
        content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in processed_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_tokens = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else 0
        visual_tokens = compute_visual_tokens_from_grid(
            inputs.get("image_grid_thw"),
            spatial_merge_size=self.grid_spec.spatial_merge_size,
        )
        total_pixels = sum(im.size[0] * im.size[1] for im in processed_images)
        return inputs, processed_images, input_tokens, visual_tokens, total_pixels

    def estimate_request_tokens(
        self,
        prompt: str,
        images: list[Any],
        *,
        total_pixel_budget: int | None = None,
        allocation_weights: list[float] | None = None,
    ) -> dict[str, Any]:
        """Compute exact processor/tokenizer token counts for scheduler cost estimation."""
        budget = total_pixel_budget if total_pixel_budget is not None else self.config.total_pixel_budget
        grid_factor = self.grid_spec.spatial_factor
        if self.processor is not None and images:
            try:
                _inp, _pimgs, input_tokens, visual_tokens, total_pixels = self._prepare_chat_inputs(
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
        # Pre-load fallback strictly before processor is initialized; flagged exact=False.
        est_vis = 0
        tot_px = 0
        if images:
            processed_images = preprocess_qa_images(
                images,
                dynamic_resolution=self.config.dynamic_resolution,
                max_image_side=self.config.max_image_side,
                total_pixel_budget=budget,
                per_image_min_pixels=self.config.per_image_min_pixels,
                per_image_max_pixels=self.config.per_image_max_pixels,
                patch_multiple=grid_factor,
                weights=allocation_weights,
            )
            for im in processed_images:
                est_vis += self.grid_spec.estimate_tokens(im.size[0], im.size[1])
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

    def generate_text(
        self,
        *,
        prompt: str,
        images: list[Any],
        max_new_tokens: int | None = None,
        use_adapter: bool = True,
        cancel_event: threading.Event | None = None,
        total_pixel_budget: int | None = None,
        allocation_weights: list[float] | None = None,
        return_logprobs: bool = False,
    ) -> tuple[str, float, dict[str, Any]]:
        """Run single-loaded Qwen3-VL generation with dynamic grid alignment, cancel, and optional logprob."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before generate_text()")
        import torch
        import torch.nn.functional as F
        from transformers import StoppingCriteria, StoppingCriteriaList

        grid_factor = self.grid_spec.spatial_factor
        t0 = time.perf_counter()
        inputs, _processed_images, input_tokens, visual_tokens, total_pixels = self._prepare_chat_inputs(
            prompt,
            images,
            total_pixel_budget=total_pixel_budget,
            allocation_weights=allocation_weights,
        )
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        stop_list = None
        if cancel_event is not None:
            _ev = cancel_event

            class _EventStop(StoppingCriteria):
                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                    return _ev.is_set()

            stop_list = StoppingCriteriaList([_EventStop()])

        ctx = (
            self.model.disable_adapter()
            if (not use_adapter and hasattr(self.model, "disable_adapter"))
            else contextlib.nullcontext()
        )
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": int(max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens),
            "do_sample": self.config.temperature > 0.0,
        }
        if stop_list is not None:
            gen_kwargs["stopping_criteria"] = stop_list
        if return_logprobs:
            gen_kwargs["return_dict_in_generate"] = True
            gen_kwargs["output_scores"] = True

        with torch.inference_mode(), ctx:
            gen_out = self.model.generate(**gen_kwargs)

        mean_logprob: float | None = None
        if return_logprobs:
            sequences = gen_out.sequences
            scores = list(gen_out.scores or ())
            trimmed = [out[len(inp) :] for inp, out in zip(inputs["input_ids"], sequences, strict=True)]
            if scores and trimmed and len(trimmed[0]) > 0:
                tok_lps: list[float] = []
                for step_logits, tok_id in zip(scores, trimmed[0].tolist(), strict=False):
                    lp = F.log_softmax(step_logits[0].float(), dim=-1)[tok_id].item()
                    tok_lps.append(float(lp))
                if tok_lps:
                    mean_logprob = round(sum(tok_lps) / len(tok_lps), 6)
        else:
            trimmed = [out[len(inp) :] for inp, out in zip(inputs["input_ids"], gen_out, strict=True)]

        output_tokens = int(len(trimmed[0])) if trimmed else 0
        raw_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        token_stats: dict[str, Any] = {
            "input_tokens": input_tokens,
            "visual_tokens": visual_tokens,
            "output_tokens": output_tokens,
            "total_pixels": total_pixels,
            "spatial_factor": grid_factor,
            "mean_logprob": mean_logprob,
        }
        return raw_text, latency_ms, token_stats

    def answer(
        self,
        question_vi: str,
        images: list[Any],
        evidence: list[EvidenceItem],
        qa_mode: str = "QA-S",
        annotated_relevant_sources: set[str] | None = None,
        cancel_event: threading.Event | None = None,
        total_pixel_budget: int | None = None,
        return_logprobs: bool = False,
    ) -> QAResponse:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before answer()")
        if not images or not evidence:
            return wrap_direct_answer_as_grounded_response(
                "",
                evidence,
                qa_mode=qa_mode,
                latency_ms=0.0,
                annotated_relevant_sources=annotated_relevant_sources,
            )
        use_option_c = self.config.response_strategy == "option_c_direct_wrapper"
        if use_option_c:
            prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question_vi}"
        else:
            prompt = build_grounded_qa_prompt(question_vi, evidence, prompt_version=self.config.prompt_version)
        raw_text, latency_ms, tstats = self.generate_text(
            prompt=prompt,
            images=images,
            use_adapter=True,
            cancel_event=cancel_event,
            total_pixel_budget=total_pixel_budget,
            return_logprobs=return_logprobs,
        )
        if use_option_c:
            resp = wrap_direct_answer_as_grounded_response(
                raw_text,
                evidence,
                qa_mode=qa_mode,
                latency_ms=latency_ms,
                annotated_relevant_sources=annotated_relevant_sources,
            )
        else:
            resp = parse_structured_qa_output(
                raw_text,
                evidence,
                latency_ms=latency_ms,
                qa_mode=qa_mode,
                annotated_relevant_sources=annotated_relevant_sources,
            )
        resp.mean_logprob = tstats.get("mean_logprob")
        return resp
