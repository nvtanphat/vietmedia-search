"""Canonical Qwen/Qwen3-VL-8B-Instruct adapter consuming unified QAConfig (4-bit NF4, FP16 on T4)."""

from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from typing import Any

from src.vietmedia.config import QAConfig
from src.vietmedia.grounding import EvidenceItem

from .contracts import (
    QAResponse,
    build_grounded_qa_prompt,
    parse_structured_qa_output,
    wrap_direct_answer_as_grounded_response,
)
from .generation import estimate_tokens, extract_trimmed_and_logprob, prepare_chat_inputs
from .preprocessing import VisionGridSpec, resolve_vision_grid_spec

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
        """Load 4-bit NF4 base model and attach verified LoRA adapter when mode='qlora'."""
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
        device_map: Any = {"": 0} if (torch.cuda.is_available() and torch.cuda.device_count() == 1) else "auto"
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

    def estimate_request_tokens(
        self,
        prompt: str,
        images: list[Any],
        *,
        total_pixel_budget: int | None = None,
        allocation_weights: list[float] | None = None,
    ) -> dict[str, Any]:
        """Compute exact processor/tokenizer token counts for scheduler cost estimation."""
        return estimate_tokens(
            self.processor,
            self.config,
            self.grid_spec,
            prompt,
            images,
            total_pixel_budget=total_pixel_budget,
            allocation_weights=allocation_weights,
        )

    def _build_gen_kwargs(
        self,
        inputs: dict[str, Any],
        max_new_tokens: int | None,
        cancel_event: threading.Event | None,
        return_logprobs: bool,
    ) -> dict[str, Any]:
        do_sample = self.config.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": int(max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens),
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(self.config.temperature)
        if cancel_event is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            ev = cancel_event

            class _EventStop(StoppingCriteria):
                def __call__(self, _input_ids: Any, _scores: Any, **_kwargs: Any) -> bool:
                    return ev.is_set()

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_EventStop()])
        if return_logprobs:
            gen_kwargs.update({"return_dict_in_generate": True, "output_scores": True})
        return gen_kwargs

    def _decode_with_stats(
        self,
        dev_inputs: dict[str, Any],
        gen_out: Any,
        in_tok: int,
        vis_tok: int,
        tot_px: int,
        return_logprobs: bool,
        t0: float,
        functional_mod: Any,
    ) -> tuple[str, float, dict[str, Any]]:
        trimmed, mean_logprob = extract_trimmed_and_logprob(
            dev_inputs["input_ids"], gen_out, return_logprobs=return_logprobs, functional_mod=functional_mod
        )
        raw_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        stats = {
            "input_tokens": in_tok,
            "visual_tokens": vis_tok,
            "output_tokens": int(len(trimmed[0])) if trimmed else 0,
            "total_pixels": tot_px,
            "spatial_factor": self.grid_spec.spatial_factor,
            "mean_logprob": mean_logprob,
        }
        return raw_text, (time.perf_counter() - t0) * 1000.0, stats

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

        t0 = time.perf_counter()
        inputs, _pimgs, in_tok, vis_tok, tot_px = prepare_chat_inputs(
            self.processor,
            self.config,
            self.grid_spec,
            prompt,
            images,
            total_pixel_budget=total_pixel_budget,
            allocation_weights=allocation_weights,
        )
        dev_inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        ctx = (
            self.model.disable_adapter()
            if (not use_adapter and hasattr(self.model, "disable_adapter"))
            else contextlib.nullcontext()
        )
        gen_kwargs = self._build_gen_kwargs(dev_inputs, max_new_tokens, cancel_event, return_logprobs)
        with torch.inference_mode(), ctx:
            gen_out = self.model.generate(**gen_kwargs)
        return self._decode_with_stats(dev_inputs, gen_out, in_tok, vis_tok, tot_px, return_logprobs, t0, F)

    def _resolve_qa_prompt(self, question_vi: str, evidence: list[EvidenceItem]) -> tuple[bool, str]:
        use_option_c = self.config.response_strategy == "option_c_direct_wrapper"
        if use_option_c:
            return True, f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question_vi}"
        return False, build_grounded_qa_prompt(question_vi, evidence, prompt_version=self.config.prompt_version)

    def _build_qa_response(
        self,
        use_option_c: bool,
        raw_text: str,
        evidence: list[EvidenceItem],
        qa_mode: str,
        latency_ms: float,
        annotated_relevant_sources: set[str] | None,
        question_vi: str,
        use_selective_citations: bool,
    ) -> QAResponse:
        if use_option_c:
            return wrap_direct_answer_as_grounded_response(
                raw_text,
                evidence,
                qa_mode=qa_mode,
                latency_ms=latency_ms,
                annotated_relevant_sources=annotated_relevant_sources,
                question_vi=question_vi,
                use_selective_citations=use_selective_citations,
            )
        return parse_structured_qa_output(
            raw_text,
            evidence,
            qa_mode=qa_mode,
            latency_ms=latency_ms,
            annotated_relevant_sources=annotated_relevant_sources,
        )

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
        *,
        allocation_weights: list[float] | None = None,
        use_selective_citations: bool = False,
    ) -> QAResponse:
        """Answer a grounded Vietnamese QA request using configured prompt and parser strategy."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before answer()")
        if not images or not evidence:
            return wrap_direct_answer_as_grounded_response("", evidence, qa_mode, 0.0, annotated_relevant_sources)
        use_c, prompt = self._resolve_qa_prompt(question_vi, evidence)
        raw, ms, stats = self.generate_text(
            prompt=prompt,
            images=images,
            use_adapter=True,
            cancel_event=cancel_event,
            total_pixel_budget=total_pixel_budget,
            allocation_weights=allocation_weights,
            return_logprobs=return_logprobs,
        )
        resp = self._build_qa_response(
            use_c, raw, evidence, qa_mode, ms, annotated_relevant_sources, question_vi, use_selective_citations
        )
        resp.mean_logprob = stats.get("mean_logprob")
        return resp
