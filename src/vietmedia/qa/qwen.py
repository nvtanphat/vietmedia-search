"""Canonical Qwen/Qwen3-VL-8B-Instruct adapter consuming unified QAConfig (4-bit NF4, FP16 on T4).

Zero duplicate configuration class: uses src.vietmedia.config.QAConfig directly.
Supports explicit 'base' and 'qlora' modes with strict SHA-256 verification
and zero silent fallback from a required LoRA adapter to the base model.
"""
from __future__ import annotations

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
from .preprocessing import preprocess_qa_images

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
        self.processor = AutoProcessor.from_pretrained(
            self.config.model_id, revision=self.config.processor_revision
        )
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
            from peft import PeftModel  # type: ignore[import-not-found]

            self.model = PeftModel.from_pretrained(base_model, str(adapter_path.parent))
            self.loaded_adapter_sha256 = self.config.adapter.sha256 if self.config.adapter else None
        else:
            self.model = base_model
        self.model.eval()
        self.load_time_s = time.perf_counter() - t0

    def unload(self) -> None:
        """Explicitly release model references to free GPU memory."""
        self.model = None
        self.processor = None
        self.loaded_adapter_sha256 = None

    def answer(
        self,
        question_vi: str,
        images: list[Any],
        evidence: list[EvidenceItem],
        qa_mode: str = "QA-S",
        annotated_relevant_sources: set[str] | None = None,
    ) -> QAResponse:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before answer()")
        import torch

        processed_images = preprocess_qa_images(
            images,
            dynamic_resolution=self.config.dynamic_resolution,
            max_image_side=self.config.max_image_side,
            total_pixel_budget=self.config.total_pixel_budget,
            per_image_min_pixels=self.config.per_image_min_pixels,
            per_image_max_pixels=self.config.per_image_max_pixels,
            patch_multiple=self.config.patch_multiple,
        )
        use_option_c = self.config.response_strategy == "option_c_direct_wrapper"
        if use_option_c:
            prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question_vi}"
        else:
            prompt = build_grounded_qa_prompt(question_vi, evidence, prompt_version=self.config.prompt_version)
        content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in processed_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0.0,
            )
        trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated)]
        raw_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if use_option_c:
            return wrap_direct_answer_as_grounded_response(
                raw_text,
                evidence,
                qa_mode=qa_mode,
                latency_ms=latency_ms,
                annotated_relevant_sources=annotated_relevant_sources,
            )
        return parse_structured_qa_output(
            raw_text,
            evidence,
            latency_ms=latency_ms,
            qa_mode=qa_mode,
            annotated_relevant_sources=annotated_relevant_sources,
        )
