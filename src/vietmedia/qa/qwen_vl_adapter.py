"""Reusable Qwen/Qwen3-VL-8B-Instruct adapter (4-bit NF4, FP16 on NVIDIA T4)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .contracts import (
    EvidenceItem,
    QAResponse,
    build_grounded_qa_prompt,
    parse_structured_qa_output,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"


@dataclass(frozen=True)
class QwenVLConfig:
    model_id: str = DEFAULT_MODEL_ID
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True
    attn_implementation: str = "sdpa"
    max_new_tokens: int = 256
    temperature: float = 0.0
    max_image_side: int = 768


class Qwen3VLAdapter:
    """Lazy-loaded Transformers adapter compatible with Kaggle NVIDIA T4 (no BF16/FA2)."""

    def __init__(self, config: QwenVLConfig | None = None) -> None:
        self.config = config or QwenVLConfig()
        self.model: Any = None
        self.processor: Any = None
        self.load_time_s: float = 0.0

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        compute_dtype = getattr(torch, self.config.bnb_4bit_compute_dtype, torch.float16)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.config.load_in_4bit,
            bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
        )
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.config.model_id,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            attn_implementation=self.config.attn_implementation,
            device_map="auto",
        )
        self.model.eval()
        self.load_time_s = time.perf_counter() - t0

    def answer(
        self,
        question_vi: str,
        images: list[Any],
        evidence: list[EvidenceItem],
    ) -> QAResponse:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before answer()")
        import torch

        prompt = build_grounded_qa_prompt(question_vi, evidence)
        content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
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
        return parse_structured_qa_output(raw_text, evidence, latency_ms=latency_ms)
