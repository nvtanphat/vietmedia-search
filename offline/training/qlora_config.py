"""Reusable QLoRA SFT utilities for Qwen/Qwen3-VL-8B-Instruct on T4 GPUs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class QLoRAConfig:
    base_model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.03
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    epochs: int = 1
    max_image_side: int = 768
    max_new_tokens_eval: int = 256
    extra_notes: list[str] = field(default_factory=list)


def mask_prompt_labels(full_ids: list[int], prompt_len: int) -> list[int]:
    """Return labels with prompt tokens masked to -100 (assistant-answer-only loss)."""
    if prompt_len < 0 or prompt_len > len(full_ids):
        raise ValueError(f"Invalid prompt_len={prompt_len} for sequence len={len(full_ids)}")
    return [-100] * prompt_len + list(full_ids[prompt_len:])


def is_vision_parameter(param_name: str) -> bool:
    """Detect vision-tower / visual-merger parameters to keep frozen under language-only LoRA."""
    lower = param_name.lower()
    return (
        ("visual." in lower) or (".visual" in lower) or ("vision_tower" in lower) or ("multi_modal_projector" in lower)
    )
