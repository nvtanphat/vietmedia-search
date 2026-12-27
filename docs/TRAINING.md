# Training & Locked Checkpoints

All production checkpoints are locked inside [configs/releases/release_lock.json](../configs/releases/release_lock.json). Production inference and opt-in retrieval/QA extensions perform **zero additional fine-tuning** on top of these verified weights.

## Locked Checkpoints

| Role | Base Model & Revision | Adapter | SHA-256 | Training Scope |
|---|---|---|---|---|
| **Retrieval (default)** | `google/siglip2-so400m-patch14-384` @ `e8e487298228002f3d8a82e0cd5c8ea9c567f57f` | `R2_dual_lora` | `ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386` | Dual-tower LoRA on `MSVD-Vi` clips |
| **Visual QA (default)** | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | `FullCorpus_final` | `7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8` | 4-bit NF4 QLoRA, language-only LoRA (`r=16, alpha=32`), `16,119` QA |
| **Visual QA (rollback)** | `Qwen/Qwen3-VL-8B-Instruct` | `ExpA_final` | `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834` | `4,800` balanced QA (multi-image rollback artifact) |
| **Retrieval (unpromoted candidate)** | `SigLIP-2` @ `e8e48729...` | `R2+InfoE2` text-LoRA | `88334f528d63a55069abb0e3ac2e256c4b712cb7c307ea6729dd18a582b11ee7` | Frozen vision tower + text-tower LoRA (`r=16`); unpromoted |
| **Reranker (pretrained, opt-in)** | `Qwen/Qwen3-VL-Reranker-2B` @ `4bd860ac4f15ad1897a214615cccc700f8f71818` | None (inference-only) | Apache-2.0 | Replaces removed `Qwen3-Reranker-0.6B` |
| **Retrieval (unified candidate)** | `SigLIP-2` @ `e8e48729...` | `FULL_J2_warm_dual_cont_150` | `f376a3bc01cd14704a50e7c1083d3dc0652da536554d62e03ad2a08b81c71e3d` | Warm-start Dual-LoRA joint `OpenViIC` + `MSVD-Vi` (`step450`, `32 MB`) |
| **Visual QA (unified candidate)** | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd0...` | `Balanced_warm_pilot` | `652d6d5ba469f67301b03c4894639310bf20a189058a9993a25738bface9cc4b` | 4-bit NF4 QLoRA warm-start from `FullCorpus_final`, `800` balanced `50/50` rows |

> `release_lock.json` retains `patch_multiple=28` as historical provenance. Active inference uses Qwen3-VL's true spatial merge factor `32` (`patch_size=16 × spatial_merge_size=2`) enforced via [runtime_policy.json](../configs/releases/runtime_policy.json) and [runtime_policy_unified_candidate.json](../configs/releases/runtime_policy_unified_candidate.json).

## Offline Training Pipelines (`offline/training/`)

- **Video/Image Retrieval (`msvd_runner.py`, `retrieval_losses.py`, `engine.py`):** Dual-tower LoRA training over `MSVD-Vi` clips using symmetric contrastive losses with full checkpoint resume (`checkpoint.py`: model, optimizer, scheduler, RNG, and sampler cursor).
- **Joint `OpenViIC + MSVD-Vi` Dual-LoRA (`offline/training/joint/`, `offline/kaggle/kernels/training/joint_siglip2.py`):** Compares `warm_text`, `warm_dual`, and `fresh_dual` modes starting from pretrained or `R2_dual_lora`, with explicit corrupt-image filtering (`verify_readable=True`, skipped `00000007169.jpg` in train) and logged truncated-JPEG tolerance in test (`00000000768.jpg`, `00000001010.jpg`, `00000005095.jpg`). Winning run `FULL_J2_warm_dual_cont_150` (`step450`, backup `step300` `ad16bad7...`) lifted `UIT-OpenViIC` frozen test `R@1` from `0.3944 → 0.5450` (`+15.06 pp`) while keeping `MSVD-Vi` non-regressing (`4f: 0.6789`, `8f: 0.6949`).
- **Infographic Text-LoRA (`offline/training/infographic_*`):** Frozen vision tower + text-tower LoRA with multi-positive sigmoid loss, `MSVD-Vi` replay, and cached semantic/lexical hard-negative mining (run `c1c5f4bf95824476`, parity audit `efbf4f5d957c4687`). Remains unpromoted (superseded by joint Dual-LoRA candidate).
- **Visual QA QLoRA (`qlora.py`, `qlora_model.py`, `qlora_ckpt.py`, `qlora_config.py`):** 4-bit NF4 quantization, double quant, `float16` compute, PyTorch `sdpa` (no BF16 or FlashAttention 2 required on Tesla T4), language-only LoRA targeting linear layers. `Balanced_warm_pilot` trained `800` balanced `50/50` single/multi rows (`lr=2e-5`, `grad_accum=8`, `balanced_2400.jsonl`) from `FullCorpus_final`, lifting `dev_60` `0.6920 → 0.7105` and `frozen_50` Oracle `0.7537 → 0.7932` (`Multi: 0.6055 → 0.7018`).

## Reproducibility & Integrity Rules

- Every remote GPU training or evaluation job runs through `offline/kaggle/cli.py` (or approved Colab CLI scripts when Kaggle slots are saturated; final optimization suite totaled **`11.17 CU`** on Colab Pro T4), writing SHA-256 `manifest.json` outputs under git-ignored `runs/`.
- Unified candidate weights are pinned in [configs/releases/release_lock_unified_candidate.json](../configs/releases/release_lock_unified_candidate.json); historical locks remain immutable.
- Checkpoint files (`*.safetensors`, `releases/`) are never committed to Git.
- Verify adapter SHA-256 integrity on runtime startup (`VMS_AI_VERIFY_ADAPTER_FILES=true`); mismatches abort startup rather than falling back silently.
