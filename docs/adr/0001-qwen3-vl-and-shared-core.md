# ADR-0001: Qwen/Qwen3-VL-8B-Instruct and Shared AI Core Architecture

- **Status:** Accepted (19/12/2026)
- **Context:** Earlier drafts used an external paid QA API (Gemini) and duplicated inference/metric code inside standalone Kaggle kernels.
- **Decision:**
  1. Standardize on `Qwen/Qwen3-VL-8B-Instruct` (HF Transformers, BitsAndBytes 4-bit NF4, FP16 compute, `sdpa` on NVIDIA T4) as the sole multimodal QA base model, with optional verified QLoRA adapter adaptation.
  2. Standardize on `google/siglip2-so400m-patch14-384` (`padding="max_length"`, `max_length=64`, `lowercase=True`, 4-frame mean pooling for video) as the locked retrieval encoder based on verified G3 dev ablations (`R@1`: `0.0472 -> 0.3790` on OpenViIC dev; `0.0511 -> 0.5149` on MSVD-Vi dev).
  3. Consolidate configuration, release locks, grounding validation, retrieval, QA, training checkpoints, and evaluation metrics inside `src/vietmedia/` and distribute reproducibly via `scripts/package_core.py`.
- **Consequences:** Single source of truth across local tests, Kaggle runs, and future Docker workers; strict separation between citation-reference validity and semantic claim support; zero silent fallback from required LoRA adapters.
