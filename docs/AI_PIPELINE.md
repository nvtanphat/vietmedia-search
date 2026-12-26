# AI Pipeline

Production inference and offline evaluation share the exact same runtime implementation under `src/vietmedia/`. Model revisions, adapter checksums, preprocessing contracts, and scheduling limits are pinned across two files:

- [configs/releases/release_lock.json](../configs/releases/release_lock.json) — immutable baseline provenance and locked checkpoints.
- [configs/releases/runtime_policy.json](../configs/releases/runtime_policy.json) — effective runtime policy (`vms-runtime-v1-dev60-locked`), loaded **fail-closed** by `load_runtime_policy()` (`src/vietmedia/config.py`). Missing files, schema mismatches, or SHA-256 mismatches raise immediately with zero silent fallback.
- [configs/evaluation_protocol.json](../configs/evaluation_protocol.json) — immutable evaluation baselines and acceptance thresholds (loaded fail-closed by `offline/evaluation/validation/common.py`).
- `apps/api/config.py:Settings` derives all serving defaults directly from `src/vietmedia/serving/runtime.py:ServingSettings`, and both `AIRuntime` and `RemoteAIRuntime` conform to `RuntimeProtocol`.

## Locked Models & Effective Contract

| Role | Base Model & Revision | Adapter / Artifact | SHA-256 | Effective Settings |
|---|---|---|---|---|
| **Retrieval (default)** | `google/siglip2-so400m-patch14-384` @ `e8e487298228002f3d8a82e0cd5c8ea9c567f57f` | `R2_dual_lora` | `ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386` | `dim=1152`, `max_length=64`, `lowercase=True`, NFC, `float16`, `4`-frame mean pooling for video, `cosine_exact` |
| **Visual QA (default)** | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | `FullCorpus_final` (`16,119` QA) | `7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8` | 4-bit NF4, double quant, `float16` compute, `sdpa`, language-only LoRA (`r=16, alpha=32`), `1.2M` dynamic res, `32px` grid, `temperature=0.0`, `option_c_direct_wrapper` |
| **Visual QA (rollback)** | `Qwen/Qwen3-VL-8B-Instruct` | `ExpA_final` (`4,800` balanced QA) | `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834` | Retained in release bundle for multi-image-heavy workloads |
| **Retrieval (candidate, unpromoted)** | `SigLIP-2` @ `e8e48729...` | `R2+InfoE2` text-LoRA | `88334f528d63a55069abb0e3ac2e256c4b712cb7c307ea6729dd18a582b11ee7` | Frozen vision tower + text-tower LoRA (`r=16`); unpromoted due to unmet infographic gates |

> `release_lock.json` retains `patch_multiple=28` as historical provenance. `runtime_policy.json` reconciles production inference to Qwen3-VL's true spatial factor `32` (`patch_size=16 × spatial_merge_size=2`).

## Retrieval & Perception (`src/vietmedia/retrieval/`, `src/vietmedia/perception.py`)

- **Text normalization:** Vietnamese Unicode NFC normalization and lowercasing before tokenization (`normalize_query_vi`).
- **Image & video encoding:** Images are L2-normalized (`dim=1152`). Videos sample `4` uniform frames and aggregate with L2-normalized mean pooling (`aggregate_frame_embeddings`).
- **OCR indexing:** Clean `EasyOCR` (`lang=vi`, `min_confidence=0.25`, `max_chars=2400`) is stored without UUID prefixes so BM25 scoring matches offline evaluation identically. `PaddleOCR 3.x` was excluded after hitting a CPU PIR/oneDNN `NotImplementedError`.
- **Vietnamese BM25 & RRF:** `VietnameseBM25Index` tokenizes diacritics, numbers, and units (`tokenize_vi`). General workspace search supports dense, lexical, or RRF hybrid mode (`rrf_k=60`); workspace infographic RAG defaults to `r1_ocr_bm25` with `fixed_k3` per the active `RuntimePolicy`.
- **Embedding generation isolation:** `compute_active_generation()` derives a deterministic tag (`siglip2_r2_e0_ba3d0cee` for default) from the active adapter SHA-256 and preprocessing config. Qdrant queries and caches are isolated by generation so changing an adapter triggers clean reindexing rather than mixing incompatible vectors.

## Visual QA & Grounding (`src/vietmedia/qa/`, `src/vietmedia/grounding.py`)

- **Dynamic resolution:** `allocate_dynamic_image_sizes` fits 1–4 supplied images inside `total_pixel_budget=1,200,000` (`per_image_min_pixels=200,704`, `per_image_max_pixels=1,003,520`) snapped to the model-derived `32px` grid.
- **Exact visual token estimation:** Processor/tokenizer-derived token counts feed directly into the scheduler cost model (`delta=0` vs actual forward passes).
- **Direct-answer wrapping (`option_c_direct_wrapper`):** Separates answer generation from schema assembly. Supplied `EvidenceItem` provenance is preserved verbatim without fabricating claim-level spans. When evidence is empty, the runtime refuses immediately with `status="insufficient_evidence"`.
- **Honest grounding status:** Because `ViInfographicVQA` lacks claim-level span annotations, `semantic_claim_support_status` is explicitly reported as `unannotated_not_evaluated` and never conflated with `citation_reference_validity`.

## Selective Answering (`A2_full`)

`SelectiveAnswerPolicy` (`src/vietmedia/qa/rag.py`) applies a calibrated 12-feature logistic gate (`threshold=0.7755`, `policy_sha256=df15c3d9...`):

- **Retrieval & OCR signals:** `top1_visual`, `visual_margin`, `ocr_overlap`, `bm25_top1_norm`, `source_coverage`, `evidence_agreement`.
- **Generation signal:** `mean_logprob` returned directly by `Qwen3VLAdapter` and forwarded through `/internal/qa` and `RemoteAIRuntime`.
- **Base-model verification (`disable_adapter()`):** `AIRuntime.verify_evidence_labels` reuses the already-loaded Qwen3-VL base weights (zero duplicate VRAM) for sufficiency (`sufficient` / `insufficient`) and answer verification (`supported` / `contradicted` / `insufficient`).

## Single-T4 Serving & Scheduling (`src/vietmedia/serving/`)

- **Single GPU ownership:** `ai-service` owns both models inside one process (`VMS_AI_PRELOAD_MODELS=true` optionally verifies and warms both adapters before readiness). `RemoteAIRuntime.ready()` verifies `config_hash`, `runtime_policy_checksum`, and `active_generation`.
- **Cost-aware deadline scheduler (`cost_aware_deadline`):** Separates retrieval and QA lanes with anti-starvation (`anti_starvation_max_retrieval=4`), bounded queue (`max_queue=8`), single active GPU slot (`max_concurrency=1`), deadline-aware admission control, cooperative generation cancellation, and real GPU OOM recovery without slot leaks.

## Offline Training Pipelines (`offline/training/`)

- **Retrieval (`msvd_siglip2.py`):** Dual-tower LoRA training (`R2_dual_lora`) over `MSVD-Vi` clips with exact checkpoint resume (optimizer, scheduler, RNG, sampler state).
- **Infographic retrieval (`infographic_{data,mining,trainer,checkpoint}.py`):** Frozen vision tower + text-tower LoRA with multi-positive sigmoid loss, `MSVD-Vi` replay, and cached semantic/lexical hard-negative mining.
- **Visual QA (`qwen_qlora.py`, `qlora.py`):** 4-bit NF4 QLoRA language-only fine-tuning (`FullCorpus_final`, `16,119` QA; `ExpA_final` rollback).
- **Offline multi-hop RAG ablations (`offline/evaluation/validation/multihop_*.py`):** Isolated outside `src/vietmedia/` for reproducibility because none were promoted over the locked baseline.

## V3 Candidate Extensions (Unpromoted, Pending Kaggle T4 Verification)

Separate candidate manifests live in [configs/releases/v3_candidate_lock.json](../configs/releases/v3_candidate_lock.json) and [configs/releases/runtime_policy_v3_candidate.json](../configs/releases/runtime_policy_v3_candidate.json); historical V2.1 locks remain untouched and default flags remain `false`:

- **Region & I2I Retrieval (`src/vietmedia/perception/regions.py`, `src/vietmedia/retrieval/region_search.py`):** Multi-scale overlapping region crops, optional reference-image + `bbox` multimodal query composition, and `I0–I4` ranking.
- **Hierarchical Video Moments (`src/vietmedia/perception/video_moments.py`, `src/vietmedia/retrieval/temporal.py`):** VFR-safe PTS frame decoding, zero-dropped-shot hierarchy preserving 4-frame global clip pooling, temporal NMS, local aggregation (`V0–V5`), and sequential event DP search.
- **Audio Intelligence (`src/vietmedia/perception/audio_asr.py`, `src/vietmedia/perception/audio_clap.py`):** FFmpeg 16 kHz extraction (handling `no_audio_stream`, `silence`, `decode_error`), unified ASR adapter (`faster-whisper` FP16 / `PhoWhisper-small`), and 512-d `LAION-CLAP` in its own `audio_clap` vector space (never summed with SigLIP cosine scores).
- **Grounded Context & Selective Citations (`src/vietmedia/qa/v3_grounding.py`):** Question-aware `allocation_weights`, compact multimodal context (visual refs, timestamps, `bbox`, OCR, ASR, audio events), and selective citation picking (never dumping all supplied images blindly).
- **Unified Router & Rank-Space Fusion (`src/vietmedia/retrieval/router.py`, `src/vietmedia/retrieval/fusion.py`):** 6-intent selective branch routing (`image_to_media`, `acoustic_search`, `speech_search`, `video_moment`, `text_heavy_image`, `general_visual`) and rank-space fusion (`rrf`, `weighted_rrf`, `query_adaptive`).
- **Single-T4 Residency Manager (`src/vietmedia/serving/residency.py`):** Thread-safe VRAM budget tracking (`budget_mb=14500`) protecting `pinned` core models while LRU-evicting `evictable` auxiliary models.
