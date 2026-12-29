# AI Pipeline: Retrieval, Multimodal RAG & Grounded QA

This document unifies VietMedia Search's canonical retrieval stack, multimodal reranking, grounded QA reader, and selective-answering pipeline. Machine-readable locks:
- Immutable historical baseline: [configs/releases/release_lock.json](../configs/releases/release_lock.json) + [configs/releases/runtime_policy.json](../configs/releases/runtime_policy.json)
- Subsystem architecture lock (historical reference): [configs/releases/retrieval_architecture_lock.json](../configs/releases/retrieval_architecture_lock.json) (`role=historical_reference_superseded_by_unified_candidate`)
- Promoted unified candidate: [configs/releases/release_lock_unified_candidate.json](../configs/releases/release_lock_unified_candidate.json) + [configs/releases/runtime_policy_unified_candidate.json](../configs/releases/runtime_policy_unified_candidate.json)

## 1. Unified Pipeline Architecture

```text
Authorized Workspace Query / Upload
  │
  ├─ Ingestion (CPU Worker):
  │    ffprobe/OpenCV PTS stream (internal gap check, dedup_delta=0.0)
  │    -> Multi-segment identity (unit_key, parent_segment_id, bbox_json)
  │    -> Clean EasyOCR (lang=vi, polygons in spans_json)
  │    -> SigLIP-2 embeddings (1152-d visual_vi) & optional LAION-CLAP (512-d audio_clap)
  │    -> Atomic Qdrant batch upsert fenced by worker_id:attempt
  │
  ├─ Standalone Search (/v1/search — no 2B/8B model load):
  │    Vietnamese query / reference image / crop bbox
  │    -> SigLIP-2 cosine search + OCR/ASR Okapi BM25
  │    -> Rank-space fusion (RRF / weighted RRF; never raw SigLIP+CLAP sum)
  │    -> Winning child-segment dedup (preserves segment_id, start_ms, end_ms, bbox)
  │
  └─ Multimodal RAG & Grounded QA (/v1/qa):
       [1] Vietnamese Query Planner (src/vietmedia/qa/query_planner.py)
       [2] Candidate Pool: BM25(15) ∪ SigLIP-2(5) (decoupled from VLM image cap)
       [3] Qwen3-VL-Reranker-2B (src/vietmedia/retrieval/vl_reranker.py -> /internal/rerank)
           - Image: 32px-aligned PIL + OCR (pixel-hashed cache, fail-closed HTTP 503)
           - Video: ordered timestamped frames + OCR/ASR (skips >=90% full-video shots)
           - Audio/Text: Whisper transcript + CLAP acoustic labels (zero fake images)
       [4] Evidence Selection (strict_m3_s_prune candidate / fixed_k3 default):
           - Strict multi-source cues (not plan.is_complex) allow k=3..4
           - Single-source tight prune (rk >= max(0.35, 0.65 * top_rk)) keeps high pixel density
           - Uniform dynamic resolution preserved (1.2M px, 32px grid, NO rank-decay)
       [5] Qwen3-VL-8B-Instruct NF4 Reader (/internal/qa, sequential T4 swap)
           - Clean visual prompt for infographics (raw OCR injection rejected: -3.72 pp)
           - Untrusted ASR/CLAP text-proxy prompt for audio/video evidence
       [6] Grounded Citation Audit & Selective Answering:
           - Separates reference validity, lexical support, and unannotated semantic support
           - Calibrated logistic gate (rerank_top1 + mean_logprob + ocr_overlap)
```

## 2. Retrieval Subsystems

| Subsystem | Historical Default (`2.1.0`) | Unified Candidate | Status |
|---|---|---|---|
| **Text-to-Image / I2T** | `SigLIP-2` + `R2_dual_lora` (`ba3d0cee...`) | `SigLIP-2` + **`FULL_J2_warm_dual_cont_150`** (`f376a3bc...`) | Candidate beats default `+15.06 pp` OpenViIC R@1 |
| **Image-to-Image / Region** | Disabled | Mode `I2` (`0.6` global + `0.4` best region) | Opt-in subset |
| **Infographic Text Search** | Clean `EasyOCR` + Okapi BM25 (`k1=1.5, b=0.75`) | Clean `EasyOCR` + BM25 (`orig` diacritics kept) | **`production_default`** |
| **Video Clip Retrieval** | `SigLIP-2` `4f` mean pooling | `FULL_J2_warm_dual_cont_150` **`8f` mean** (`4f` compatible) | Candidate `+2.29 pp` MSVD-Vi R@1 (`8f`) |
| **Video Moment Localization** | Full-video PTS + `8/16/32/64s` + `top_m` | Coarse-to-fine Qdrant `fetch_segment_vectors()` + `CANONICAL_MOMENT_CONFIG` (shot-free `16/32/48s`, `max`, `beta=0.5`, `smooth=5`) + opt-in `2B` rerank (`top_n=12, 3f, w=0.80`) | `R@5@0.5=0.3000`, `mIoU=0.1657` (`TACoS` only) |
| **Speech Retrieval** | Schema ready | `Whisper Large V3 Turbo` (`41f01f3f...`, PyTorch FP16) | Opt-in (`FLEURS WER=0.1534`) |
| **Audio Event Retrieval** | Schema ready | `LAION-CLAP` (`8fa0f1c6...`, `512`-d `audio_clap` + diacritic-normalized VI→EN map) | Opt-in (`ESC-50 MRR=0.4295`) |

## 3. Critical Engineering Fixes Applied

- **Static-camera degenerate shot fix (`src/vietmedia/retrieval/temporal_multiscale.py`):** `_append_shot_proposals` skips shots covering `>= 90%` of video duration when multiscale windows exist (`100%` of `TACoS` videos had `[0, duration]` shots that unfairly bypassed `contrast_beta`).
- **Internal timestamp gap detection (`src/vietmedia/perception/video_stream.py`):** `_find_coverage_gaps()` detects missing internal segments and deducts them from `coverage_ratio`.
- **Fail-closed reranker, full-pixel cache key & video sampling (`src/vietmedia/retrieval/vl_reranker.py`):** `fallback_on_error` defaults to `False` (HTTP `503`), `FrameTimestamps` are included in document text, `_candidate_cache_key` uses full RGB `blake2b` size+pixel bytes (replacing lossy 16×16 thumbnails), video calls pass `do_sample_frames=False, cap_pixels_per_frame=True`, and CUDA loads use `device_map={"": target_dev}` to avoid 4.2 GB CPU heap staging.
- **Out-of-range video seeking & pre-GPU `QA-S` bounds guard (`apps/api/services/qa_pipeline/media_loaders.py`, `qa.py`):** Reuses one `cv2.VideoCapture` handle, returns `[]` instead of fabricating whole-video uniform frames, and runs `validate_entry_bounds_before_gpu()` before `_score_if_selective()` (`HTTP 422` at zero GPU cost).
- **No rank-decay starvation (`src/vietmedia/qa/grounding_context.py`):** Deleted rejected `use_rank_decay` branch; uniform `1.2M` px dynamic resolution (`32px` grid) is enforced across all QA modes.
- **Winning-segment & `evidence_refs` parity:** `apps/api/services/qa.py` preserves highest-ranked `(asset_id, segment_id)` instead of lower-ranked overwrites; `apps/api/services/search_pipeline/moment_localization.py` emits `segment_id` = authoritative global `clip` segment covering `[0, duration_ms]` alongside `anchor_segment_id` so moment citations pass `/v1/qa` without `422`; `hydration.py` preserves valid narrowed `[start_ms, end_ms]` overrides; `apps/web` forwards exact `segment_id`, `start_ms`, `end_ms`, `bbox`; browser QA history isolates by `(user_id, workspace_id)`.
- **Single-T4 sequential residency & glibc heap trim (`src/vietmedia/serving/loader.py`, `scheduler.py`, `dispatch.py`):** `ModelResidencyManager` (`14,500 MB` budget) automatically evicts `reranker_vl_2b` (`4,200 MB` @ `131k` px) and `qa_qwen3_vl` (`13,420 MB`) sequentially, separates cold load budget (`ai_model_load_timeout_s=180.0`) from hot inference (`ai_inference_timeout_s=60.0`), calls `gc.collect()`, `torch.cuda.empty_cache()`, and Linux `libc.so.6` `malloc_trim(0)` after eviction, and passes `observe_cost=is_slot_resident(slot)`. Verified 10-cycle T4 stress (`1,390.86 s`, `100/100` OK): `VmRSS` `3,053.6 → 3,119.4 MB` (`+2.15%`, vs OOM kill in cycle 3 prior to fix), VRAM flat at `9,256.0 / 14,912.7 MB (62.07%)`, `99.76%` freed.
- **Benchmark-serving RAG parity & fail-closed selective gate (`apps/api/services/search_pipeline/query_branches.py`, `qa_pipeline/`, `qa_evidence.py`, `src/vietmedia/qa/context_selector.py`, `selective.py`):** Production `POST /v1/qa` executes `execute_union_search()` (`BM25(15) ∪ SigLIP-2(5)` for visual/infographic RAG; `include_multimodal=not lex_ocr_only` adds distinct `(asset_id, segment_id)` CLAP/ASR/moment hits for multimodal RAG), `select_strict_multimodal_evidence()` (`strict_m3_s_prune`, `170/170` parity vs offline evaluation), forwards `signals["rerank_top1"]` (logging a warning on missing selective features instead of defaulting to `0.0`), checks `AssetVersion.mime` for video hits (`_is_video_candidate`), caps mixed video+image QA payloads to `8` visual items (`_frames_per_video`), and accepts `0..8` visual/OCR items on `/internal/selective`.
- **Bounded-RAM streaming video hierarchy (`src/vietmedia/perception/video_moments.py`, `unit_builders.py`):** `build_video_hierarchy()` delegates to `plan_video_hierarchy()` (RGB histograms only, `image=None`) and `iter_selected_keyframes(batch_size=12)` (`O(batch_size)` PIL RAM; encodes + uploads thumbnails per batch and releases refs immediately; `global_num_frames=8`).
- **Canonical audio serving, isolated CLAP vector space & cross-modal QA (`src/vietmedia/serving/endpoints/`, `apps/api/services/indexing_pipeline/audio_units.py`, `search_pipeline/multimodal.py`, `qa/contracts.py`, `qa/grounding_context.py`):**
  - `ai-service` serves `Whisper Large V3 Turbo` (`/internal/audio/transcribe`) and `LAION-CLAP` (`/internal/audio/embed`, `/internal/audio/embed-text`) under `ModelResidencyManager` (`asr_whisper` `2,200 MB`, `audio_clap` `1,400 MB`, `503` when disabled in policy). `librosa` is not required (uses FFmpeg + stdlib `wave`).
  - `QdrantStore` isolates `512`-d `audio_clap` into `{prefix}_{gen}_audio_clap`, separate from `1152`-d `visual_vi`. `fuse_rankings()` combines `visual_vi`, `audio_clap`, `ocr_bm25`, and `asr_bm25` strictly in rank space; `run_search_branches()` skips `visual_vi` for audio-only searches.
  - Video indexing emits per-keyframe and mid-keyframe-shot JPEG thumbnails and batches image encodes in `<= 12` chunks.
  - `build_direct_multimodal_prompt()` keeps clean Q0 prompts for pure image infographics while injecting non-OCR `asr_text`/`audio_events` for cross-modal QA; `build_image_labels()` filters out `audio_chunk` items so visual labels stay aligned.
  - `score_selected_for_selective()` resolves authoritative `global` segments when `QA-S` requests omit `segment_id` (while failing closed when an explicit `segment_id` is invalid). `app.py` maps `ValueError` → `HTTP 422` and `client.py` maps `422` back to `ValueError` for exact `AIRuntime`/`RemoteAIRuntime` parity. `select_grounded_citations()` cites actual verified frames when all visual evidence shares the same `source_image_id` (zero cross-asset fabrication).
- **Post-audit correctness hardening (commit `0389142` → current):**
  - **Rank-only asset-level fusion & multi-segment provenance (`search_lexical.py`, `hydration.py`):** collapses each branch to its single highest-scoring segment per asset before `fuse_multimodal_rankings` (eliminates long-video length bias), selects winning `segment_id` by rank contribution `1/(rrf_k + rank)` instead of comparing raw BM25 vs cosine, hashes UTF-8 document bytes in `_corpus_sig`, and preserves verified same-version `contributing_segments` inside `evidence[]`.
  - **Coverage-gated temporal fusion & multimodal moment reranking (`temporal_fusion.py`, `multimodal.py`, `moment_localization.py`):** filters spans strictly via `live_segments(workspace_id, generation)` + `Asset.id == video_id` (excludes `clip/global` frame-0 OCR), interleaves video candidates round-robin across visual/CLAP/lexical branches, scores span overlap with coverage-aware F1 rejecting grazing proposals (`prop_cov < 0.10`), and passes only overlapping same-video OCR/ASR texts into `Qwen3-VL-Reranker-2B`.
  - **QA temporal join & unit-aware numeric grounding (`media_loaders.py`, `grounding.py`, `grounding_context.py`):** suppresses untimed `clip/global` OCR/ASR on sub-windows without dropping valid overlapping `keyframe`/`shot` segments, and validates quantities with Vietnamese thousands grouping, unit-group scaling (`nghìn`/`triệu`/`tỷ`/`%`), year-value binding, and word-boundary arithmetic cues (`semantic_claim_support_status` remains `"unannotated_not_evaluated"`).
  - **Auth & quota hardening (`routes/auth.py`, `services/asset_views.py`):** bounds `_LOGIN_ATTEMPTS` memory (`4096` keys with stale pruning) and applies `.with_for_update()` on `Workspace` inside `check_workspace_quota` (row-locked on PostgreSQL; multi-worker Redis rate limiting remains an open gap).
  - **Final correctness parity (`fusion.py`, `temporal_fusion.py`, `router.py`, `numeric_grounding.py`, `indexing_batch.py`, `segment_commit.py`):** shares `resolve_branch_weights` so winning-segment selection uses exact effective weighted-RRF contributions (excluding zero-weight branches); scores ASR `timed_spans` chunk-by-chunk instead of outer clip intervals; reuses `cached_bm25_index` / `corpus_sig` in `run_asr_lexical_branch` and prevents ASR double-counting in `execute_union_search`; routes mixed multimodal queries without dropping `visual_vi`/`ocr_bm25` and emits `routing_uncertainty` for CLAP/negation queries; replaces the all-pairs arithmetic bag in `src/vietmedia/numeric_grounding.py` with structured `assess_numeric_consistency()` (`consistent` / `derived_exact` / `unit_mismatch` / `numeric_mismatch`, strictly full-set sum/mean or 2-operand difference, zero NLI claims) surfaced via `numeric_consistency_status`; keys Qdrant `EmbeddingRef` commits by `(segment_id, vector_name)` via `point_ids_by_space`; clears kept children's `parent_segment_id` references before deleting stale segments; and resets `retryable=True, lease_until=None` on explicit reindex requeue.

## 4. Negative Findings (Do Not Re-Enable Without New Mechanism)

- Embedding-space background centering (`center_frame_embeddings`, `alpha=0.8..1.0`) degraded `TACoS val` (`mIoU 0.1132 → 0.0974`).
- Diacritic-folded BM25 (`val_300 R@10: 0.8236 → 0.7869`) and conjunction-split query BM25 (`0.8236 → 0.8225`) hurt vs original Vietnamese BM25.
- Raw `EasyOCR` prompt injection degraded `Qwen3-VL` infographic QA (`-3.72 pp`).
- `Qwen3-Reranker-0.6B` (text-only) was outperformed by `Qwen3-VL-Reranker-2B` and deleted from the repository.
- Routing `plan.is_complex` to `k=4` misclassified `17/30` single-image `dev_60` queries, hurting single-image accuracy (`0.8215 → 0.6961` on `frozen_50`).
