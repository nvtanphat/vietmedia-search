# Multimodal Extension Specification

This specification documents the opt-in multimodal extensions added on top of the locked `2.1.0` VietMedia Search baseline: region and image-to-image retrieval, hierarchical video moments, Vietnamese speech transcription (ASR), and semantic audio retrieval.

## Scope & Constraints

- **Preserved fine-tuned checkpoints (unchanged):** `SigLIP-2 R2_dual_lora` (`ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`), `Qwen3-VL-8B FullCorpus_final` (`7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8`), rollback `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`), and unpromoted infographic text-LoRA (`d16fff303c3b59a184df67f9ac7caf0d92b4159d8ad990a9a1dd9a9750abe359`).
- **No new fine-tuning.** All pretrained models remain `<= 8B` parameters with zero paid external inference APIs.
- **Immutable baseline configs:** `configs/releases/release_lock.json`, `configs/releases/runtime_policy.json`, and `configs/evaluation_protocol.json` are untouched. Candidate model metadata and opt-in flags live separately in [multimodal_candidate_lock.json](../configs/releases/multimodal_candidate_lock.json) and [runtime_policy_candidate.json](../configs/releases/runtime_policy_candidate.json).
- **Single-T4 serving constraints:** FP16, 4-bit NF4, and PyTorch SDPA only (no BF16, no FlashAttention 2).
- **Reference baseline numbers:** See [EVALUATION.md](EVALUATION.md).

## Foundation Changes Implemented

Additive schema migration `apps/api/migrations/versions/0003_multimodal_foundation.py` and core runtime updates resolved the underlying single-segment limitations:

1. **Audio asset support:** Expanded `Asset.kind` check constraint, upload MIME allowlist, and search filters to accept `audio`.
2. **Stable segment identity:** Added `unit_key` (unique per `(asset_version_id, generation, kind, unit_key)`), `parent_segment_id`, `bbox_json`, and `metadata_json` to `Segment`, preventing collisions across overlapping image regions and video keyframes.
3. **Atomic batch visibility:** Replaced single-segment commit with `index_prepared_segment_batch()` so `Asset` and `Job` transition to `READY` only once after the full segment batch succeeds, with multi-point owner-token compensation on failure.
4. **OCR span provenance:** Added `spans_json` and `metadata_json` on `Artifact` to preserve extracted bounding polygons.
5. **Named Qdrant vector spaces:** Kept `visual_vi` (`dim=1152`) separate from `audio_clap` (`dim=512`), supporting batch segment upserts and `target_kind` / `segment_kinds` filters.
6. **Winning-segment search preservation:** Fixed `dense_best_seg` overwriting by lower-ranked hits, preserved the winning child segment through parent deduplication, and added `asr` to lexical search modalities.
7. **Segment-aware QA evidence loading:** Pinned evidence loading to the exact retrieved `segment_id`, `asset_version_id`, and `generation`, cropping region `bbox` or seeking to the video segment window.
8. **Generation fingerprinting:** `compute_active_generation()` incorporates `FeatureExtractionPolicyConfig` when opt-in extensions are enabled, while keeping the default `2.1.0` generation hash identical when all opt-in flags are `false`.
9. **Lossless video shot retention:** `build_video_hierarchy()` retains every detected shot alongside the canonical 4-frame global clip representation and VFR-safe PTS timestamps.

## Pre-Declared Acceptance Criteria

- **Core regression tolerances (`configs/evaluation_protocol.json`):** Retrieval `R@1` drop `<= 1.0 pp`, Oracle QA `ANLS` drop `<= 1.0 pp`, warm search `P95 <= 500 ms`, ANN `Recall@10 >= 0.98`, QA `P95 <= 15 s`, peak reserved VRAM `<= 90%`, shutdown freed VRAM `>= 95%`.
- **Image region & I2I retrieval:** `I2` / `I3` must beat global `I0` on `R@5` with paired bootstrap 95% CI strictly above zero; crop I2I `R@1 >= 80%`.
- **Video moment retrieval:** MSVD-Vi clip `R@1` drop `<= 1.0 pp`, zero dropped shots, and hierarchical/moment localization must beat the 4-frame global baseline on timestamped `mIoU`, `R@1@IoU=0.5`, and `R@5@IoU=0.5`.
- **Audio intelligence:** `openai/whisper-large-v3-turbo` must achieve lower Vietnamese WER/CER than the baseline with `RTF <= 0.15` and peak VRAM `<= 5.5 GB`. `laion/clap-htsat-unfused` must run inside a separate 512-d space with peak VRAM `<= 2.0 GB` and graceful handling for `no_audio_stream`, `silence`, `decode_error`, `missing_file`, and `audio_not_indexed`.
- **Grounded QA:** Any dynamic pixel weighting or selective citation change must not regress `dev_60` `ANLS` relative to the locked uniform pixel budget. Separate `citation_reference_validity`, `citation_completeness`, `source_correctness`, and `semantic_claim_support_status`.

## Candidate Models & Evaluation Datasets

| Artifact | Role | License | Notes |
|---|---|---|---|
| `openai/whisper-large-v3-turbo` | Primary Vietnamese ASR | MIT | ~809M params; evaluated via native PyTorch FP16 (CUDA 13.0) |
| `vinai/PhoWhisper-small` | Configured Vietnamese ASR baseline | BSD-3-Clause | Gated on Hugging Face (`401` without token); ungated `openai/whisper-small` used as fallback |
| `laion/clap-htsat-unfused` | Acoustic embeddings | Apache-2.0 / CC0 | Separate 512-d `audio_clap` vector space; 48 kHz input |
| `google/fleurs` (`vi_vn`) | Vietnamese ASR evaluation | CC-BY-4.0 | Official Parquet test split |
| `ashraq/esc50` | Sound-event retrieval evaluation | CC-BY-NC-4.0 | Fold 5, 50-class authentic Vietnamese query mapping |
| `TACoS` (`yeliudev/VideoMind-Dataset`) | Timestamped video moment evaluation | Research only | 273 raw `.mp4` clips paired with timestamp windows |
| `UIT-OpenViIC` | Image region & I2I retrieval evaluation | Research release | Strict dev-selection → frozen-test protocol |
| `MSVD-Vi` | Clip-level video regression | Academic research | No audio streams |
| `ViInfographicVQA` | Grounded QA & citation evaluation | Academic research | `dev_60` paired before/after inference |
