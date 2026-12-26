# Retrieval Architecture Lock (V3.1 Frozen Baseline → V3.2 Reranker Candidate)

Machine-readable companion manifest: [retrieval_architecture_lock.json](../configs/releases/retrieval_architecture_lock.json). Base commit audited: **`9ccba80`** (`9ccba80dedf933d905e2da60577bacf4ca2bf090`).

Historical locks remain **immutable**:
- [release_lock.json](../configs/releases/release_lock.json) (`vms-v2.1-g4-locked-fullcorpus-16119`)
- [runtime_policy.json](../configs/releases/runtime_policy.json) (`vms-runtime-v1-dev60-locked`)
- [evaluation_protocol.json](../configs/evaluation_protocol.json) (`vms-eval-protocol-v1`)

## 1. Frozen Subsystem Matrix

| Subsystem | Architecture | Model Revision / SHA-256 | Key Config / Preprocessing | Status |
|---|---|---|---|---|
| **Text-to-Image** | `SigLIP-2 SO400M Dual-LoRA` | `e8e48729...` / `R2_dual_lora` `ba3d0cee...` | `1152`-d, `max_length=64`, lowercase, FP16, cosine exact | **`production_default`** |
| **Image-to-Image** | `SigLIP-2` + Region/Crop Retrieval | Same as above | Mode `I2` (`0.6` global + `0.4` best region), query image weight `0.65` | `candidate_opt_in` (`region_tiling_enabled`) |
| **Text Retrieval** | Vietnamese OCR Okapi BM25 | `easyocr` (`min_conf=0.25`, `max_chars=2400`) | `k1=1.5`, `b=0.75`, NFC syllable tokenizer preserving decimals/`%`/units | **`production_default`** |
| **Video-level Retrieval** | `SigLIP-2` + Global Mean Pooling | Same as T2I | `4` frames uniformly sampled, mean-pooled `1152`-d | **`production_default`** |
| **Video Moment Retrieval** | Full-video PTS + `8/16/32/64s` windows + Top-m + Soft-NMS | Same as T2I | `max_scan_frames=None`, `uniform_stride_s=2.0`, `dedup_delta=0.0`, `pool_method=top_m` | `candidate_opt_in_limited_scope` *(silent static-camera `TACoS` only)* |
| **Speech Retrieval** | `Whisper Large V3 Turbo` + Timestamped Text Search | `openai/whisper-large-v3-turbo` (MIT) | PyTorch FP16 (`faster_whisper` incompatible with CUDA `13.0`) | `candidate_opt_in_limited_scope` |
| **Audio Event Retrieval** | `LAION-CLAP` + Offline VI-to-EN Mapping | `laion/clap-htsat-unfused` (Apache-2.0/CC0) | `512`-d separate `audio_clap` vector space; requires VI-to-EN mapping | `candidate_opt_in_limited_scope` |
| **VQA Reader** | `Qwen3-VL-8B-Instruct` `FullCorpus_final` + Uniform DynRes | `0c351dd0...` / `7a76c467...` | NF4 4-bit, FP16 compute, SDPA, `32px` grid, `1.2M` budget, `use_rank_decay=False` | **`production_default`** |
| **RAG Reranker** | `Qwen3-VL-Reranker-2B` *(multimodal binary-head, inference-only)* | `4bd860ac4f15ad1897a214615cccc700f8f71818` (Apache-2.0) | `last_hidden_state[-1] @ (w_yes - w_no)` (dropped `lm_head`), `256×32×32` imgs / `4` frames, `pool=10`, FP16 (T4) / BF16 (L4) | `v3.2_candidate_opt_in` *(replaces removed `0.6B`)* |

Full SHA-256 digests:
- `R2_dual_lora`: `ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`
- `FullCorpus_final`: `7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8`
- `ExpA_final` *(rollback)*: `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`

## 2. Boundary & Promotion Constraints

1. **Standalone Search API isolation:** `/v1/search` remains behaviorally unchanged. `Qwen3-VL-Reranker-2B` operates strictly inside the RAG orchestration path (`apps/api/services/qa_pipeline/` and `src/vietmedia/qa/`). The earlier text-only `Qwen3-Reranker-0.6B` implementation was evaluated and **deleted** after `2B` outperformed it across every metric at `2.9×` lower reserved VRAM (`4,152 MB` vs `12,096 MB` text-only).
2. **Scope honesty for opt-in modalities:**
   - **Region (`I2`):** Benchmarked on `UIT-OpenViIC` subset (`300/1498`, `R@5: 0.8017 → 0.8164`, Crop I2I `R@1=0.9633`). Not promoted to full `2,001`-image default.
   - **Video moments (`V1`):** Benchmarked on static-camera silent `TACoS` (`25` test vids / `150` q: `mIoU=0.1489`, `R@5@0.5=0.2133`, `Oracle R@0.5=0.7933`). Dynamic multi-shot audio-bearing moment localization remains `NOT_EVALUATED`.
   - **Audio (`Whisper Turbo`, `CLAP`):** `FLEURS vi_vn` (`WER=0.1534`), `ESC-50` (`VI→EN MRR=0.4295`), and `3/3` audio-only QA smoke passed. No full Audio-RAG corpus benchmark exists yet.
   - **Multimodal Reranker (`Qwen3-VL-Reranker-2B`):** Validated on `ViInfographicVQA` (`dev_60`, `val300_cal`, `val300_hold`, `frozen_50`) plus synthetic multimodal smoke (`tx_pos`, `tx_neg`, `au_pos`, `vd_pos`). Single-T4 `16 GB` requires **sequential swap** (`2B` rerank → unload → `8B` NF4 generate); full results in [V3.2_RAG_OPTIMIZATION_REPORT.md](V3.2_RAG_OPTIMIZATION_REPORT.md).
3. **Separate vector spaces:** `SigLIP-2` (`1152`-d `visual_vi`) and `LAION-CLAP` (`512`-d `audio_clap`) are never summed in cosine space. Cross-modality fusion occurs strictly in rank space or calibrated `[0, 1]` relevance space.

## 3. Rollback Rules

- **Production default:** `configs/releases/runtime_policy.json` stays active unless V3.2 passes quality and runtime gates.
- **QA multi-image rollback:** Override QA adapter to `ExpA_final` (`a47564ae...`) without modifying `release_lock.json`.
- **Reranker fail-safe:** When `Qwen3-VL-Reranker-2B` is disabled, unavailable, times out, or OOMs, RAG falls back deterministically to the base BM25 / rank-space candidate ordering and records `fallback_reason` in observability metadata.
