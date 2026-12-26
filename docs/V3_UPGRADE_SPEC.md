# VietMedia Search V3 Upgrade Specification

This specification governs the V3 upgrade of VietMedia Search from the locked V2.1 Vietnamese image/video search and infographic VQA system to a unified Vietnamese multimodal media search and grounded QA engine (image + region + video moment + speech + acoustic audio).

**Immutable baseline & constraints:**
- Keep fine-tuned checkpoints untouched: `SigLIP-2 R2_dual_lora` (`ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`), `Qwen3-VL-8B FullCorpus_final` (`7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8`), rollback `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`), and candidate `Infographic E2` (`d16fff303c3b59a184df67f9ac7caf0d92b4159d8ad990a9a1dd9a9750abe359`).
- Zero new fine-tuning or training. All models <= 8B parameters; zero paid AI APIs.
- Historical locks (`configs/releases/release_lock.json`, `configs/releases/runtime_policy.json`, `configs/evaluation_protocol.json`) remain immutable. V3 pretrained models, datasets, and candidate policies live in separate candidate manifests (`configs/releases/v3_candidate_lock.json`, `configs/releases/runtime_policy_v3_candidate.json`).
- One canonical implementation shared across production (`src/vietmedia/`, `apps/`), offline evaluation (`offline/evaluation/`), and Kaggle entrypoints (`offline/kaggle/kernels/`).
- GPU workloads run exclusively via `offline/kaggle/cli.py` (2xT4 for offline benchmarks, 1xT4 for serving verification; FP16/NF4/SDPA only — no BF16, no FlashAttention 2).

---

## 1. Verified V2.1 Reference Baselines

Exact unrounded reference baselines live in `configs/evaluation_protocol.json` and `configs/releases/release_lock.json` (`vms-v2.1-g4-locked-fullcorpus-16119`):

| Metric | Protocol Key / Source | Exact Value | Notes |
|---|---|---|---|
| OpenViIC T2I R@1 | `openviic_t2i_r1` | `0.3949` | Zero-shot transfer (2001 imgs / 10000 queries) |
| OpenViIC T2I R@5 / R@10 / MRR | `release_lock.json` | `0.6271` / `0.7145` / `0.5030` | Official test split |
| OpenViIC I2T Hit@1 | `openviic_i2t_hit1` | `0.584208` | Any-of-5 relevant captions |
| OpenViIC I2T R@5 / R@10 | `release_lock.json` | `0.8151` / `0.8896` | Official test split |
| MSVD-Vi T2V R@1 | `msvd_t2v_r1` | `0.672` | Clip retrieval (175 videos / 875 queries) |
| MSVD-Vi R@5 / R@10 / MRR / nDCG@10 | `release_lock.json` | `0.8994` / `0.9349` / `0.7719` / `0.8097` | Clip retrieval regression baseline |
| Oracle VQA ANLS (frozen_50) | `oracle_qa_anls` | `0.7447` | `paper_ANLS=0.7470`, `F1=0.7662`, `EM=0.5400` |
| Single-image VQA ANLS (val_300) | `release_lock.json` | `0.7861` | `FullCorpus_final` vs `ExpA_final` (`0.7510`) |
| Multi-image VQA ANLS (val_300) | `release_lock.json` | `0.6254` | `FullCorpus_final` vs `ExpA_final` (`0.6658`) |
| Dev_60 Oracle VQA ANLS | `dev60_oracle_qa_anls` | `0.7004` | Dev reference baseline |
| RAG ANLS (frozen_50, V2.1 ref) | V2.1 benchmark ref | `0.5704` | Below immutable `0.68` target |
| Multi-image RAG ANLS (frozen_50) | V2.1 benchmark ref | `0.4458` | Below immutable `0.60` target |
| Evidence R@5 (frozen_50) | V2.1 benchmark ref | `0.8767` | Below immutable `0.90` target |
| Warm HTTP search P95 | V2.1 benchmark ref | `24.74 ms` | Below `500 ms` threshold |

---

## 2. Gate Dependency Graph

```text
GATE V3-0 (Baseline & Root Cause Audit + Spec & Predeclared Gates)
   │
   ▼
GATE V3-1 (Indexing & Evidence Foundation: DB schema/migration, multi-vector Qdrant,
           batch atomic fenced commit, winning-segment search, segment-aware QA loader,
           audio asset MIME/schema support, feature-extraction generation fingerprint)
   │
   ├───────────────┬────────────────┐
   ▼               ▼                ▼
GATE V3-2       GATE V3-3        GATE V3-4
(Image Region   (Video Moment    (Audio Intelligence:
 & I2I Search)   Retrieval)       Whisper + CLAP)
   │               │                │
   └───────────────┴────────────────┘
                   │
                   ▼
          GATE V3-5 (VQA & Grounded RAG: OCR + Temporal + Audio-Visual + Citation Grounding)
                   │
                   ▼
          GATE V3-6 (Unified Multimodal Query Router & Fair Fusion Ablation)
                   │
                   ▼
          GATE V3-7 (Next.js UI Extensions + Single-T4 Serving Residency & Backpressure)
                   │
                   ▼
          GATE V3-8 (Kaggle 2xT4 Benchmarks + 1xT4 E2E/Stress + CI + Release Decision)
```

---

## 3. Root-Cause Audit Summary (V2.1 Foundation Gaps Fixed in GATE V3-1)

1. **`Asset.kind` blocks audio:** `CheckConstraint("kind IN ('image', 'video')")` in `apps/api/db/models.py`, `_ALLOWED_MIMES` in `apps/api/services/assets.py`, `list_assets` route pattern, and `SearchRequest.target_kind` excluded `'audio'`.
2. **Segment identity collision:** `Segment` lacked a stable `unit_key`, `parent_segment_id`, `bbox_json`, and `metadata_json`; `upsert_segment()` keyed on `(asset_version_id, generation, kind, start_ms)`, colliding for multiple image regions where `start_ms=None`.
3. **Premature `READY` visibility & single-segment rollback:** `commit_indexed_state()` marked `Asset.status="READY"` and `Job.state="READY"` after a single segment, and `indexing.py` only supported 1-to-1 `(segment, vector)` with single-point compensation.
4. **Dropped OCR polygon/span provenance:** `extract_optional_ocr()` discarded bounding polygons after formatting text, and `Artifact` had no `spans_json` or `metadata_json` columns.
5. **Single hardcoded Qdrant vector space:** `QdrantStore` hardcoded `VECTOR_NAME = "visual_vi"` and filtered `target_kind in ("image", "video")`, preventing separate `audio_clap` (512-d) vectors and batch segment upserts.
6. **Dense winning-segment overwrite bug:** `_hydrate_search_results()` built `dense_best_seg` with a dict comprehension over descending hits, letting **lower-ranked** hits overwrite the **highest-ranked** segment ID for the same asset.
7. **Parent dedup & lexical provenance loss:** `deduplicate_by_parent_asset()` returned only `(asset_id, score)`, discarding the winning `segment_id`. `search_lexical.py` omitted `"asr"` from `LEXICAL_MODALITIES`, ignored `target_kind="audio"`, and did not preserve the winning lexical segment metadata into hydration.
8. **QA evidence loader drops exact retrieved segment:** `qa_evidence.py` took bare `list[Asset]`, loaded an arbitrary `Segment`, and always sampled 1 uniform frame for video instead of loading the exact retrieved `segment_id`/`asset_version_id`/`generation` with `[start_ms, end_ms]` timestamps and `bbox`.
9. **Generation fingerprint misses feature extraction config:** `compute_active_generation()` hashed only lock + retrieval adapter + tag; enabling V3 region/shot/ASR/CLAP extraction must produce a distinct generation while keeping the V2.1 generation hash identical when V3 flags are off.
10. **Whole-shot dropping in keyframe sampling (addressed in V3-3):** `select_adaptive_keyframes()` in `src/vietmedia/perception/media.py` drops whole `VideoSegment` shots when `len(segments) > max_keyframes`; V3-3 will guarantee shot retention with hierarchical shot + keyframe indexing.

---

## 4. Reference Repository Takeaways & Limitations

These open-source references were inspected strictly to improve how we leverage our frozen checkpoints (`SigLIP-2`, `Qwen3-VL-8B`, `PhoWhisper`/`Whisper`, `CLAP`), without copying foreign model stacks:

| Repository | Actionable Technique Adopted | Limitation / What We Avoid |
|---|---|---|
| `ThuyHaLE/SceneSeek` | Multi-mode search (frame, event boundary, transcript mention) with hybrid dense + BM25 | Uses Jina CLIP v2 + FAISS; we keep frozen SigLIP-2 + Qdrant |
| `tb-tian/AIC2025-VideoRetrieval-float97` | Visual change-detection keyframes, timestamped ASR alignment, OCR indexing | Adds DINOv3; we stay within locked SigLIP-2 + <= 8B budget |
| `ph4mHoa/aic2026-video-retrieval` | Keyframe/OCR/ASR timeline coordination for Vietnamese video search | Competition scripts; we maintain one canonical production pipeline |
| `line/lighthouse` | Unified feature/dataset/eval interface for moment retrieval (`R@K@IoU`, `mIoU`) | Model-training library; we evaluate zero-shot hierarchical retrieval |
| `mlvlab/VideoSearch-R1` | Separating inter-video retrieval from intra-video temporal grounding | Requires GRPO training; no fine-tuning allowed in V3 |
| `microsoft/RegionCLIP` | Fine-grained region-text alignment motivation for overlapping multi-scale crops | Requires region-pretrained weights; we reuse frozen SigLIP-2 with multi-scale tiling |
| `microsoft/multi-modal-rag-with-colpali` | Preserving visual layout (tables/charts/diagrams) without OCR-only fragility | ColPali multi-vector index explodes storage; we fuse SigLIP-2 + OCR-BM25 + region crops |
| `Breakthrough/PySceneDetect` | Robust shot boundary detection comparison against existing HSV/diff detector | Optional CPU dependency; benchmark against existing `detect_shot_boundaries()` first |
| `SYSTRAN/faster-whisper` | CTranslate2 FP16 inference (`~3.5-5 GB` VRAM, `RTF ~0.02-0.04` on T4) + built-in VAD | Requires verifying CTranslate2/cuDNN compatibility on Kaggle T4 |
| `LAION-AI/CLAP` | Separate 512-d audio-text joint embedding space (`laion/clap-htsat-unfused`) | Primarily English text prompts; benchmark Vietnamese->English offline query handling |
| `QwenLM/Qwen3-VL` | Grid factor `32` (`16 * 2`), `allocation_weights`, dynamic pixel budget `1.2M` | Does not consume raw audio waveforms; inject processed ASR + audio-event evidence |

---

## 5. Predeclared V3 Acceptance Gates (Locked Before Testing)

### 5.1 Immutable V2.1 Regression & Quality Gates (`configs/evaluation_protocol.json`)
- Retrieval R@1 regression: `<= 1.0 pp` (OpenViIC T2I/I2T, MSVD-Vi T2V)
- Oracle QA ANLS regression: `<= 1.0 pp`
- Warm search P95: `<= 500 ms`
- ANN Recall@10 vs exact: `>= 98%`
- RAG Evidence R@5: `>= 90%`
- Overall RAG ANLS: `>= 68%`
- Multi-image RAG ANLS: `>= 60%`
- Schema & citation reference validity: `>= 99%`
- Answerable coverage: `>= 85%`
- Verified negative refusal accuracy: `>= 90%`
- QA end-to-end P95 (`concurrency=1`): `<= 15 s`
- Peak reserved VRAM: `<= 90%` (single T4 16 GB)
- Operating load success rate: `>= 99%`
- Sustained stress duration: `>= 900 s`
- GPU memory growth post-warmup: `<= 5%`
- Shutdown freed VRAM ratio: `>= 95%`

### 5.2 Predeclared V3 Modality Gates
- **V3-2 Region & I2I Retrieval:** OpenViIC T2I/I2T R@1 regression `<= 1.0 pp`; `I2`/`I3` strictly beat `I0` global baseline on audited region/localized R@5 (paired bootstrap 95% CI > 0); I2I R@1 `>= 80%` on audited crop/same-scene benchmark; warm search P95 `<= 500 ms`.
- **V3-3 Video Moment Retrieval:** MSVD-Vi clip R@1 regression `<= 1.0 pp`; hierarchical/moment retrieval (`V3`/`V4`/`V5`) strictly beats `V0` 4-frame mean on audited timestamped moment dataset (`R@1@IoU=0.5`, `R@5@IoU=0.5`, `mIoU`) with zero dropped shots.
- **V3-4 Audio Intelligence:** `Whisper Large V3 Turbo` (`faster-whisper` FP16 on T4) achieves strictly lower Vietnamese WER/CER than `PhoWhisper-small` baseline with `RTF <= 0.15` and peak VRAM `<= 5.5 GB`. `LAION-CLAP` (`laion/clap-htsat-unfused`, separate 512-d vector space) achieves positive zero-shot sound retrieval R@5 on audited benchmark with peak VRAM `<= 2.0 GB`. Graceful status handling verified for `no_audio_stream`, `silence`, `decode_error`, `low_confidence`, and `audio_not_indexed`.
- **V3-5 VQA & Grounded RAG:** Multi-frame temporal Video QA + OCR/ASR evidence beats single-frame baseline on audited timestamped video QA subset. Zero default-all-images citation dumps. Report `citation_reference_validity`, `citation_completeness`, `source_correctness`, and `semantic_claim_support` (`unannotated_not_evaluated` when unannotated) separately.

If any frozen checkpoint cannot reach an absolute gate, report honest `FAIL` (or `NOT_EVALUATED` when annotations are missing) and reject/exclude non-improving candidate strategies from production.

---

## 6. Candidate Model & Dataset License Audit

| Artifact | Role / Gate | License | Notes |
|---|---|---|---|
| `openai/whisper-large-v3-turbo` / `faster-whisper` | Primary ASR (V3-4) | MIT | Pretrained, ~809M params, FP16 on T4 |
| `vinai/PhoWhisper-small` | Baseline ASR (V3-4) | BSD-3-Clause | Pretrained Vietnamese ASR baseline |
| `laion/clap-htsat-unfused` | Acoustic embeddings (V3-4) | Apache-2.0 / CC0 weights (verify card in V3-4) | 512-d separate space from SigLIP-2 |
| `google/fleurs` (`vi_vn`) | Vietnamese ASR eval (V3-4) | CC-BY-4.0 | Official Parquet splits on HF |
| `VIVOS` | Vietnamese ASR eval (V3-4) | CC-BY-NC-SA-4.0 | Non-commercial academic research |
| `ashraq/esc50` | Sound event eval (V3-4) | CC-BY-NC-4.0 | 2,000 clips / 50 classes, non-commercial |
| `Clotho` | Text-to-audio eval (V3-4) | Non-commercial academic | Tampere University terms |
| `DiDeMo` / `QVHighlights` / `Charades-STA` | Video moment eval (V3-3) | CC-BY-NC-SA-4.0 / Research only | Verify HF raw MP4 availability & license in V3-3 before execution |
