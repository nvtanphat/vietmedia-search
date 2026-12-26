# VietMedia Search V3 Benchmark Report

This report records the verified V2.1 baseline references, completed CPU/unit/integration verification of the V3 implementation, and the exact execution status of the V3 Kaggle T4 ablation runs.

> **Status:** `PENDING_KAGGLE_GPU_SLOT` — All V3 code, canonical modules, candidate manifests, and Kaggle ablation bundles are prepared and verified on CPU. No V3 GPU metrics have been fabricated; all GPU-dependent modality gates remain `NOT_EVALUATED` until Kaggle Tesla T4 execution completes.

---

## 1. Preserved V2.1 Reference Baselines (Proven)

All values come directly from [configs/evaluation_protocol.json](../configs/evaluation_protocol.json) and [configs/releases/release_lock.json](../configs/releases/release_lock.json) (`vms-v2.1-g4-locked-fullcorpus-16119`):

| Metric | Split / Source | Exact Value | V2.1 Gate Status |
|---|---|---:|---|
| OpenViIC T2I R@1 / R@5 / R@10 / MRR | `2,001` imgs / `10,000` queries (zero-shot) | `0.3949` / `0.6271` / `0.7145` / `0.5030` | Reference |
| OpenViIC I2T Hit@1 / R@5 / R@10 | `2,001` imgs (any-of-5) | `0.584208` / `0.8151` / `0.8896` | Reference |
| MSVD-Vi T2V R@1 / R@5 / R@10 / MRR / nDCG@10 | `175` videos / `875` queries (`4f mean`) | `0.6720` / `0.8994` / `0.9349` / `0.7719` / `0.8097` | Reference |
| Oracle VQA ANLS (`frozen_50`, `28px` lock / `32px` grid) | `25` single + `25` multi | `0.7447` / `0.7537` | Reference |
| Single-image VQA ANLS (`val_300`) | `FullCorpus_final` vs `ExpA_final` | `0.7861` vs `0.7510` | Reference |
| Multi-image VQA ANLS (`val_300`) | `FullCorpus_final` vs `ExpA_final` | `0.6254` vs `0.6658` | Reference |
| End-to-End RAG ANLS (`frozen_50`, `B0_bm25_k3`) | V2.1 default `E0` + `R1_ocr_bm25` | `0.5704` (multi `0.4458`) | **FAIL** (`< 0.68` / `< 0.60`) |
| RAG Evidence R@5 (`frozen_50`) | V2.1 default `E0` + `R1_ocr_bm25` | `0.8767` | **FAIL** (`< 0.90`) |
| Warm HTTP search P95 | Live Native E2E (`0ecd10848c7c4e3f`) | `24.74 ms` | **PASS** (`<= 500 ms`) |
| Live Qdrant HNSW ANN Recall@10 | Live Native E2E (`0ecd10848c7c4e3f`) | `1.0000` | **PASS** (`>= 0.98`) |
| Semantic claim support | `ViInfographicVQA` (no span annotations) | — | **NOT_EVALUATED** |

---

## 2. V3 Implementation Commits & CPU Verification (Proven)

| Gate | Commit | Scope | Status |
|---|---|---|---|
| **V3-0 & V3-1** | `0c85086a3b50ba137417f170327fa750c48d637a` | Spec, DB migration `0003_v3_multimodal_foundation`, multi-vector Qdrant (`visual_vi`, `audio_clap`), atomic fenced batch indexing, winning-segment search, segment-aware QA loader, `FeatureExtractionPolicyConfig` | **Verified (CPU)** |
| **V3-2, V3-3, V3-4** | `2798f9d63402155531ec4e5b1f822487b6fc5618` | Multi-scale region crops & I2I (`I0–I4`), VFR-safe hierarchical video shots/keyframes (`V0–V5`), unified ASR (`faster-whisper`/HF) + CLAP (512-d separate space), offline V3 evals & thin Kaggle stages | **Verified (CPU)** |
| **V3-5, V3-6, V3-7, V3-8** | Phase 3 commit (see `git log`) | Question-aware pixel weights, selective citations, segment-windowed video frame seeking, 6-intent query router, rank-space fusion (`rrf`, `weighted_rrf`, `query_adaptive`), `ModelResidencyManager`, Next.js audio/I2I/bbox/timeline UI, candidate manifests & docs | **Verified (CPU)** |

---

## 3. V3 Kaggle Tesla T4 Ablation Queue (`PENDING_KAGGLE_GPU_SLOT`)

All four thin Kaggle evaluation stages are registered in [configs/stages.json](../configs/stages.json) and SHA-256-prepared locally:

| Stage | Gate | Prepared Bundle Path | Run ID | GPU Status |
|---|---|---|---|---|
| `v3-image-ablation` | V3-2 | `runs/v3_ablations/720baa7b9582482e` | `720baa7b9582482e` | `PENDING_KAGGLE_GPU_SLOT` (`NOT_EVALUATED`) |
| `v3-video-ablation` | V3-3 | `runs/v3_ablations/df5ce4a32db94e6b` | `df5ce4a32db94e6b` | `PENDING_KAGGLE_GPU_SLOT` (`NOT_EVALUATED`) |
| `v3-audio-ablation` | V3-4 | `runs/v3_ablations/1c6f82284f54466e` | `1c6f82284f54466e` | `PENDING_KAGGLE_GPU_SLOT` (`NOT_EVALUATED`) |
| `v3-qa-rag-ablation` | V3-5 | `runs/v3_ablations/4e512b6ecab44b61` | `4e512b6ecab44b61` | `PENDING_KAGGLE_GPU_SLOT` (`NOT_EVALUATED`) |

### Verified External Blocker (Kaggle Account Concurrency Limit)

Pushing V3 kernels under account `qucthai` returned:

```text
Kernel push error: Maximum batch GPU session count of 2 reached.
```

Read-only status checks confirmed both batch GPU slots are occupied by unrelated jobs (not cancelled):

- `qucthai/vietadaband-matched-baselines` → `KernelWorkerStatus.RUNNING`
- `qucthai/vietadaband-p8-sfm-flowhigh` → `KernelWorkerStatus.QUEUED`

### Modality Gate Execution Summary

| Gate | Target Metric | Result | Status |
|---|---|---|---|
| V3-2 Image Region & I2I | OpenViIC R@1 drop `<= 1.0 pp`, `I2`/`I3 > I0` (CI95 > 0), I2I R@1 `>= 80%` | Pending `720baa7b9582482e` | `NOT_EVALUATED` |
| V3-3 Video Moment | MSVD-Vi R@1 drop `<= 1.0 pp`, `V3–V5 > V0` (`R@1@0.5`, `R@5@0.5`, `mIoU`) | Pending `df5ce4a32db94e6b` | `NOT_EVALUATED` |
| V3-4 Audio Intelligence | Whisper V3 Turbo WER/CER `<` PhoWhisper-small, `RTF <= 0.15`, VRAM `<= 5.5 GB`; CLAP VRAM `<= 2.0 GB` | Pending `1c6f82284f54466e` | `NOT_EVALUATED` |
| V3-5 VQA & Grounded RAG | Temporal + OCR/ASR `>` single-frame, zero default-all-images citations, separate citation metrics | Pending `4e512b6ecab44b61` | `NOT_EVALUATED` |
| V3-6 / V3-7 Single-T4 E2E & Stress | `c <= 4` >= 99%, `900 s` stress, peak VRAM `<= 90%`, mem growth `<= 5%`, freed `>= 95%` | Pending GPU slot | `NOT_EVALUATED` |
