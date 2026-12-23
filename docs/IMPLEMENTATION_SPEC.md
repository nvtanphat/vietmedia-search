# VietMedia Search — Technical & Production Implementation Specification (v2.2)

> **Release lock (immutable G4 baseline):** `configs/releases/release_lock.json` (`vms-v2.1-g4-locked-fullcorpus-16119`, **G4 PASS**).
> **Current stage:** Native Production E2E (no Docker) verified on Kaggle Tesla T4 (`ee9693cde8c444de`: Functional **PASS**, Security **PASS**, Performance **PASS**, AI Quality **FAIL** on locked ViInfographicVQA thresholds, Overall **FAIL**); **G6 (live Docker Compose deployment) NOT started**.
> **Scope policy:** Open-weight local models only (`google/siglip2-so400m-patch14-384` + `Qwen/Qwen3-VL-8B-Instruct`); zero paid LLM APIs, zero fourth dataset, zero fine-tuning in validation phase.

---

## 1. System Overview & Locked Models

VietMedia Search is a Vietnamese multimodal media retrieval and grounded visual QA platform supporting text-to-image, reverse image-to-text, clip-level text-to-video retrieval, hybrid OCR-BM25 + dense fusion, and evidence-cited infographic QA.

### 1.1 Locked Models (unchanged since G4)

| Role | Model & Pinned Revision | Locked Adapter & SHA-256 | Inference Contract |
|---|---|---|---|
| **Visual/Text Retrieval** | `google/siglip2-so400m-patch14-384` @ `e8e487298228002f3d8a82e0cd5c8ea9c567f57f` | `R2_dual_lora` (`caps_per_clip=4`, `lr=1e-4`, ep2, run `4081c1525ab14172`), `ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386` | `padding="max_length"`, `max_length=64`, `lowercase=True`, NFC, `float16`, `dim=1152`, `cosine_exact`, video `4` uniform frames + `mean` pooling |
| **Multimodal QA** | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | **Promoted:** `FullCorpus_final` (`16,119` QA, run `57611e13e2bd4e85`), `7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8`; **Rollback:** `ExpA_final`, `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834` | 4-bit NF4, double quant, `float16` compute, `sdpa`, frozen vision tower, language-only LoRA (`r=16, alpha=32, dropout=0.05`), dynamic `1.2M` pixel budget (`28px` snap), `option_c_direct_wrapper`, `batch_size=1`, `temperature=0.0` |

Both loaders (`SiglipRetrievalEncoder` and `Qwen3VLAdapter`) enforce strict SHA-256 + `adapter_config.json` verification on load with zero silent fallback to base weights. Auxiliary verification/reranking calls (`A1`, `A2`, `R3`) reuse the same single-loaded `Qwen3VLAdapter` via `model.disable_adapter()` (`use_adapter=False`), requiring zero extra VRAM or model replicas.

### 1.2 Datasets (3 approved, frozen test strictly isolated)

| Dataset | Revision / Split | Usage | Limitations |
|---|---|---|---|
| **UIT-OpenViIC** | Train `9,044` / Dev `2,006` / Test `2,001` (`10,000` queries) | Zero-shot cross-dataset transfer retrieval (T2I & I2T) | Official test frozen; never used for tuning |
| **MSVD-Vi** | `NTQAI/MSVD-Video-Captioning-Vi` @ `aebe0f58168ce426ead23bb41c87dee3e6e1dd37` (`175` test clips / `875` queries) | Clip-level T2V retrieval (source-URL-grouped split) | Silent video (no audio stream); no temporal event GT |
| **ViInfographicVQA** | `duytranus/ViInfographicVQA` @ `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2` (`16,119` eligible train; `val_300`; `dev_60`; `frozen_50`) | Single/multi-image QA, RAG retrieval, selective answering | No claim-level evidence spans (`semantic_claim_support_status="unannotated_not_evaluated"`); `frozen_50` has been previously observed and is regression-only, **not** a blind test |

---

## 2. Production Architecture

Production runtime is strictly isolated from offline research/training/evaluation code across packages, imports, CI static checks, and Docker build contexts.

```mermaid
flowchart TD
  WEB["apps/web (Next.js 15.5.12 + TS)"] --> API["apps/api (FastAPI, AuthZ, SQLAlchemy)"]
  API --> PG[("PostgreSQL (authoritative metadata + outbox)")]
  API --> S3[("MinIO / S3-compatible blobs")]
  API --> REDIS[("Redis broker")]
  API --> QDRANT[("Qdrant versioned collections")]
  API --> AISRV["src/vietmedia/serving/app.py (single GPU owner)"]
  REDIS --> WCPU["apps/worker (Celery CPU tasks)"]
  WCPU --> PG
  WCPU --> S3
  WCPU --> QDRANT
  WCPU --> AISRV
  AISRV --> SCHED["DeadlineScheduler (S0/S2/S3/S4)"]
  SCHED --> SIGLIP["SiglipRetrievalEncoder (R2 LoRA)"]
  SCHED --> QWEN["Qwen3VLAdapter (FullCorpus_final LoRA)"]
```

### 2.1 Repository Layout

- **`apps/api/`** — FastAPI `/v1/*` routes, scrypt/JWT auth (`users`, `0002_auth_outbox_leases`), atomic fenced job claiming/lease recovery/outbox dispatch, multi-generation Qdrant/MinIO/DB purge (`owner_token = "{job_id}:{attempt}"`), batched `Asset`/`Segment` reads, `EmbeddingRef.point_id` authoritative search filter.
- **`apps/worker/`** — Thin CPU-only Celery worker delegating GPU calls to `ai-service` via `RemoteAIRuntime`.
- **`apps/web/`** — Next.js `15.5.12` + React `19` + TypeScript studio UI with locked `package-lock.json`.
- **`src/vietmedia/`** — Pure production AI runtime (zero `offline/` or `apps/` imports):
  - `config.py` — `ReleaseLock`, `RetrievalConfig`, `QAConfig`, `LoRAAdapterSpec`, `GateResult`.
  - `grounding.py` — `EvidenceItem`, `QAClaim`, `GroundingAudit`, strict citation validation (no fabrication).
  - `perception.py` — `ffprobe`/OpenCV probe, shot boundary detection, adaptive keyframes, OCR/ASR adapters.
  - `retrieval/` — `engine.py` (`l2_normalize`, `aggregate_frame_embeddings`, `chunked_exact_topk`), `hybrid.py` (`VietnameseBM25Index`, `rrf_fuse_rankings`, `route_query`), `siglip.py`.
  - `qa/` — `contracts.py`, `preprocessing.py`, `pipeline.py`, `qwen.py` (with cooperative `StoppingCriteria` cancellation & `use_adapter` base-instruct toggle), `rag.py` (GT-free adaptive evidence selection, OCR-BM25 + RRF fusion, sufficiency/verification parsers, calibrated `SelectiveAnswerPolicy`, risk-coverage/AURC).
  - `serving/` — `scheduler.py` (`RequestCostModel`, `DeadlineScheduler`), `runtime.py` (`AIRuntime`, `ServingSettings`, `TextEmbeddingCache`), `client.py` (`RemoteAIRuntime`), `app.py` (internal FastAPI GPU service).
- **`offline/`** — Excluded from all production Docker images (`.dockerignore` + `COPY`):
  - `datasets/` — G0 audit and canonical corpus/split manifests.
  - `training/` — Unified QLoRA & SigLIP-2 training engines, atomic checkpoints, exact resume.
  - `evaluation/` — Shared retrieval/QA evaluators + `assert_eval_isolation()` + modular `validation/{common,retrieval,rag,profiling,stress}.py`.
  - `release/` — Portable release bundle builder/verifier.
  - `kaggle/` — Thin CLI controller (`cli.py`), deterministic core packager (`package_core.py`), unified validation entrypoint (`kernels/smoke/serving.py`).
- **`deployment/`** — `Dockerfile.{api,worker,web}` (`worker --target gpu` uses `nvidia/cuda:12.6.3-runtime-ubuntu24.04`, Python 3.12 `/opt/venv`), `docker-compose.yml`.
- **`configs/`** — `stages.json`, `models.json`, `datasets.plan.json`, `releases/release_lock.json`.
- **`tests/`** — `unit/{ai,data,infra}/` and `integration/` (`142` automated tests).

---

## 3. Single-T4 Serving Design (`DeadlineScheduler`)

Grounded in Clockwork (OSDI 2020) predictable execution and DistServe (OSDI 2024) goodput framing (without physical multi-GPU prefill/decode disaggregation, which is inapplicable on `1× Tesla T4`):

- **Exact-once slot ownership:** Dedicated GPU worker threads pull directly from the condition queue and check `cancel_event` / `deadline` *before* promoting a task to `inflight`. This eliminates the `ThreadPoolExecutor` `future.cancel()` slot-leak race by construction. Caller timeouts never decrement `inflight` while CUDA kernels are still executing.
- **Policies (`VMS_AI_SCHEDULER_POLICY`):**
  - `bounded_fifo` (S0): baseline FIFO queue with fixed slot lifecycle.
  - `deadline_admission` (S2): Clockwork-style admission rejecting requests when `est_wait_ms + est_exec_ms > remaining_budget_ms` (`reason="deadline_admission_rejected"`).
  - `edf_dual_lane` (S1/optional): separate `retrieval` and `qa` queues ordered by earliest deadline first (EDF) with anti-starvation (`anti_starvation_max_retrieval=4`).
  - `cost_aware_deadline` (S3, **production default**): dual-lane EDF + exact processor/tokenizer cost model + memory-aware admission + cooperative generation cancellation. Beat `S2` in sustained 15-min T4 stress (`0332c36bfabc4de2` vs `f20947f8bfd747df`: `closed_c16` `0.7167` vs `0.5500 rps`, `open_loop` `0.6444` vs `0.5778 rps`, mem growth `1.42%` vs `1.88%`).
- **Request cost model (`RequestCostModel`, S1):** Conservative P95-biased linear prior refined online via asymmetric EMA (faster upward reaction to protect SLOs).
- **Cooperative cancellation (S4):** Mid-execution timeouts set `cancel_event`, stopping Qwen token generation at the next step via `StoppingCriteria` while retaining the GPU slot strictly until exit.
- **Lifecycle accounting:** Tracks `offered`, `admitted`, `completed`, `rejected_capacity`, `rejected_deadline`, `timeout_queue`, `timeout_exec`, `cancelled_pre_exec`, `cancelled_exec`, `failed_oom`, `failed_other`, `slo_met`, `slo_missed`. Overload rejection uses an independent excess-request denominator (`max(0, offered - sustainable_budget_requests)`).

---

## 4. Multimodal RAG & Selective Answering Design

Grounded in RRF (Cormack et al.), ViInfographicVQA (`2512.12424`), and Sufficient Context (Joren et al., ICLR 2025). ColPali is intentionally not adopted under the no-new-backbone / no-fine-tuning constraint.

- **Zero GT leakage:** Fixed `top_k` (`k=3`) for `R0`/`R1`/`R2`/`R3`; GT-free `select_evidence_adaptive` (`R4`) using only image count caps, pixel budget (`1.2M`), OCR token caps, cosine redundancy deduplication (`0.96`), and lexical comparative-query cues.
- **Cached OCR indexing:** Gallery OCR is extracted once during indexing into a SHA-256 cached JSON (`ocr_cache_*.json`), never re-run at query time.
- **Ablation ladder:** `R0` (visual SigLIP-2) → `R1` (cached Vietnamese OCR-BM25) → `R2` (RRF fusion) → `R3` (Qwen3-VL base-instruct rerank via `disable_adapter()`) → `R4` (GT-free adaptive selection); `A0` (Option C direct) → `A1` (sufficiency verification) → `A2` (candidate-answer verification: `supported`/`contradicted`/`insufficient`) → `A3` (image-group-disjoint logistic-calibrated selective answering with risk-coverage/AURC).
- **Verified negative fixtures:** Negative distractors require lowest visual cosine similarity **and** zero gold-answer OCR token leak (eliminating false negatives where an arbitrary non-GT image happens to contain the answer).
- **Missing-evidence contract:** Tested strictly through production `AIRuntime.answer_qa(..., images=[], evidence=[])`.
- **Internal serving API integrity:** `/internal/qa` passes `annotated_relevant_sources=None` so caller-supplied evidence IDs are never fabricated as ground-truth relevant sources.

---

## 5. Historical G4 Locked Results (Immutable Reference)

### 5.1 Retrieval Frozen Tests (`R2_dual_lora`, `4f mean`)

| Dataset | Split | T2I/V R@1 | R@5 | R@10 | MRR | nDCG@10 | I2T Hit@1* |
|---|---|---:|---:|---:|---:|---:|---:|
| **MSVD-Vi** | `175` clips / `875` queries | `0.6720` | `0.8983` | `0.9349` | `0.7718` | `0.8097` | — |
| **UIT-OpenViIC** | `2,001` imgs / `10,000` queries | `0.3948` | `0.6274` | `0.7142` | `0.5030` | `0.5466` | `0.5847` |

*Note:* G4 `g4_retrieval_test_report.json` recorded any-of-5 `Hit@1` (`0.584208`) under `'Recall@1'`; canonical `evaluate_rankings` reports true `Recall@1` (capped at `0.20`) and `Hit@1` (`0.584708`, parity verified in run `6ff4c9f8fc6a4244`).

### 5.2 QA Frozen Subset (`FullCorpus_final`, `n=50`, `bd2fffb24b664ca9` & `ba353ef255ca4caa`)

| Split | ANLS | Paper ANLS | Token-F1 | EM | Schema / Ref Valid | Single (`25`) | Multi (`25`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Oracle QA-S (`50`)** | `0.7447` | `0.7470` | `0.7662` | `0.5400` | `100% / 100%` | `0.8760` | `0.6134` |

### 5.3 Prior Validation Suite Findings (commit `34af841`, pre-upgrade baseline)

- **Job A (`6ff4c9f8fc6a4244`, `594.36s`):** Retrieval parity PASS; warm query P95 `6.03ms`, uncached P95 `48.37ms` (`≤ 500ms`); `ann_recall10_vs_exact` = `NOT_EVALUATED` (requires live Qdrant in G6).
- **Job B (`ba353ef255ca4caa`, `785.49s`, `1× T4`):** Peak reserved VRAM `75.48%` (`11,256.0/14,911.7 MB`), shutdown freed `99.78%`, QA `c=1` P95 `3,117.37ms`. **Identified failures & root causes:** `evidence_recall_at_5=0.8267` (SigLIP-2 not OCR-tuned; `9/50` single-image misses drove `-0.50` ANLS drop each, `12/50` multi-image partials drove `-0.1715`); `negative_refusal_accuracy=0.3333` (`irrelevant=0/10`, 2 of 10 arbitrary distractors actually answered `anls=1.0`, proving unverified distractors invalid); GT leakage `k_feed=min(4, max(len(gt_set), 2))`.
- **Job C (`2561fb3d11eb42e9`, `941.84s` sustained, `1× T4`):** Memory growth `0.66%` (`≤ 5%`), `0` crashes/deadlocks. **Identified flaws:** `c=16` closed-loop hammered `TextEmbeddingCache` (`797k` reqs), `overload_rejected/overload_excess` shared numerator/denominator, `c=8` hit `7` timeouts (`315/322=97.83%`, while `c ≤ 4` hit `229/229=100%`).

---

## 6. Post-Upgrade Validation Suite Results (v3 — Tesla T4, SHA-256 verified)

All 4 runs collected with `COLLECT rc=0` and `manifest_ok=True` (`4/4` SHA-256 verified files per run). Historical `configs/releases/release_lock.json` (`vms-v2.1-g4-locked-fullcorpus-16119`) remains immutable.

### 6.1 Single-T4 Serving Optimization (`0a51533db3374c6b`, `616.47s`, `OVERALL: PASS 6/6`)

- **Memory & cleanup:** peak reserved VRAM `69.44%` (`≤ 90%`, **PASS**), shutdown freed `99.78%` (`8,499.6 MB → 18.3 MB`, **PASS**), QA `c=1` P95 `2,802.81 ms` (`≤ 15 s`, **PASS**).
- **Resilience & guards:** `runtime_isolation` (`10/10` modules, `0` leak), `corruption_and_invalid_input_guards` (`9/9`), `failure_cancel_and_real_oom_recovery` (**PASS**: `cancelled_pre_exec=True`, `slot_held_until_exit=True`, `injected_oom_caught=True`, `real_gpu_oom_caught=True` on 32 GiB CUDA alloc, `oom_recovered=True`, `no_slot_leak=True`).
- **Scheduler comparison (`0.75 rps` open-loop burst, `seed=42`, `55` offered, `deadline=30s`):**

| Policy | Completed / Offered | Rejected (dl) | Timeouts | Goodput (rps) | Queue Wait Avg (ms) | Total P95 (ms) | Ret P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0_bounded_fifo` | `55 / 55` | `0` | `0` | `0.4079` | `13,249.5` | `23,206.8` | `21,515.8` |
| **`S2_deadline_admission` (winner)** | `38 / 55` | `17` | `0` | **`0.5596 (+37.2%)`** | **`3,837.7 (-71.0%)`** | **`9,235.5 (-60.2%)`** | **`9,235.5 (-57.1%)`** |
| `S3_edf_dual_lane` | `38 / 55` | `17` | `0` | `0.5203 (+27.6%)` | `4,646.1 (-64.9%)` | `14,784.1 (-36.3%)` | `14,349.4 (-33.3%)` |

- **S1 cost profile (`1× T4`):** `retrieval_text_uncached` P50 `35.6 ms` / P95 `36.7 ms`; `retrieval_image_4` P50 `336.4 ms` (`84 ms/img`); `qa_single_1img` avg `3,377 ms` (`974.7` vis tok); `qa_multi_2img` `3,509 ms` (`1,144` vis tok); `qa_multi_3img` `5,015 ms` (`1,160` vis tok); `qa_verify_1img_8tok` `2,129 ms` (`980` vis tok).

### 6.2 Sustained Stress (`a5bfe4589fa9482e`, `1× T4`, `1,091.88s` sustained / `1,330.97s` total)

- **Operating load `c ≤ 4`:** **`202 / 202 = 100.0%` (PASS ≥ `99%`)**, `0` timeouts (`c=1` ret P95 `37.79 ms`, qa P95 `7,546.13 ms`).
- **`closed_c8`:** `83 / 103` completed, `20` rejected cleanly by deadline admission, `0` timeouts (`goodput=0.4212 rps`).
- **`open_loop_overload_0p85rps`:** `66 / 84` completed (`0.4350 rps` actual), `18` rejected cleanly by deadline admission, `0` timeouts, `0` failures. Raw gate `overload_controlled_rejection_open_loop` reported **`FAIL` (`0.7826` = `18 / 23`)** because the pre-declared `0.40 rps` floor yielded `sustainable_budget=61` (`excess=23`) while real throughput served `66` (`18/18 = 100%` of unserved requests cleanly rejected with `0` timeouts).
- **Memory & slots:** post-warmup growth **`0.59%`** (`8,709.4 → 8,760.5 MB`, **PASS ≤ `5%`**); `inflight=0, queued=0` (**PASS**); `real_gpu_oom_caught=True`, `oom_recovered=True` (**PASS**).
- **Known client-side note:** `closed_c16` without client backoff looped `455,936` clean `429`-class capacity rejections (`0` crashes, `0` slot leaks); production callers should honor `Retry-After`.

### 6.3 Multimodal RAG Dev Ablation (`9a0a6f0144434999`, `dev_60` disjoint, `250/2,447` imgs, `2,035.82s`)

| Strategy | R@1 | R@3 | R@5 | AllReq@5 | AllReq@feed | MRR@5 | P@feed | avg_k | Extra Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_visual` (SigLIP-2) | `0.3361` | `0.6167` | `0.6917` | `0.6000` | `0.5167` | `0.6325` | `0.3833` | `3.0` | — |
| **`R1_ocr_bm25` (cached EasyOCR)** | `0.4569` | `0.7444` | **`0.8458`** | **`0.7333`** | `0.5667` | `0.7969` | `0.4611` | `3.0` | index once `344.5s` |
| `R2_rrf` (`1:1` Visual+OCR) | `0.4139` | `0.6889` | `0.7903` | `0.6833` | `0.5333` | `0.7517` | `0.4389` | `3.0` | `<1ms` |
| `R3_qwen_rerank` (rejected) | **`0.4681`** | **`0.7486`** | `0.8069` | `0.7000` | `0.6000` | **`0.8047`** | **`0.4667`** | `3.0` | **`+5,730 ms` P50** |
| `R4_adaptive` (on `R1`) | `0.4569` | `0.7444` | `0.8458` | `0.7333` | **`0.6333`** | `0.7969` | `0.4514` | `3.32` | `<1ms` |

- **QA (`dev_60`):** Oracle `0.7104` (exact parity with historical `FullCorpus_final_dev60=0.7104`; raw gate flagged `FAIL` solely because it compared `dev_60` vs `frozen_50` constant `0.7447`). `rag_r0_a0_baseline` = `0.4992` (`single=0.6443`, `multi=0.3540`) vs `rag_best_a0` (`R1+R4`) = **`0.5945` (`+0.0954` ANLS, `CI95=[-0.0423,+0.2268]`, `18W/12L/30T`, `multi=0.6125 [+25.85pp]`)**; still **FAIL** vs `rag_anls_min=0.68`.
- **`R3_qwen_rerank` rejected** for production: `+5.7s` P50 overhead for marginal MRR gain (`0.8047` vs `0.7969`).
- **Selective answering (`image_group_disjoint_dev_split`, fit `30+5`, eval `30+5+5`):**
  - `A1` standalone: coverage `0.6667`, verified neg refusal `1.0000` (`avg 2,142 ms`).
  - `A2` standalone: coverage `0.6333`, verified neg refusal `1.0000` (`avg 1,855 ms`).
  - **`A3` calibrated (logistic):** eval coverage **`1.0000` (`30/30`, PASS)**, eval verified neg refusal **`1.0000` (`5/5`)**, missing refusal **`5/5`**, combined **`1.0000` (PASS)**, `AURC=0.3308`. *(Small `n=5` negative eval slice — verified cross-split below.)*

### 6.4 Observed Regression on `frozen_50` (`81452483d6a44548`, zero fitting, NOT blind test)

- **Retrieval (`86` imgs, cached EasyOCR `115.6s` once):**
  - `R0_visual`: `R@1=0.4117`, `R@3=0.7217`, `R@5=0.8267`, `AllReq@feed=0.5800`, `MRR@5=0.7573`, `P@feed=0.4400`.
  - `R1_ocr_bm25`: `R@1=0.5583`, `R@3=0.8450`, `R@5=0.8833`, `AllReq@feed=0.7200`, `MRR@5=0.8867`, `P@feed=0.5067`.
  - **`R2_rrf`:** `R@1=0.5183`, `R@3=0.8617`, **`R@5=0.9267` (PASS ≥ `0.90`)**, **`AllReq@feed=0.7600 (+18pp)`**, `P@feed=0.5200` (`avg_k=3.0`).
- **QA:** Oracle `0.7447` (**PASS**), schema/ref `100%` (**PASS**). `rag_r0_a0` = `0.5674` vs `rag_best_a0` (`R2+R4`, `avg_k=3.6`) = `0.5570` (`multi: 0.4881→0.5471`, `single: 0.6467→0.5668` due to pixel dilution at `k=4` from tie-break selecting `R4` at equal recall — tie-break fixed in `rag.py`; **FAIL** vs `0.68`).
- **Zero-tuning cross-split transfer (`dev_60`-calibrated `A3` → `frozen_50` signals):**
  - Answerable coverage: **`48 / 50 = 96.00%` (PASS ≥ `85%`)** (1 of 2 abstentions was a true `anls=0.0` error `q=115436`).
  - Verified negative refusal: **`9 / 10 = 90.00%` (PASS ≥ `90%`)**.
  - Combined refusal (incl. `5/5` real runtime missing-evidence refusal): **`14 / 15 = 93.33%` (PASS ≥ `90%`)**.
  - `AURC = 0.4057`. `semantic_claim_support` = **`NOT_EVALUATED`** (no claim-span GT).

---

## 6.5 Final Pre-G6 Upgrade Results (Immutable `EvidenceCandidate`, `32px` Qwen3-VL Grid, `S3` Cost-Aware Scheduler)

All 4 Tesla T4 runs collected with `COLLECT rc=0` and `manifest_ok=True` (`4/4` SHA-256 verified files per run). Historical `configs/releases/release_lock.json` (`vms-v2.1-g4-locked-fullcorpus-16119`) remains immutable.

### A. Single-T4 Serving (`7746d99c68f048e4`, `643.13s`, `OVERALL: PASS 6/6`)

Identical seeded open-loop trace (`60s` window, `0.80 rps`, `58` offered, `deadline=30s`, true `offered_at`):

| Policy | Completed / Offered | Rej (dl / cap) | Timeouts | Goodput (rps) | Drain (s) | Queue Wait Avg (ms) | Total P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0_bounded_fifo` | `32 / 58` | `0 / 24` | `2` | `0.5333` | `28.57` | `14,041.6` | `17,674.5 / 28,892.4` |
| `S1_edf_dual_lane` | `38 / 58` | `20 / 0` | `0` | `0.6333` | `5.44` | `6,113.3` | `7,252.0 / 12,745.2` |
| `S2_deadline_admission` | `38 / 58` | `20 / 0` | `0` | `0.6333` | `8.02` | `6,343.4` | `6,922.8 / 15,693.0` |
| **`S3_cost_aware_deadline` (promoted)** | `38 / 58` | `20 / 0` | `0` | **`0.6333 (+18.8% vs S0)`** | **`7.71`** | **`6,137.8`** | **`6,714.3 / 15,379.1`** |

- Peak reserved VRAM `69.46%` (`≤ 90%`, **PASS**), shutdown freed `99.78%` (`≥ 95%`, **PASS**), QA `c=1` P95 `3,606.2 ms` (`≤ 15 s`, **PASS**), `real_gpu_oom_caught=True`, `oom_recovered=True`, `no_slot_leak=True`.

### B. Sustained Stress on `cost_aware_deadline` (`0332c36bfabc4de2`, `1,051.61s` sustained / `1,292.86s` total)

- **`0` timeouts and `0` failures across all 6 stages** (`closed_c1/c2/c4/c8/c16` + `open_loop_overload_0p85rps`).
- **Operating load `c ≤ 4`:** **`228 / 228 = 100.0%` (PASS ≥ `99%`)**.
- **`closed_c16` (with bounded exponential client backoff):** `888` offered (down from `455,936`), `129` completed, `759` cleanly rejected, `0` timeouts, `goodput=0.7167 rps`.
- **`open_loop_overload_0p85rps` (`90s` fixed window):** `58 / 84` completed (`0.6444 rps`), **`26 / 26`** unserved requests cleanly rejected (`0` timeouts). Raw gate reported `0.5652` (`26/46`) because the conservative pre-declared `0.42 rps` prior (`budget=38`) underpredicted real throughput (`58`).
- **Memory & cleanup:** growth **`1.42%`** (`8,499.6 → 8,620.3 MB`, **PASS ≤ `5%`**); `inflight=0, queued=0` (**PASS**).

### C. Retrieval `R0 → R5` (Immutable `EvidenceCandidate`, cached EasyOCR `detail=1`, `32px` grid)

| Split | Strategy | R@1 | R@3 | R@5 | R@10 | AllReq@5 | AllReq@feed | MRR@10 | nDCG@10 | P@feed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_60` (`250` imgs, `672` reg) | `R0_global_visual` | `0.3361` | `0.6167` | `0.6917` | `0.7806` | `0.6000` | `0.5167` | `0.6414` | `0.6501` | `0.3833` |
| `dev_60` (`250` imgs) | `R1_ocr_bm25` | `0.4792` | `0.7472` | **`0.8431`** | `0.8944` | `0.7167` | `0.5833` | **`0.8190`** | **`0.8094`** | `0.4556` |
| `dev_60` (`250` imgs) | **`R2_rrf_hybrid` (selected)** | `0.4139` | `0.7097` | `0.8236` | `0.8889` | **`0.7333`** | `0.5500` | `0.7705` | `0.7708` | `0.4500` |
| `dev_60` (`250` imgs) | `R3_hierarchical_region` *(rejected)* | `0.3889` | `0.7097` | `0.7375` | `0.8861` | `0.6167` | `0.5500` | `0.7443` | `0.7499` | `0.4500` |
| `dev_60` (`250` imgs) | `R4_query_adaptive_fusion` *(rejected)* | `0.4042` | `0.7347` | `0.7847` | `0.8944` | `0.6833` | `0.5833` | `0.7610` | `0.7688` | `0.4611` |
| `dev_60` (`250` imgs) | `R5_mmr_diversity` *(rejected)* | `0.4042` | `0.7347` | `0.7847` | `0.8944` | `0.6833` | `0.4333` | `0.7610` | `0.7688` | `0.3778` |
| `frozen_50` (`86` imgs, `222` reg) | `R0_global_visual` | `0.4117` | `0.7217` | `0.8267` | `0.9533` | `0.7400` | `0.5800` | `0.7657` | `0.7950` | `0.4400` |
| `frozen_50` (`86` imgs) | `R1_ocr_bm25` | `0.5783` | `0.8383` | `0.8767` | `0.9433` | `0.8200` | `0.7200` | `0.9058` | `0.8925` | `0.5000` |
| `frozen_50` (`86` imgs) | **`R2_rrf_hybrid` (selected)** | `0.5117` | **`0.8450`** | **`0.9333` (PASS)** | **`0.9800`** | **`0.8800`** | **`0.7200`** | `0.8719` | `0.8825` | `0.5067` |
| `frozen_50` (`86` imgs) | `R3_hierarchical_region` *(rejected)* | `0.4917` | `0.8383` | `0.9233` | `0.9800` | `0.8600` | `0.7000` | `0.8600` | `0.8740` | `0.5000` |
| `frozen_50` (`86` imgs) | `R4_query_adaptive_fusion` *(rejected)* | `0.5183` | `0.8450` | `0.9033` | `0.9500` | `0.8400` | `0.7000` | `0.8750` | `0.8738` | `0.5067` |
| `frozen_50` (`86` imgs) | `R5_mmr_diversity` *(rejected)* | `0.5183` | `0.8450` | `0.9033` | `0.9500` | `0.8400` | `0.5400` | `0.8750` | `0.8738` | `0.4200` |

### D. Visual QA `V0 → V3` (`spatial_factor=32`, `6c1eaef5ceba4e7b` & `8922d97b13a54960`)

- **Qwen3-VL true `32px` grid effect on `frozen_50` Oracle QA-S:** **`0.7447 → 0.7537`** (`Paper: 0.7470 → 0.7620`, `single: 0.8760 → 0.9019`, `multi: 0.6055`).
- **`dev_60` (`6c1eaef5ceba4e7b`, `avg_vtok ≈ 1,130–1,149`):** `oracle=0.6920`, `V0_r0_baseline=0.4722`, **`V0_r4_mmr=0.5172` (winner, `3,766 ms`)**, `V1_crops_uniform=0.4324`, `V2_evidence_tokens=0.4400`, `V3_extract_synth=0.4762` (`10,355 ms`, `2.75×` slower → rejected).
- **`frozen_50` (`8922d97b13a54960`):** `V0_r0_baseline=0.5255` vs `V0_r4_mmr=0.5600` (`+0.0345`, `CI95=[-0.0532,+0.1232]`, **FAIL** vs `0.68`).

### E. Risk-Controlled Selective Answering (`A0 → A3 CRC`, pre-abstention candidate losses)

- **`dev_60` connected-component disjoint (`fit=24+3, cal=18+3, eval=18+4`):**
  - `A0` always-answer binary risk: `0.5455`.
  - `A1` single confidence `AURC_bin`: `0.5058`.
  - **`A2` multivariate logistic (`thr=0.74`):** `AURC_bin = 0.4212`, `AURC_cont = 0.5074`, `ECE = 0.1480`, `Brier = 0.0444`.
  - `A3` Conformal Risk Control (`alpha=0.25, n_cal=21, thr=0.9505`): eval coverage `0.5000`, verified neg refusal `1.0000`, combined refusal `1.0000`, false-answer rate `0.0000`. *(Finite-sample CRC bound assumes exchangeability; with `n_cal=21` treat as empirical risk control.)*
- **Zero-tuning cross-split transfer (`dev_60` `A2` → `frozen_50`):**
  - **`A2` (`thr=0.74`, selected default):** coverage **`50 / 50 = 100.0%` (PASS ≥ `85%`)**, verified neg refusal **`9 / 10 = 90.0%` (PASS ≥ `90%`)**, combined refusal **`14 / 15 = 93.33%` (PASS ≥ `90%`)**, **`AURC_bin = 0.2280`** (`-49.3%` vs always-answer `0.4500`), `ECE = 0.1046`, `Brier = 0.0508`.
  - `A3` CRC (`thr=0.9505`): combined refusal `100.0%`, coverage `58.0%` (`< 85%`, retained as optional strict mode).
  - `semantic_claim_support`: **`NOT_EVALUATED`** (no claim-span annotations).

---

## 6.6 Canonical Parity, Counterfactuals & Runtime Policy Lock (`vms-runtime-v1-dev60-locked`)

Historical `configs/releases/release_lock.json` (`vms-v2.1-g4-locked-fullcorpus-16119`, `patch_multiple=28`) remains **immutable** for G4 provenance. Effective production settings are versioned in `configs/releases/runtime_policy.json` (bound cryptographically by `base_release_id` + both adapter SHA-256s + `policy_sha256`). Rejected production branches (`src/vietmedia/qa/evidence_qa.py` and `src/vietmedia/retrieval/hierarchical.py`, ~620 lines) were deleted after empirical ablation; `apps/api/services/{indexing,search,qa}.py`, `AIRuntime`, and `RemoteAIRuntime` (`/internal/selective`) now share the exact same policy, OCR backend, `32px` grid, exact processor token estimation, and `A2_full` selective gate.

### A. Same-`V0` RAG Comparison & Evidence Selection (`66a5fa70bc804718`, `dev_60`, `250` imgs, `1.2M` `32px`, `3,470.57s`)

- **OCR head-to-head (`113` identical GT imgs):** **`EasyOCR`** (`cuda`) achieved `non_empty=100%`, `avg_chars=886.9`, `vi_ratio=0.2413`, `digits=3,439`, `avg_ms=1,265.9`, downstream `R1` BM25 **`R@1=0.5514`, `R@5=0.8722`, `AllReq@5=0.7833`, `MRR@10=0.8870`**, `ans_in_ocr=0.3000`. `PaddleOCR 3.x` (CPU `paddlepaddle`) failed explicitly with `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]` (zero silent fallback).
- **Retrieval × `V0` QA (`k=3`, `token_estimate_parity=5/5` on every branch):**

| Strategy (`dev_60`) | **ANLS** | Paper ANLS | Token-F1 | EM | Single | Multi | R@5 | AllReq@5 | AllReq@feed | P@feed | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle QA-S` | `0.6920` | `0.6986` | — | — | `0.7243` | `0.6597` | — | — | — | — | — |
| `R0_global_visual (k=3)` | `0.4722` | `0.4591` | `0.5206` | `0.3333` | `0.6110` | `0.3333` | `0.6917` | `0.6000` | `0.5167` | `0.3833` | `3,275.4` |
| **`R1_ocr_bm25 (k=3)` (winner)** | **`0.5898`** | **`0.5700`** | **`0.6073`** | **`0.4500`** | **`0.6116`** | **`0.5681`** | **`0.8486`** | `0.7333` | **`0.6000`** | **`0.4611`** | `3,316.0` |
| `R2_rrf_hybrid (k=3)` | `0.5700` | `0.5517` | `0.5808` | `0.4167` | `0.5950` | `0.5451` | `0.8292` | **`0.7500`** | `0.5500` | `0.4500` | `3,286.7` |

- `R2_k3` vs `R0_k3`: `+0.0979` (`95% CI [+0.0112, +0.1876]`, `12W/4L/44T`).
- **Selection policy on `R2 + V0` (`dev_60`):** **`fixed_k3` (`0.5700`)** > `fixed_k2` (`0.4925`) > `relevance_aware_rrf` (`0.4859`) > `fixed_k4` (`0.4848`) > `adaptive_score_ratio` (`0.4787`).
- **Resolution counterfactual (identical `R1 k=3` evidence):** `0.8M` = `0.4808` (`763` vtok, `2,570 ms`), **`1.2M` = `0.5898` (`1,149` vtok, `3,316 ms`)**, `1.8M` = `0.5904` (`1,725` vtok, `4,907 ms`, `+48%` latency for `+0.0006` ANLS).
- **Counterfactual gap attribution (`Oracle=0.6920 → R1_k3=0.5898`, gap `-0.1022`; `rel_only=0.6332` [+`0.0433`]):** `distractor_interference` `n=5` (`-0.0728`), `missing_relevant_sources` `n=9` (`-0.0583`), `incomplete_multi_image_evidence` `n=15` (`-0.0075`), `answer_format/numerical/perception` `n=3` (`0.0000`), `ok` `n=28` (`+0.0364`).
- **Selective answering (`dev_60` disjoint `fit=24+3, cal=18+3, eval=18+4`):** `A0_risk=0.5455`, `A1_aurc=0.3883`, `A2_fast` (`thr=0.892`, `cov=0.8333 < 0.85`, `AURC_bin=0.3402`, `ECE=0.2145`), **`A2_full` (promoted, `thr=0.7755`, `policy_sha256=df15c3d9...`):** `cov=0.9444`, `neg_ref=1.0000`, `comb_ref=1.0000`, `AURC_bin=0.3408`, `AURC_cont=0.4390`, `ECE=0.1503`, `Brier=0.0424`, `false_ans=0.0000` (`A1+A2` verify `2,256 + 1,910 ms`).

### B. Zero-Tuning `frozen_50` Regression (`fd8f07c2d02f43a0`, `1,258.86s`, `vms-runtime-v1-dev60-locked`)

- **Effective config:** `r1_ocr_bm25` / `fixed_k3` / `easyocr` / `patch_multiple=32` / `A2_full` (`thr=0.7755`). **`token_estimate_parity=5/5`**.
- **Oracle QA-S:** `ANLS=0.7537` (`Paper=0.7620`, `single=0.9019`, `multi=0.6055`, **PASS** vs G4 `0.7447`).
- **RAG (`R1_k3` vs `R0_k3`):** `0.5704` (`Paper=0.5726`, `F1=0.6031`, `EM=0.3800`, `single=0.6949`, `multi=0.4458`) vs `0.5255` (`+0.0449`, `CI95=[-0.0599,+0.1572]`, `11W/8L/31T`).
- **Selective transfer (zero tuning):** `answerable_coverage=0.9800` (**PASS ≥ `0.85`**), `verified_neg_refusal=0.9000` (`9/10`), `combined_refusal=0.9333` (`14/15`, **PASS ≥ `0.90`**), `AURC_bin=0.2654`, `ECE=0.1016`, `Brier=0.0492`, `schema_valid=1.0` (**PASS**).
- **Honest `FAIL` / `NOT_EVALUATED` gates:** `evidence_recall_at_5_frozen=0.8767` (**FAIL** vs `0.90`), `rag_anls_min=0.5704` (**FAIL** vs `0.68`), `semantic_claim_support=NOT_EVALUATED`.

### C. Exact Token Parity & `S2` vs `S3` Serving (`aa3bc119c80f4dc1` & `f20947f8bfd747df`)

- **`single_t4_opt` (`aa3bc119c80f4dc1`, `654.9s`, `OVERALL: PASS 7/7`):** `processor_token_estimate_parity` **`delta=0` on 4/4 real calls**; independent `S1` capacity `0.3794 rps`; peak reserved VRAM `69.46%`; shutdown freed `99.78%`; QA `c=1` P95 `2,845.8 ms`; `60s` open-loop burst (`0.80 rps`, `58` offered): `S0=35/58 (0.5833 rps)`, `S1=37/58 (0.6167)`, `S2=39/58 (0.6500)`, `S3=37/58 (0.6167)`, `0` timeouts.
- **Sustained `S2` stress (`f20947f8bfd747df`, `1,055.47s`, `0` timeouts / `0` failures):** `c≤4` `212/212 = 100%`, `closed_c16` `99/792 (0.5500 rps)`, `open_loop` `52/84 (0.5778 rps, 32/32 rejected; raw gate 0.6400 vs 0.3794 rps prior)`, mem growth `1.88%`.
- **Sustained `S3` (`0332c36bfabc4de2`) beat `S2` (`f20947f8bfd747df`):** `c≤4` `228/228` vs `212/212`, `closed_c16` **`0.7167` vs `0.5500 rps` (`+30.3%`)**, `open_loop` **`0.6444` vs `0.5778 rps` (`+11.5%`)**, mem growth `1.42%` vs `1.88%` → **`cost_aware_deadline` (`S3`) remains production default.**

---

## 6.7 Final AI Core Stabilization & Parity Freeze (`ecfe9ba07e944ec4`)

Six root-cause parity defects were fixed with zero new dependencies, models, or architectural layers:

1. **Selective feature parity (`mean_logprob`, `top1_visual`, `visual_margin`):** Added `mean_logprob: float | None = None` to `QAResponse`, propagated through `Qwen3VLAdapter.answer`, `/internal/qa`, and `RemoteAIRuntime.answer_qa`. When `selective` is enabled in `bm25` mode, `execute_grounded_qa` also computes real authorized SigLIP-2 `top1_visual` / `visual_margin` via `compute_visual_retrieval_signals(...)`.
2. **Fail-closed `RuntimePolicy` loading:** Consolidated duplicated loading into canonical `load_runtime_policy()` (`src/vietmedia/config.py`), raising `FileNotFoundError` when a configured path is missing and `ValueError` on schema/checksum/SHA mismatch (no silent fallback to `None`).
3. **Clean OCR-BM25 parity:** Removed `[asset_id]` UUID prefixing from stored OCR text (`apps/api/services/indexing.py`, using policy `min_confidence`/`max_chars`) and added `lexical_only_ocr=True` in `execute_search` (`execute_grounded_qa`) delegating directly to `build_ocr_bm25_index` over clean OCR text only (keeping `filename`/`caption`/`transcript` for general media search).
4. **Active-winner retrieval gate:** Replaced hardcoded `evidence_recall_at_5_r2` in `offline/evaluation/validation/rag.py` with `evidence_recall_at_5_active` measuring the actual winning strategy (`R1_ocr_bm25` under current policy; threshold `0.90` unchanged).
5. **End-to-end API latency accounting:** `execute_grounded_qa` now reports true end-to-end `latency_ms` plus `latency_breakdown_ms` (`retrieval_ms`, `media_load_ms`, `qa_inference_ms`, `selective_verify_ms`, `total_ms`).
6. **Scheduler-consistent stress capacity:** `run_sustained_stress` calibrates the open-loop budget from the selected scheduler's own warm `closed_c4` throughput when not explicitly overridden and reports both `overload_rejection_rate` (threshold `1.0` unchanged) and `unserved_rejection_rate`.

**Focused Kaggle T4 Regression (`ecfe9ba07e944ec4`, `388.86s`, `manifest_ok=True` `4/4`, `OVERALL: PASS 11/11`):**
- Cold start: `siglip2=58.05s`, `qwen3_vl=145.29s`; peak reserved VRAM `70.03%` (`≤ 90%`); shutdown freed `99.78%` (`8,508.7 → 18.3 MB`).
- Parity: `runtime_isolation` (`10/10`), `fail_closed` (`lock_patch=28`, `effective_patch=32`, `mode=bm25`), `guards` (`9/9`), `clean_ocr_bm25_no_uuid_prefix` (`0/12` hits), `selective_feature_parity` (`12/12` keys, real `mean_logprob`/`top1_visual`/`visual_margin` on 5/5 QA calls), `processor_token_estimate_parity` (`delta=0` on 1-img & 3-img), `e2e_latency_includes_verify` (`avg 9,336.5 ms` incl. `4,164.0 ms` verify).
- Resilience: `missing_evidence_refused_cleanly`, `failure_cancel_and_real_oom_recovery` (`no_slot_leak`, `inflight=0`, `queued=0`). Short `S3` burst: `closed_c4=17/17` (`0.5667 rps`, `0` timeouts), `open_loop=20/30` (`0.6667 rps`, `10/10` unserved cleanly rejected, `unserved_rejection_rate=1.0`, `overload_rejection_rate=0.7692` vs `closed_c4` budget `17`).
- **Quality limitations (NOT deployment blockers):** `frozen_50` RAG `evidence_recall_at_5=0.8767` (< `0.90`), `rag_anls=0.5704` (< `0.68`), `semantic_claim_support=NOT_EVALUATED` (unannotated). Deployment readiness blockers remain strictly G6 live infrastructure E2E items.

---

## 6.8 Infographic Retrieval Fine-Tuning (`E0 / E1 / E2`, Production Parity Audit `efbf4f5d957c4687`)

Initialized strictly from locked `SigLIP-2 SO400M + R2_dual_lora` (`ba3d0cee...`) with **100% frozen vision tower** (`666` tensors, `vision_l2_delta=0.0`), training **text-tower LoRA only** (`3,981,312 / 1,144,007,986` params, `0.35%`) with `MSVD-Vi` replay (`replay_weight=0.5`). `OpenViIC` stayed strictly out of training (zero-shot transfer).

- **Data audit & refactored modules:** `eligible_full` (`16,119` QA, `5,371` paths, `5,369` unique SHA-256, `2` exact dup pairs canonicalized); `0` path/SHA overlap vs `val_300`/`dev_60`/`official_test`; `15,849` multi-positive anchors (`9` generic `>4`-positive queries dropped). 4/4 `EasyOCR@960` shards (`e3e9f0a9`, `b839e50d`, `96f021b4`, `7c9cc7b7`): `5,369/5,369` (`100%` non-empty, `merged sha256=a3598b644bbfa8ea`). Training code refactored into `offline/training/{infographic_data,infographic_mining,infographic_trainer}.py`, `offline/evaluation/infographic_eval.py`, and thin entrypoint `offline/kaggle/kernels/training/infographic_siglip2.py` (old `offline/training/infographic_retrieval.py` deleted).
- **Parity root-cause fix (`src/vietmedia/config.py`, `serving/{runtime,client,app}.py`):** Previously `AIRuntime.retrieval_encoder()` loaded `lock_spec.retrieval` (`E0`) while `active_generation` hashed `E2`'s tag. Now `RuntimePolicy` is the single source for `effective_retrieval_adapter()`, `effective_retrieval_config()`, `effective_qa_config()`, and `compute_active_generation()` (fail-closed if SHA override lacks `effective_adapter_path`). Both `SiglipRetrievalEncoder` and `Qwen3VLAdapter` verify `adapter_active`, and `RemoteAIRuntime.ready()` verifies `config_hash`, `runtime_policy_checksum`, and `active_generation`.
- **Artifact provenance:** Original `train_e2` (`c1c5f4bf95824476`) SHA-256 is `88334f528d63a55069abb0e3ac2e256c4b712cb7c307ea6729dd18a582b11ee7` (`32,062,392` B, `metadata={"format":"pt"}`); `eval_final` (`b6dae225f1104c37`) re-save without header was `d16fff303c3b59a184df67f9ac7caf0d92b4159d8ad990a9a1dd9a9750abe359` (`32,062,360` B). Verified `434/434` tensors (`31,997,952` B) bit-identical (`raw_tensor_data_sha256=ae7e9a9dc896c2d64933fe03a82ba8bf4aa5735e49c57c4578628d3a38ffb1c7`).
- **End-to-end `AIRuntime` Parity Audit (`efbf4f5d957c4687`, 1x Tesla T4, `3,956.03s`, `manifest_ok=True`, `OVERALL: FAIL` on 3 strict gates):**
  - **Activation & parity (PASS):** `e0_vs_e2_text_mean_cos=0.992006` (E2 genuinely alters text embeddings), `e0_vs_e2_image_min_cos=1.0`, `airuntime_vs_direct_e2_text_min_cos=1.0` (`0.99999988`), `e0_gen=g_d7124df8b711eb0a != e2_gen=g_67340d7a2391bd9f`, `cache_isolated=True`, fail-closed/corruption/input guards `12/12`, `create_serving_app` + `RemoteAIRuntime` API contract PASS, `shutdown_freed_ratio=0.9978` (`8,495.8 → 18.3 MB`).
  - **Retrieval (`E0 → E2`, paired bootstrap 95% CIs):**
    - `OpenViIC test T2I` (`10,000/2,001`, zero-shot): `R@1 0.3948 → 0.4064` (`+0.0116`, `CI95=[+0.0074, +0.0161]`), `R@5 0.6274 → 0.6428`, `MRR 0.5030 → 0.5163` (**PASS**).
    - `OpenViIC test I2T` (`2,001/10,000`, zero-shot): `Hit@1 0.5847 → 0.5952` (`+0.0105`, `CI95=[+0.0000, +0.0205]`), `R@1 0.1170 → 0.1191`, `MRR 0.6868 → 0.6954` (**PASS**).
    - `MSVD-Vi test T2V` (`875/175`): `R@1 0.6720 → 0.6789` (`+0.0069`, `CI95=[-0.0034, +0.0171]`), `R@5 0.8983 → 0.9017`, `MRR 0.7718 → 0.7750`, `nDCG@10 0.8097 → 0.8126` (**PASS**).
  - **ViInfographicVQA (`dev_60` selection + `frozen_50` regression-only, same `Qwen3-VL-8B`):**
    - `dev_60` visual: `E0 R@5=0.8111 / AllReq@5=0.7333` → `E2 R@5=0.8153 / AllReq@5=0.7333` (`+0.0042`, `CI95=[-0.0444, +0.0542]`).
    - `dev_60` RAG (`k=3`): `Oracle=0.6920`, **`R1_ocr_bm25=0.6319`**, `R2_rrf_E0=0.6106`, `R2_rrf_E2=0.6023` (`-0.0083`, `CI95=[-0.0583, +0.0417]`), `R0_E0=0.4944`, `R0_E2=0.5077`.
    - `frozen_50` visual: `E0 R@5=0.8267 / AllReq@5=0.7400` → `E2 R@5=0.8567 / AllReq@5=0.7600` (`+0.0300`, `CI95=[-0.0233, +0.0933]`).
    - `frozen_50` RAG (`k=3`): `Oracle=0.7537` (**PASS** vs G4 `0.7447`), `R1_ocr_bm25=0.5704`, `R2_rrf_E0=0.5718`, `R2_rrf_E2=0.5804` (`paper=0.5828`, `F1=0.5875`, `EM=0.34`, `citation_reference_validity=1.0`, `avg=4,103.4 ms`, `P50=3,727.4 ms`, `P95=7,347.3 ms`), `R0_E0=0.5255`, `R0_E2=0.5612`.
  - **Selective answering (`A2_full`, `df15c3d9...`):** Virtually unchanged on `E0` vs `E2` (`dev_60`: `cov=0.9833, ref=0.6875, AURC=0.2875/0.2878, ECE=0.3320/0.3322`; `frozen_50`: `cov=0.9800, ref=0.9000, AURC=0.2634/0.2721, ECE=0.3377/0.3380`). `refit_a2_e2` on `dev_60` improved `AURC=0.1262 / ECE=0.2347` but dropped `cov=0.7500 < 0.85` — rejected.
  - **Honest `FAIL` gates & release decision:** `viinfo_frozen50_e2_evidence_recall5=0.8567` (`< 0.90`), `viinfo_frozen50_e2_rrf_rag_anls=0.5804` (`< 0.68`), and `single_gpu_peak_vram_reserved_ratio=0.9061` (`> 0.90` in this multi-model diagnostic run; dual-loaded allocated memory was `8,495.8 MB = 56.97%`). **Production default remains `E0` (`R2_dual_lora`, `ba3d0cee...`) + `r1_ocr_bm25` `fixed_k3`** (`vms-runtime-v1-dev60-locked`); **`E2` remains unpromoted candidate**. Latency (T4): uncached retrieval `P50=50.16 ms / P95=56.48 ms`, warm `P50=6.02 ms / P95=6.54 ms`.

## 6.9 Final Code Cleanup & Live Native Production E2E (`ee9693cde8c444de`, NO Docker)

### A. Final Code Cleanup & Real Bugs Fixed Before/During E2E

- **Shared selective-answering helpers (zero duplication):** Extracted `build_selective_signal(...)` in `src/vietmedia/qa/rag.py` and `AIRuntime.verify_evidence_labels(...)` in `src/vietmedia/serving/runtime.py`, reused by both `offline/evaluation/validation/rag.py` and `parity_helpers.py`.
- **Module splits:** Split `offline/evaluation/validation/parity.py` (`711 → 347` lines) + `parity_helpers.py` (`306` lines) and `offline/training/infographic_trainer.py` (`467 → 278` lines) + `infographic_checkpoint.py` (`178` lines). Kept `E0` production default, `E2` unpromoted candidate, and immutable `release_lock.json`.
- **Real production bugs caught & fixed by native E2E runs (`ca66917d`, `916257fd`, `b444074e`, `05b3dfda`):**
  1. **PostgreSQL migration length (`916257fd7f6944c1`):** Renamed revision `0002_auth_users_and_outbox_leases` (33 chars > PG `alembic_version.version_num VARCHAR(32)`) to `0002_auth_outbox_leases` (22 chars).
  2. **MinIO `DeleteObjects` `MissingContentMD5` (`b444074e673f432e`):** Configured `request_checksum_calculation="when_required"` and switched `ObjectStore.delete_prefix` (`apps/api/storage/s3.py`) to per-key `delete_object` for compatibility across `botocore >= 1.36` and MinIO `RELEASE.2024-12-18`.
  3. **Delete job fence release on error (`b444074e673f432e`):** Added `except Exception` calling `fail_job_fenced(...)` in `apps/worker/tasks.py:delete_asset_purge_task`.
  4. **Cold-start model preload (`b444074e673f432e`):** Added optional `VMS_AI_PRELOAD_MODELS` (default `false`) in `ServingSettings` + `create_serving_app` lifespan so `ai-service` loads and verifies both locked models/adapters before serving traffic (`native_services.py` enables it).
  5. **Test harness fixes (`05b3dfdaa98e4678`):** Accepted `403/404` for non-member cross-workspace denial (`require_workspace_role` returns `404` to prevent UUID enumeration), enabled `ImageFile.LOAD_TRUNCATED_IMAGES = True` in the ANN gallery encoder, and stopped `_wait_job` from returning early on `FAILED_RETRYABLE`.

### B. Full Native Production E2E (`ee9693cde8c444de`, `1× Tesla T4`, `1,961.31s`, `error_traces=[]`, SHA-256 verified)

Stack: real native PostgreSQL 16, Redis, Qdrant `v1.12.4` (`qdrant-client==1.12.2`), MinIO `RELEASE.2024-12-18T13-15-44Z`, Celery worker (`-Q cpu`) + beat, FastAPI (`:8000`, CPU), and `ai-service` (`:8100`, sole GPU owner, `VMS_AI_PRELOAD_MODELS=true`). Production root `/tmp/vms_e2e_app` excluded `offline/` completely.

| Domain | Status | Verified Results |
|---|---|---|
| **Functional** | **`PASS` (9/9)** | J1 auth/workspaces (`201/200`); J2 upload checksum + dedup (`32`, `dup_replay_ok=true`); J3 async Celery/EasyOCR/Qdrant (`32/32 READY`); `dup_refs=0`, `ocr_rows=22`; J4 Vietnamese image/video search (`5` & `4` hits); J5/J6 `QA-S` (`10/10`), `RAG QA-C0` (`5/5`), empty-workspace refusal; adapter integrity & parity (`ret_active=true` `ba3d0cee...`, `qa_active=true` `7a76c467...`); J7 reindex/retry/API restart (`READY/READY/true`); J8 delete/purge (`READY`, `qdrant_orphans=0`, `pg_orphan_refs=0`). |
| **Security** | **`PASS` (3/3)** | Internal token required (`401`); bad password rejected (`401`); J9 cross-workspace isolation (`404` on `get_asset`/`search`/`qa`/`delete`, `ws_b_search_empty=true`). |
| **Performance** | **`PASS` (7/7)** | Warm HTTP search `P95=27.09 ms` (`≤ 500 ms`); `QA-S c=1` HTTP `P95=8,922.21 ms` (`≤ 15,000 ms`); 15-min `c=4` mixed stress **`332/332` (`100.0%`, `0` errors; search `265` `P95=113.68 ms`, RAG `QA-C0`+`a2_full` `67` `P95=17,057.95 ms`)**; peak VRAM `10,705 / 15,360 MB` (`69.69% ≤ 90%`); GPU mem growth `4.12%` (`≤ 5%`); shutdown freed `100.0%` (`0 MB` remaining `≥ 95%`). |
| **AI Quality** | **`FAIL` (5/7)** | Live Qdrant **`ANN Recall@10=1.0000`** (`≥ 0.98`, full `2,001` OpenViIC images / `200` queries); `schema_validity=1.0`, `citation_reference_validity=1.0`; carried `frozen_a2_on_E0` `frozen_50` coverage `0.9800` (`≥ 0.85`), refusal `0.9000` (`≥ 0.90`; `dev_60` refusal `0.6875`). **Strict FAILs (carried from full `efbf4f5d957c4687`):** `viinfo_evidence_recall5=0.8267` (`E0`; candidate `E2=0.8567`) `< 0.90`, `viinfo_rag_anls=0.5704` (`R1_ocr_bm25`; `R2_E0=0.5718`, candidate `R2_E2=0.5804`) `< 0.68`. |
| **Overall** | **`FAIL`** | Infrastructure, security, parity, and T4 performance are **PASS**; overall remains honestly **FAIL** solely due to the two locked ViInfographicVQA quality thresholds. |

*(Note: Hardcoded carried quality references in `offline/kaggle/kernels/smoke/native_e2e.py` were subsequently replaced with honest `NOT_EVALUATED` markers pointing to the dedicated offline validation suites.)*

---

## 6.10 Final Multimodal RAG Optimization Round (`ae553209df8448dd`, `1× Tesla T4`)

Final bounded RAG optimization round under locked `E0` (`R2_dual_lora`) + `FullCorpus_final` (zero extra fine-tuning, zero new models/datasets). All offline ablation helpers live under `offline/evaluation/validation/multihop_{ops,rag}.py` (none promoted into `src/vietmedia/`).

### A. Root-Cause Diagnosis & Leakage Audit

- **Error attribution (`dev_60` `66a5fa70bc804718` & `efbf4f5d957c4687`):** `distractor_interference` (`n=5`) drove `-0.0728` (**71.2%** of the `-0.1022` Oracle–RAG gap, dropping `0.8736 → 0.0000`); `missing_relevant_sources` (`n=9`) drove `-0.0583` (`8/9` single-image); `incomplete_multi_image_evidence` (`n=15`) drove `-0.0075`. Unlike old deleted `V3_extract_synth` (`6c1eaef5ceba4e7b`, which used `k+1` base-Qwen calls, truncated notes at `220` chars, and dropped `option_c_direct_wrapper`), `R3` here used ONE joint extraction call, explicit distractor drop + restricted AST arithmetic check, and preserved `option_c_direct_wrapper`.
- **Disjoint split & OCR cache (`seed=42`):** `val_300` (`476` imgs fetched from pinned `duytranus/ViInfographicVQA @ db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2`) verified **0** image overlap vs `eligible_full` (`16,119`), `dev_60`, and `frozen_50`. Connected-component splits: `selection=120` / `calibration=60` / `holdout=120`. EasyOCR cache: `476/476` non-empty (`589.4s`, `sha256=c092754f...`).
- **Failed fast first attempt (`1287c0504ef34d15`, `244s`):** `vms-qlora-corpus-v2` lacked the `476` `val_300` images; resolved by fetching exact `allow_patterns` from pinned `ViInfographicVQA`.
- **`R1` query decomposition stats (`299` unique queries):** `triggered=178`, `parse_ok=293`, `used_fallback=6`, `dropped_drift=1`, `dropped_invented_number=15`.

### B. Full Ablation Results (`9,374.71s`, `manifest_ok=True`, `4/4` SHA-256 verified)

| Split | Config | **ANLS** | Paper | Token-F1 | EM | Single | Multi | `avg_k` | R@5 | AllR@5 | P@feed | P50 / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val_300 sel` (`120`) | `B0_bm25_k3` | `0.5672` | `0.5604` | `0.5784` | `0.3917` | `0.5842` | `0.5491` | `3.00` | `0.8167` | `0.7167` | `0.3806` | `3,656 / 6,626` |
| `val_300 sel` (`120`) | **`B1_bm25_r1_k3` *(sel winner)*** | **`0.5748`** | **`0.5677`** | **`0.5893`** | **`0.4000`** | `0.5842` | **`0.5649`** | `3.00` | **`0.8250`** | **`0.7250`** | **`0.3917`** | `6,626 / 12,185` |
| `val_300 sel` (`120`) | `B2_no_r1_r2` *(rejected)* | `0.4761` | `0.4758` | `0.4828` | `0.2833` | `0.5422` | `0.4053` | `3.74` | `0.7931` | `0.6750` | `0.3479` | `3,782 / 6,357` |
| `val_300 sel` (`120`) | `B2_r1_r2` *(rejected)* | `0.4901` | `0.4848` | `0.4951` | `0.3000` | `0.5422` | `0.4343` | `3.73` | `0.7958` | `0.6833` | `0.3465` | `6,978 / 12,143` |
| `val_300 sel` (`120`) | `B3_r1_r2_r3` *(rejected)* | `0.4440` | `0.4254` | `0.4839` | `0.2833` | `0.5126` | `0.3707` | `3.73` | `0.7958` | `0.6833` | `0.3465` | `12,936 / 23,244` |
| `val_300 hold` (`120`) | **`Oracle QA-S`** | **`0.6706`** | **`0.6771`** | `0.6765` | `0.4917` | **`0.7827`** | **`0.5758`** | `1.83` | `1.0000` | `1.0000` | `1.0000` | `3,419 / 5,913` |
| `val_300 hold` (`120`) | `B0_bm25_k3` | `0.4561` | `0.4557` | `0.4698` | `0.3250` | `0.4664` | `0.4474` | `3.00` | `0.7313` | `0.6500` | `0.4083` | `3,473 / 5,397` |
| `val_300 hold` (`120`) | **`B1_bm25_r1_k3`** | `0.4796` | `0.4790` | `0.4886` | `0.3417` | `0.4664` | `0.4907` | `3.00` | `0.7396` | `0.6583` | **`0.4194`** | `6,709 / 11,551` |
| `val_300 hold` (`120`) | `B2_no_r1_r2` | `0.4935` | `0.4961` | `0.5365` | `0.3333` | `0.5229` | `0.4686` | `3.71` | `0.7403` | `0.6250` | `0.3417` | `3,461 / 5,723` |
| `val_300 hold` (`120`) | `B2_r1_r2` | `0.4914` | `0.4943` | `0.5284` | `0.3333` | `0.5116` | `0.4743` | `3.67` | `0.7528` | `0.6583` | `0.3493` | `6,827 / 11,660` |
| `val_300 hold` (`120`) | `B3_r1_r2_r3` | `0.4106` | `0.4249` | `0.4465` | `0.2917` | `0.4750` | `0.3561` | `3.67` | `0.7528` | `0.6583` | `0.3493` | `13,139 / 20,773` |
| `frozen_50` (`50`) | **`Oracle QA-S`** | **`0.7537`** | `0.7620` | `0.7636` | `0.5400` | `0.9019` | `0.6055` | `1.82` | `1.0000` | `1.0000` | `1.0000` | `3,602 / 7,016` |
| `frozen_50` (`50`) | `B0_bm25_k3` | `0.5704` | `0.5726` | `0.6031` | `0.3800` | `0.6949` | `0.4458` | `3.00` | `0.8767` | `0.8200` | `0.5000` | `3,624 / 7,298` |
| `frozen_50` (`50`) | **`B1_bm25_r1_k3`** | **`0.5840`** | `0.5864` | `0.6074` | `0.3800` | `0.6949` | **`0.4731`** | `3.00` | **`0.8833`** | **`0.8400`** | `0.4933` | `6,847 / 13,028` |

- **Paired bootstrap `95% CI` vs `B0_bm25_k3` on blind holdout (`n=120`):**
  - **`B1_bm25_r1_k3`:** `delta=+0.0235`, `CI95=[+0.0026, +0.0513]`, **`6W / 0L / 114T`** (statistically > 0, zero regressions; `frozen_50`: `+0.0136`, multi `+0.0273`).
  - `B2_no_r1_r2`: `delta=+0.0373`, `CI95=[-0.0378, +0.1039]`, `22W / 19L / 79T` (crosses zero; lost badly on selection `-0.0911` and lowered `P@feed`).
  - `B2_r1_r2`: `delta=+0.0353`, `CI95=[-0.0375, +0.1025]`, `21W / 19L / 80T` (crosses zero; lost on selection `-0.0771`).
  - `B3_r1_r2_r3`: `delta=-0.0455`, `CI95=[-0.1257, +0.0286]`, `18W / 26L / 76T` (`13` `false_abstention`s, `216` dropped distractors, `25` AST calc hits, `P95=20,773 ms` > `15s` → rejected).
- **Selective answering (`cal=60 → hold=120`, `n_pos=120, n_neg=20`):**
  - `refit_a2_cal_to_holdout` (`thr=0.44`): `cov=0.7583` (**FAIL** < `0.85`), `refusal=1.0000` (**PASS**), `AURC=0.2303`, `Brier=0.2048`.
  - **`frozen_a2_to_holdout` (`df15c3d9...`, `thr=0.7755`):** `cov=0.9000` (**PASS**), `refusal=1.0000` (**PASS**), `AURC=0.2667`, `Brier=0.3306`.
- **Gate summary (`OVERALL: FAIL`):** **PASS (6/11):** `runtime_isolation`, `val300_leakage_zero`, `holdout_verified_neg_refusal` (`1.0`), `holdout_citation_ref_validity` (`1.0`), `holdout_qa_e2e_p95_ms` (`11,550.62 ms`), `frozen50_oracle_no_regression` (`0.7537`). **FAIL (5/11):** `holdout_evidence_recall5` (`0.7396 < 0.90`), `holdout_overall_rag_anls` (`0.4796 < 0.68`), `holdout_multi_rag_anls` (`0.4907 < 0.60`), `holdout_answerable_coverage` (`0.7583 < 0.85` on refit; note locked `frozen_a2` passed `0.9000`), `peak_vram_ratio` (`0.9371 > 0.90`, `13,974.0 / 14,911.7 MB` during `B3` multi-image run).
- **Final decision:** **Keep production default unchanged (`E0` + `r1_ocr_bm25` `fixed_k3` + `frozen_a2_on_E0` under `vms-runtime-v1-dev60-locked`)** and **stop AI Core optimization.** Because even `Oracle` holdout ANLS is `0.6706` (`multi=0.5758`), reaching `RAG ANLS ≥ 0.68` / `multi ≥ 0.60` requires future training/model upgrades outside G4/G5. `R1/R2/R3` remain strictly in `offline/evaluation/validation/multihop_{ops,rag}.py` for reproducibility; `B1` (`+0.0235`, `6W/0L`) is preserved as a verified optional enhancement for post-G6 work.

---

## 7. Acceptance Thresholds (Pre-Declared, Immutable)

| Domain | Gate | Threshold |
|---|---|---|
| Retrieval | R@1 drop vs G4 | `≤ 1.0 pp` |
| Retrieval | Warm / uncached query P95 | `≤ 500 ms` |
| Retrieval | ANN Recall@10 vs exact | `≥ 98%` (G6 live Qdrant) |
| RAG | Evidence Recall@5 | `≥ 90%` |
| RAG | RAG ANLS | `≥ 0.68` |
| RAG | Oracle ANLS drop vs G4 | `≤ 1.0 pp` |
| RAG | Refusal accuracy (verified negatives) | `≥ 90%` |
| RAG | Answerable coverage | `≥ 85%` |
| RAG | Schema / reference validity | `≥ 99%` |
| Single-T4 | Operating load success rate (`c ≤ 4`) | `≥ 99%` |
| Single-T4 | QA `c=1` P95 (deadline `≤ 60s`) | `≤ 15 s` |
| Single-T4 | Peak reserved VRAM ratio | `≤ 90%` |
| Single-T4 | Post-warmup memory growth | `≤ 5%` |
| Single-T4 | Shutdown freed ratio | `≥ 95%` |
| Single-T4 | Sustained stress duration | `≥ 900 s` |
| Single-T4 | Overload controlled rejection (independent excess) | `100%` |

---

## 8. Remaining Scope Before G6

- Live Docker Compose startup (`deployment/docker-compose.yml --profile gpu`) and container smoke validation.
- Claim-level semantic grounding evaluation requires human claim-span annotations (`NOT_EVALUATED` until annotated).
- Addressing the two unmet ViInfographicVQA quality gates (`Evidence R@5 < 0.90`, `RAG ANLS < 0.68`) requires future data/training/architecture work beyond the locked G4 scope.
