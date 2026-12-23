# VietMedia Search

[![CI](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml/badge.svg)](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Next.js 15.5](https://img.shields.io/badge/Next.js-15.5.12-000000?logo=next.js&logoColor=white)](apps/web/package.json)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Vietnamese multimodal media retrieval (text-to-image, image-to-text, clip-level text-to-video) and grounded infographic Visual QA powered by open-weight local models running on a single NVIDIA Tesla T4 (16 GB VRAM).

> **Release status:** AI Core frozen on **`E0` (`R2_dual_lora`, `ba3d0cee...`)** + **`FullCorpus_final` (`7a76c467...`)** with versioned runtime policy **`vms-runtime-v1-dev60-locked`** (`r1_ocr_bm25` `fixed_k3`). Native Production E2E without Docker on Kaggle Tesla T4 (**`ee9693cde8c444de`**, `1,961.31s`, real PostgreSQL 16 + Redis + Qdrant v1.12.4 + MinIO + Celery + FastAPI + `ai-service`, **0 errors**, SHA-256 manifest verified): **Functional `PASS` (9/9)**, **Security `PASS` (3/3)**, **Performance `PASS` (7/7)**, **AI Quality `FAIL` (5/7 — carried `ViInfographicVQA` `R@5=0.8267 < 0.90`, `RAG ANLS=0.5704 < 0.68`)**, **Overall `FAIL`**. Final Multimodal RAG ablation (**`ae553209df8448dd`**, disjoint `val_300` + `frozen_50`): `B1` (`+R1` query decomposition) improved blind holdout ANLS (`0.4561 → 0.4796`, `+0.0235`, `CI95=[+0.0026, +0.0513]`, `6W/0L`) and `frozen_50` (`0.5704 → 0.5840`), while `R2` and `R3` degraded quality; **even `Oracle` holdout ANLS reached only `0.6706` (`multi=0.5758`)**. None of `R1/R2/R3` or candidate `E2` (`88334f52...`) are promoted because absolute quality gates remain unmet. Optimization is closed; **G6** (live local Docker Compose deployment) is next.

---

## Key Capabilities

- **Multimodal Retrieval:** Fine-tuned `SigLIP-2` dual-tower LoRA (`dim=1152`, `4` uniform frames + `mean` pooling for video clips, exact cosine similarity) combined with Vietnamese-aware Okapi BM25 and Reciprocal Rank Fusion (RRF).
- **Grounded Visual QA:** Fine-tuned `Qwen3-VL-8B-Instruct` QLoRA (4-bit NF4, FP16 compute, `sdpa`) using dynamic resolution (`1.2M` total pixel budget aligned to Qwen3-VL's true `32px` spatial grid), clean `EasyOCR` indexing, and strict no-fabrication citation provenance.
- **Selective Answering:** Versioned `A2_full` logistic gate combining visual similarity (`top1_visual`, `visual_margin`), `bm25_top1`, OCR token overlap, `mean_logprob`, source coverage, and single-loaded base-model sufficiency/verification checks (`model.disable_adapter()`).
- **Single-GPU-Owner Serving:** Dedicated `ai-service` owns both locked models once per host behind `DeadlineScheduler` (`cost_aware_deadline` / `S3`), exact processor/tokenizer token estimation (`delta=0`), bounded queues, cooperative generation cancellation, and real GPU OOM recovery.
- **Production Separation & Data Integrity:** Multi-tenant JWT auth (`scrypt` + HMAC-SHA256), atomic fenced job claiming, lease recovery, transactional outbox, SHA-256 adapter integrity verification (no silent fallback), and strict build/import isolation between production (`apps/`, `src/vietmedia/`) and offline research (`offline/`).

---

## Architecture

```mermaid
flowchart TD
  WEB["apps/web (Next.js 15.5 + TypeScript)"] --> API["apps/api (FastAPI, AuthZ, SQLAlchemy)"]
  API --> PG[("PostgreSQL 16 (metadata, jobs, outbox)")]
  API --> QDRANT[("Qdrant v1.12 (versioned vectors)")]
  API --> MINIO[("MinIO / S3 (media blobs, thumbs)")]
  API --> REDIS[("Redis 7 (broker, cache)")]
  REDIS --> WCPU["apps/worker (Celery CPU tasks)"]
  WCPU --> PG
  WCPU --> QDRANT
  WCPU --> MINIO
  API --> AISRV["ai-service (single GPU owner)"]
  WCPU --> AISRV
  AISRV --> SCHED["DeadlineScheduler (S3 cost-aware EDF)"]
  SCHED --> SIGLIP["SigLIP-2 SO400M + R2 Dual LoRA"]
  SCHED --> QWEN["Qwen3-VL-8B 4-bit NF4 + FullCorpus LoRA"]
```

- **One canonical AI runtime:** Production serving, API/worker pipelines, and offline Kaggle validation invoke the same `src/vietmedia/` modules, preprocessing, and `RuntimePolicy`.
- **Zero offline leakage:** `.dockerignore`, Docker `COPY` rules, and CI AST checks enforce that `src/vietmedia/` never imports `apps/` or `offline/`, and `apps/` never imports `offline/`.

---

## Gate Status

| Gate | Scope | Status | Summary |
|---|---|---|---|
| **G0** | Data audit | **PASS** | 3 datasets audited; 0 decode errors; 49 duplicates (46 exact SHA-256) removed from OpenViIC train/dev. Official test splits untouched. |
| **G1** | Model smoke | **PASS** | Verified `SigLIP-2` (`1.136B`, dim `1152`) and `Qwen3-VL-8B-Instruct` 4-bit NF4 FP16 `sdpa` on Tesla T4. |
| **G2** | Baselines | **PASS** | OpenViIC dev (`2,006` imgs / `9,976` queries) and MSVD-Vi dev (`188` clips / `940` queries). |
| **G3** | Ablations & FT | **PASS** | Locked `R2_dual_lora` (`MSVD-Vi` dev `R@1=0.6489`, `+13.40 pp`) and `FullCorpus_final` (`16,119` QA, `val_300` paper ANLS `0.7050`, `-17.4%` latency); `ExpA_final` kept as rollback. |
| **G4** | Frozen test & lock | **PASS** | `MSVD-Vi` `R@1=0.6720`; `OpenViIC` zero-shot T2I `R@1=0.3949` / I2T `R@1=0.5842`; `ViInfographicVQA` frozen `50`-item QA ANLS `0.7447`. Immutable `release_lock.json` sealed. |
| **G5** | Production stack | **NATIVE E2E PASS** *(AI Quality FAIL)* | Backend, Celery, Next.js, Docker, CI, parity (`ecfe9ba07e944ec4`), and live no-Docker E2E (`ee9693cde8c444de`: Functional/Security/Perf **PASS**, live Qdrant `ANN R@10=1.0000`, `332/332` 15-min `c=4` stress). |
| **G6** | Live Docker E2E | **PENDING** | Live local deployment (`--profile gpu`) via Docker Compose has not yet been executed. |

---

## Locked Models, Policy & Datasets

All revisions and checksums are pinned in [configs/models.json](configs/models.json), [configs/releases/release_lock.json](configs/releases/release_lock.json) (immutable G4 provenance), and [configs/releases/runtime_policy.json](configs/releases/runtime_policy.json) (effective production config).

| Component | Model / Policy | Revision / ID | SHA-256 (adapter / policy) | Effective Contract |
|---|---|---|---|---|
| **Retrieval (Production Default E0)** | `google/siglip2-so400m-patch14-384` + `R2_dual_lora` | `e8e487298228002f3d8a82e0cd5c8ea9c567f57f` | `ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386` | `max_length=64`, `lowercase=True`, NFC, `float16`, `4f mean` video pooling, `cosine_exact` |
| **Retrieval Candidate (`E2`, unpromoted)** | `SigLIP-2` + `R2+InfoE2` text-LoRA | `e8e487298228002f3d8a82e0cd5c8ea9c567f57f` | `88334f528d63a55069abb0e3ac2e256c4b712cb7c307ea6729dd18a582b11ee7` | Frozen vision + text-tower LoRA (`r=16`); `raw_tensor_data_sha256=ae7e9a9d...`; unpromoted (`R@5`/`RAG ANLS` gates unmet) |
| **Visual QA** | `Qwen/Qwen3-VL-8B-Instruct` + `FullCorpus_final` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | `7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8` | 4-bit NF4, double quant, `float16` compute, `sdpa`, language-only LoRA (`r=16, alpha=32`), `1.2M` dynamic res, `32px` grid, `temperature=0.0`, `option_c_direct_wrapper` |
| **Rollback QA** | `ExpA_final` (50/50 balanced) | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834` | Retained in release bundle for multi-image-heavy workloads |
| **Runtime Policy** | `vms-runtime-v1-dev60-locked` | `base_release_id=vms-v2.1-g4-locked-fullcorpus-16119` | versioned in `runtime_policy.json` | Fail-closed loader; enforces `effective_adapter_path` on overrides; `easyocr` (clean); QA RAG `r1_ocr_bm25` `fixed_k3`; `A2_full` (`thr=0.7755`); `cost_aware_deadline` (`S3`); generation tag `siglip2_r2_e0_ba3d0cee` |

> Historical `release_lock.json` recorded `patch_multiple=28` for G4 provenance. `runtime_policy.json` reconciles production inference to Qwen3-VL's true `32px` grid (`patch_size=16 × spatial_merge_size=2`) without mutating the immutable G4 lock.

**Approved Datasets (3):**
1. **`UIT-OpenViIC`** — Vietnamese image retrieval (`9,044` train / `2,006` dev / `2,001` test images, `10,000` test queries; zero-shot transfer evaluation only).
2. **`MSVD-Vi`** (`NTQAI/MSVD-Video-Captioning-Vi` @ `aebe0f58168ce426ead23bb41c87dee3e6e1dd37`) — Clip retrieval (`1,200` clips, `858` unique URLs, `39,268` captions; `175` test clips / `875` queries; no audio streams).
3. **`ViInfographicVQA`** (`duytranus/ViInfographicVQA` @ `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2`) — Vietnamese infographic QA (`16,119` eligible train, `val_300`, `dev_60`, observed `frozen_50` regression subset).

---

## Verified Benchmark Summary

### 1. Frozen Retrieval Tests (`G4`, `R2_dual_lora`, `4f mean`)

| Dataset | Variant | T2I/V **R@1** | R@5 | R@10 | MRR | nDCG@10 | I2T **Hit@1** |
|---|---|---:|---:|---:|---:|---:|---:|
| `MSVD-Vi` (`175` clips / `875` queries) | `R0_pretrained` | `0.5566` | `0.7943` | `0.8697` | `0.6664` | `0.7111` | — |
| `MSVD-Vi` (`175` clips / `875` queries) | `E0` (`R2_dual_lora`, **production default**) | `0.6720` | `0.8983` | `0.9349` | `0.7718` | `0.8097` | — |
| `MSVD-Vi` (`175` clips / `875` queries) | `E2` (`+Info text-LoRA`, candidate) | `0.6789` | `0.9017` | `0.9371` | `0.7750` | `0.8126` | — |
| `UIT-OpenViIC` (`2,001` imgs / `10,000` queries) | `R0_pretrained` | `0.3488` | `0.5774` | `0.6624` | `0.4560` | `0.4977` | `0.5637` |
| `UIT-OpenViIC` (`2,001` imgs / `10,000` queries) | `E0` (`R2_dual_lora`, **production default**, zero-shot) | `0.3948` | `0.6274` | `0.7142` | `0.5030` | `0.5466` | `0.5847` |
| `UIT-OpenViIC` (`2,001` imgs / `10,000` queries) | `E2` (`+Info text-LoRA`, candidate, zero-shot) | `0.4064` | `0.6428` | `0.7248` | `0.5163` | `0.5594` | `0.5952` |

*`E2` (`b6dae225f1104c37`) also raised `ViInfographicVQA frozen_50` visual retrieval from `R@1=0.4117 / R@5=0.8267 / MRR=0.7657` to **`R@1=0.4617 (+5.00 pp) / R@5=0.8567 (+3.00 pp) / MRR=0.7871 (+2.14 pp)`**, and `R2_rrf_winner_k3` reached **`ANLS=0.5804`** (`paper=0.5828`) vs `R1_ocr_bm25_k3=0.5704` and `R_visual_winner_k3=0.5612`.*

*Serving parity (T4):* FP16 vs FP32 cosine `1.000000` (text) / `0.999998` (image). See [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md) for preprocessing, pooling, and LoRA sweeps.

### 2. Visual QA (`val_300` selection & `G4` frozen `50`-item subset)

| Evaluation | Checkpoint | Overall **ANLS** | Paper ANLS | Token-F1 | EM | Single | Multi | Avg (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `val_300` (`150/150`) | `E1_baseline` (`1,600` QA) | `0.6668` | `0.6614` | `0.6952` | `0.5100` | `0.7261` | `0.6075` | `4,940.9` |
| `val_300` (`150/150`) | `ExpA_final` (rollback, `4,800` QA) | **`0.7084`** | `0.7005` | `0.7163` | `0.5333` | `0.7510` | **`0.6658`** | `4,773.0` |
| `val_300` (`150/150`) | **`FullCorpus_final`** (locked, `16,119` QA) | `0.7057` | **`0.7050`** | **`0.7231`** | **`0.5533`** | **`0.7861`** | `0.6254` | **`3,944.3`** |
| `G4 frozen_50` (`25/25`) | **`FullCorpus_final`** (Oracle QA-S) | **`0.7447`** | **`0.7470`** | **`0.7662`** | **`0.5400`** | **`0.8760`** | **`0.6134`** | `4,286.8` |

*Exact `32px` grid check (`fd8f07c2d02f43a0`):* `frozen_50` Oracle QA-S `0.7447 → 0.7537` (`single=0.9019`, `multi=0.6055`).

### 3. End-to-End RAG Parity & Selective Answering (`dev_60` & `frozen_50` regression)

- **`dev_60` (`66a5fa70bc804718`, same `V0` QA, `1.2M` `32px`):** `EasyOCR` + **`R1_ocr_bm25 (fixed_k3)`** achieved `ANLS=0.5898` (`+0.1176` vs `R0=0.4722`; `R2_rrf=0.5700`). `A2_full` (`thr=0.7755`) achieved `cov=94.44%`, `refusal=100%`, `AURC_bin=0.3408`, `ECE=0.1503`, `Brier=0.0424`.
- **`frozen_50` zero-tuning regression (`fd8f07c2d02f43a0`, NOT blind test):** `Oracle=0.7537` (**PASS**), `RAG R1_k3=0.5704` (`+0.0449` vs `R0_k3=0.5255`), `cov=98.0%` (**PASS** ≥ `85%`), `combined_refusal=93.33%` (`14/15`, **PASS** ≥ `90%`), `schema_valid=100%` (**PASS**). Honest unresolved quality gates: `evidence_recall_at_5=0.8767` (**FAIL** < `0.90`), `rag_anls=0.5704` (**FAIL** < `0.68`), `semantic_claim_support` = **`NOT_EVALUATED`** (no claim-span annotations).
- **Final Multimodal RAG ablation (`ae553209df8448dd`, `val_300` connected-component disjoint `120/60/120` + `frozen_50`, `9,374.71s`, SHA-256 verified):** `B1` (`R1_ocr_bm25 + R1 query decomposition`) won selection (`0.5748` vs `B0=0.5672`) and beat `B0` on blind holdout (`0.4796` vs `0.4561`, `+0.0235`, `CI95=[+0.0026, +0.0513]`, `6W/0L/114T`, `P95=11,550.6 ms`) and `frozen_50` (`0.5840` vs `0.5704`); `R2` (`0.4901` sel) and `R3` (`0.4440` sel / `0.4106` holdout, `13` false abstentions, `P95=20,773 ms`) were rejected. Locked `frozen_a2_on_E0` transferred to holdout at `cov=90.00%` / `refusal=100.00%` (both **PASS**), while `Oracle` holdout reached only `0.6706` (`multi=0.5758`). Kept production default unchanged (`E0 + r1_ocr_bm25 fixed_k3 + frozen_a2_on_E0`); `R1/R2/R3` code moved offline.

### 4. Single-T4 Serving & Final Parity Regression (`1× Tesla T4`)

- **Sustained `S3` vs `S2` stress (`0332c36bfabc4de2` vs `f20947f8bfd747df`, `≥ 1,050s`, `0` timeouts / `0` failures):** `S3` (`cost_aware_deadline`) outperformed `S2` on `c ≤ 4` (`228/228` vs `212/212`, `100%`), `closed_c16` (`0.7167` vs `0.5500 rps`, `+30.3%`), `open_loop` (`0.6444` vs `0.5778 rps`, `+11.5%`), and memory growth (`1.42%` vs `1.88%`).
- **Final parity regression (`ecfe9ba07e944ec4`, `388.86s`, `manifest_ok=True` `4/4` SHA-256, `11/11` gates `PASS`):** verified fail-closed `RuntimePolicy`, UUID-free OCR-BM25 parity (`0/12`), real `top1_visual`/`visual_margin`/`mean_logprob` propagation (`12/12` features), end-to-end `latency_ms` incl. verify (`avg 9,336.5 ms` incl. `4,164.0 ms` verify), exact processor token estimation (`delta=0`), peak reserved VRAM `70.03%`, real GPU OOM recovery, `0` slot leaks, and `99.78%` shutdown cleanup (`8,508.7 → 18.3 MB`).
- **Live Native Production E2E (`ee9693cde8c444de`, `1,961.31s`, NO Docker, ZERO mocks, `error_traces=[]`):** real PostgreSQL 16 (`0001` + `0002_auth_outbox_leases`), Redis, Qdrant `v1.12.4`, MinIO, Celery `-Q cpu`, FastAPI (`:8000`), and `ai-service` (`:8100`, `VMS_AI_PRELOAD_MODELS=true`). **Functional `PASS` (9/9)**, **Security `PASS` (3/3, cross-ws `404` non-enumeration)**, **Performance `PASS` (7/7: warm search `P95=27.09 ms`, QA-S `c=1` `P95=8,922.21 ms`, 15-min `c=4` stress `332/332 = 100.0%`, peak VRAM `69.69%`, mem growth `4.12%`, shutdown freed `100.0%`)**, live Qdrant **`ANN Recall@10=1.0000`** (`2,001` OpenViIC images / `200` queries), **AI Quality `FAIL` (5/7 — carried `R@5=0.8267 < 0.90`, `RAG ANLS=0.5704 < 0.68`)**.

---

## REST API Overview

| Group | Endpoints |
|---|---|
| **Health & Metrics** | `GET /health/live`, `GET /health/ready`, `GET /metrics` |
| **Auth** | `POST /v1/auth/register`, `POST /v1/auth/login`, `GET /v1/auth/me` |
| **Workspaces** | `POST /v1/workspaces`, `GET /v1/workspaces` |
| **Assets & Uploads** | `POST /v1/assets/uploads`, `POST /v1/assets/{asset_id}/complete`, `GET /v1/assets`, `GET /v1/assets/{asset_id}`, `POST /v1/assets/{asset_id}/reindex`, `DELETE /v1/assets/{asset_id}` |
| **Jobs** | `GET /v1/jobs/{job_id}`, `POST /v1/jobs/{job_id}/retry` |
| **Search & QA** | `POST /v1/search`, `POST /v1/qa` |

---

## Repository Structure

```text
apps/
  api/          # FastAPI routes, SQLAlchemy models, Alembic migrations, S3/Qdrant adapters, services
  worker/       # Thin Celery CPU worker (ingest, purge, outbox dispatch, lease recovery)
  web/          # Next.js 15.5.12 + React 19 + TypeScript studio UI
src/vietmedia/  # Canonical production AI runtime (zero apps/ or offline/ imports)
  config.py     # ReleaseLock, RuntimePolicy, fail-closed load_runtime_policy()
  grounding.py  # EvidenceItem, QAClaim, GroundingAudit, citation checks
  perception.py # ffprobe/OpenCV probe, shot detection, keyframes, EasyOCR/PaddleOCR, ASR
  retrieval/    # SigLIP-2 encoder, exact top-k, Vietnamese BM25, RRF, query routing
  qa/           # Qwen3-VL adapter (32px grid, exact token est.), Option C wrapper, RAG & A2 selective
  serving/      # DeadlineScheduler (S0-S3), AIRuntime, RemoteAIRuntime, internal FastAPI app
offline/        # Excluded from production Docker images via .dockerignore & COPY rules
  datasets/     # G0 audit and corpus manifests
  training/     # Unified SigLIP-2 & Qwen3-VL QLoRA trainers, atomic checkpoints, exact resume
  evaluation/   # Shared evaluators & modular validation suite
  release/      # Portable G4 bundle builder/verifier
  kaggle/       # Thin CLI controller, deterministic core packager, Kaggle entrypoints
configs/        # models.json, datasets.plan.json, stages.json, releases/{release_lock,runtime_policy}.json
deployment/     # docker-compose.yml, Dockerfile.{api,worker,web}
tests/          # unit/{ai,data,infra}/ and integration/ (146 automated tests)
docs/           # Technical specification and architecture notes
```

---

## Quickstart

### 1. Local Verification (CPU only)

```powershell
ruff check apps src offline tests --select F401,F841,F811,F821
python -m compileall -q apps src offline
python -m unittest discover -s tests -v
```

### 2. Docker Compose Deployment (G6)

Copy `.env.example` to `.env` and set strong values for `POSTGRES_PASSWORD`, `VMS_S3_ACCESS_KEY`, `VMS_S3_SECRET_KEY`, and `VMS_AUTH_JWT_SECRET`. Ensure the portable release bundle is placed at `releases/vms-v2.1-g4-locked-fullcorpus-16119/`.

```powershell
Copy-Item .env.example .env

# Full stack with single-GPU-owner ai-service (recommended for G6):
docker compose -f deployment/docker-compose.yml --profile gpu up --build -d

# CPU-only API/infra stack (ai-service disabled; /health/ready returns 503):
docker compose -f deployment/docker-compose.yml up --build -d
```

Default local service ports: Web UI `3000`, API `8000`, Qdrant `6333`, MinIO API/Console `9000`/`9001`.

### 3. Reproducible GPU Runs (Kaggle CLI)

All GPU workloads execute exclusively through `offline/kaggle/cli.py`:

```powershell
python offline/kaggle/cli.py prepare --stage serving-smoke --owner <kaggle-username> --device t4 --internet `
  --dataset-source <owner>/vms-g4-locked-adapters-private `
  --dataset-source <owner>/vms-viinfographic-test `
  --env VMS_VALIDATION_MODE=final_regression
python offline/kaggle/cli.py push runs/<run_id> --timeout 3600
```

---

## Known Limitations

- **RAG quality ceiling:** Under the locked checkpoints without additional fine-tuning, `frozen_50` RAG achieves `evidence_recall_at_5=0.8767` (< `0.90`) and `rag_anls=0.5704` (< `0.68`). On the disjoint `val_300` blind holdout (`ae553209df8448dd`), even `Oracle` evidence reaches only `ANLS=0.6706` (`multi=0.5758`), confirming that meeting `>= 0.68` overall / `>= 0.60` multi requires future model/data upgrades outside the frozen G4 scope.
- **Single vs. multi-image QA trade-off:** `FullCorpus_final` improved `val_300` single-image ANLS (`+0.0351`) and latency (`-17.4%`) over `ExpA_final` but regressed multi-image ANLS (`-0.0405`); `ExpA_final` remains available as rollback.
- **Frozen QA test scope:** `frozen_qa.json` covers `50` items (`25` single + `25` multi), not the full `2,010`-item official `ViInfographicVQA` test split.
- **Unannotated semantic grounding:** `ViInfographicVQA` lacks claim-level evidence span annotations, so `semantic_claim_support_status` is reported explicitly as `unannotated_not_evaluated`.
- **Silent videos in `MSVD-Vi`:** clips contain no audio streams; Vietnamese ASR is structurally implemented but not benchmarked for WER.
- **Pending G6 Docker deployment:** Native (no-Docker) E2E and live Qdrant `ANN Recall@10=1.0000` passed in `ee9693cde8c444de`; live Docker Compose GPU deployment (`deployment/docker-compose.yml --profile gpu`) remains pending for G6.

---

## Documentation & License

- Technical & validation specification: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md)
- Engineering contract: [AGENTS.md](AGENTS.md)
- Release lock & runtime policy: [configs/releases/release_lock.json](configs/releases/release_lock.json) · [configs/releases/runtime_policy.json](configs/releases/runtime_policy.json)

Secrets, `.env`, `runs/`, `data/`, `releases/`, and `*.safetensors` are excluded from Git. Released under the [Apache License 2.0](LICENSE).
