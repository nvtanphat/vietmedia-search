# VietMedia Search

[![CI](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml/badge.svg)](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Next.js 15.5](https://img.shields.io/badge/Next.js-15.5.12-000000?logo=next.js&logoColor=white)](apps/web/package.json)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Problem Statement

Organizations managing Vietnamese images, short video clips, and text-dense infographics struggle with keyword-only search and ungrounded multimodal QA. VietMedia Search delivers semantic Vietnamese media retrieval and citation-tracked Visual QA on top of open-weight local models sized to run on a single 16 GB GPU (NVIDIA Tesla T4) with full data isolation and no external inference APIs.

## Product Capabilities

- **Multimodal Vietnamese Retrieval:** Text-to-image, image-to-text, and clip-level text-to-video search using fine-tuned `SigLIP-2` dual-tower embeddings (`dim=1152`) combined with Vietnamese-aware Okapi BM25 and Reciprocal Rank Fusion (RRF).
- **Grounded Visual QA:** Single- and multi-image question answering over selected assets (`QA-S`) or workspace-wide retrieval-augmented context (`QA-C0`) using 4-bit quantized `Qwen3-VL-8B-Instruct` with dynamic resolution (`1.2M` pixel budget aligned to Qwen3-VL's `32px` spatial grid) and clean `EasyOCR` text indexing.
- **Selective Answering:** Calibrated `A2_full` logistic gate combining visual similarity, lexical confidence, OCR overlap, generation log-probability, source coverage, and base-model sufficiency/verification checks to abstain when evidence is insufficient.
- **Multi-Tenant Media Operations:** JWT authentication, workspace-scoped authorization, checksum-verified idempotent uploads, asynchronous CPU ingestion, reindexing, fenced retry/lease recovery, transactional outbox dispatch, and orphan-free deletion across PostgreSQL, Qdrant, and MinIO.
- **Single-GPU-Owner Serving:** Dedicated `ai-service` owns both locked models once per host behind a cost-aware deadline scheduler (`cost_aware_deadline`) with bounded queues, cooperative cancellation, exact processor/tokenizer cost estimation, SHA-256 adapter verification, and fail-closed policy loading.

## System Architecture & AI Pipeline

```mermaid
flowchart TD
  WEB["apps/web (Next.js 15.5 + TypeScript)"] --> API["apps/api (FastAPI, AuthZ, SQLAlchemy)"]
  API --> PG[("PostgreSQL 16")]
  API --> QDRANT[("Qdrant v1.12")]
  API --> MINIO[("MinIO / S3")]
  API --> REDIS[("Redis 7")]
  REDIS --> WORKER["apps/worker (Celery CPU)"]
  WORKER --> PG
  WORKER --> QDRANT
  WORKER --> MINIO
  API --> AISRV["ai-service (sole GPU owner)"]
  WORKER --> AISRV
  AISRV --> SCHED["DeadlineScheduler (cost_aware_deadline)"]
  SCHED --> SIGLIP["SigLIP-2 SO400M + Dual LoRA"]
  SCHED --> QWEN["Qwen3-VL-8B NF4 + FullCorpus LoRA"]
```

- **Retrieval pipeline:** Queries are NFC-normalized and lowercased; visual encoding uses `google/siglip2-so400m-patch14-384` (`max_length=64`, `float16`, `4`-frame mean pooling for videos). Lexical infographic search indexes clean `EasyOCR` text with Vietnamese Okapi BM25 (`r1_ocr_bm25`, `fixed_k3`).
- **QA & grounding pipeline:** `Qwen/Qwen3-VL-8B-Instruct` (4-bit NF4, FP16 compute, `sdpa`, language-only LoRA) answers deterministically (`temperature=0.0`) via `option_c_direct_wrapper`, returning verifiable `evidence_id` references while keeping unannotated claim-level semantic grounding explicitly labeled `unannotated_not_evaluated`.
- **Production/offline separation:** `src/vietmedia/` never imports `apps/` or `offline/`, `apps/` never imports `offline/`, and production Docker images exclude `offline/` completely.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/AI_PIPELINE.md](docs/AI_PIPELINE.md) for full details.

## Technology Stack

| Layer | Technologies |
|---|---|
| **AI & Serving** | PyTorch, Transformers, PEFT, bitsandbytes (4-bit NF4), `SigLIP-2 SO400M`, `Qwen3-VL-8B-Instruct`, `EasyOCR`, FastAPI (`ai-service`) |
| **Backend & Async** | FastAPI, Pydantic, SQLAlchemy 2, Alembic, PostgreSQL 16, Celery, Redis 7 |
| **Search & Storage** | Qdrant `v1.12.4` (versioned vector collections), MinIO (`cgr.dev/chainguard/minio`), custom Vietnamese BM25 + RRF |
| **Frontend** | Next.js `15.5.12`, React 19, TypeScript |
| **Packaging & CI** | Docker, Docker Compose (`--profile gpu` / CPU-only), GitHub Actions (lint, tests, frontend build, CPU/GPU image builds) |

## Verified Benchmark Results & Limitations

All acceptance thresholds are immutable and evaluated strictly against frozen or disjoint splits. See [docs/EVALUATION.md](docs/EVALUATION.md) for complete protocols, confidence intervals, ablations, and artifact provenance.

### Retrieval & Visual QA

| Benchmark | Model / Configuration | Key Metrics | Status |
|---|---|---|---|
| `MSVD-Vi` test (`175` clips / `875` queries) | `SigLIP-2` + `R2_dual_lora` (`4f mean`) | `R@1=0.6720`, `R@5=0.8983`, `R@10=0.9349`, `MRR=0.7718`, `nDCG@10=0.8097` | **PASS** |
| `UIT-OpenViIC` test (`2,001` imgs / `10,000` queries, zero-shot) | `SigLIP-2` + `R2_dual_lora` | `T2I R@1=0.3948`, `R@5=0.6274`, `MRR=0.5030`, `I2T Hit@1=0.5847` | **PASS** |
| `ViInfographicVQA` `frozen_50` Oracle QA-S (`32px` grid) | `Qwen3-VL-8B` + `FullCorpus_final` | `ANLS=0.7537`, `Paper=0.7620`, `Single=0.9019`, `Multi=0.6055` | **PASS** |
| `ViInfographicVQA` `frozen_50` RAG (`k=3`) | `r1_ocr_bm25` + `FullCorpus_final` | `R@5=0.8767` (target `≥ 0.90`), `ANLS=0.5704` (target `≥ 0.68`) | **FAIL** |
| `ViInfographicVQA` disjoint `val_300` holdout (`120`) | `Oracle QA-S` / `r1_ocr_bm25 k=3` | Oracle `ANLS=0.6706` (`Multi=0.5758`); RAG `R@5=0.7313`, `ANLS=0.4561` | **FAIL** |
| Selective answering (`A2_full`, `thr=0.7755`, zero tuning) | Transfer to `val_300` holdout (`120+20`) | Coverage `90.00%` (`≥ 85%`), verified neg refusal `100.00%` (`≥ 90%`) | **PASS** |
| Claim-level semantic grounding | `ViInfographicVQA` | Missing human claim-span annotations | **NOT_EVALUATED** |

### Single-T4 Serving & Live End-to-End Validation

| Check | Measured Result | Threshold | Status |
|---|---|---|---|
| Live Qdrant `ANN Recall@10` vs exact (`2,001` imgs / `200` queries) | `1.0000` | `≥ 0.98` | **PASS** |
| Functional & security journeys (auth, upload, ingest, search, QA, retry, purge, RBAC) | `9/9` functional, `3/3` security, `0` orphans | `100%` | **PASS** |
| Warm HTTP search `P95` / `QA-S c=1` HTTP `P95` | `24.74 ms` / `9,341.51 ms` | `≤ 500 ms` / `≤ 15,000 ms` | **PASS** |
| Sustained mixed stress (`c=4`, `≥ 15 min`, live HTTP) | `324/324` (`100.0%`), peak VRAM `69.69%`, mem growth `4.12%` | `≥ 99%`, `≤ 90%`, `≤ 5%` | **PASS** |
| Shutdown VRAM release | `100.0%` freed (`0 MB` remaining) | `≥ 95%` | **PASS** |
| Schema & citation reference validity | `100.0%` | `≥ 99%` | **PASS** |
| Local Docker Compose CPU stack + Browser E2E | Auth, MinIO upload, Celery ingest, Library, fail-closed `503` (`~464 MiB` RAM) | Functional & zero console errors | **PASS** |
| Local Docker Compose `--profile gpu` deployment | Requires NVIDIA GPU (`≥ 16 GB` VRAM); covered natively on Kaggle T4 | Target GPU host required | **NOT_EVALUATED** |

### Known Limitations

- **Locked-model RAG ceiling:** Even with `Oracle` images on the disjoint `val_300` holdout, `FullCorpus_final` reaches `ANLS=0.6706` (`multi=0.5758`). Closing the gap to `RAG ANLS ≥ 0.68` / `Evidence R@5 ≥ 0.90` requires new training/model upgrades outside the frozen release.
- **Single vs. multi-image trade-off:** `FullCorpus_final` (`16,119` QA) excels on single-image accuracy and latency; `ExpA_final` is kept as a rollback artifact for multi-image-heavy workloads.
- **Small frozen QA subset & missing audio/spans:** `frozen_qa.json` contains `50` items (`25` single + `25` multi); `MSVD-Vi` clips have no audio streams (ASR is implemented but not WER-benchmarked); `ViInfographicVQA` lacks claim-level span annotations.

## Repository Structure

```text
apps/
  api/          # FastAPI routes, SQLAlchemy models, Alembic migrations, S3/Qdrant adapters, services
  worker/       # Thin Celery CPU worker (ingest, purge, outbox dispatch, lease recovery)
  web/          # Next.js 15.5.12 + React 19 + TypeScript UI
src/vietmedia/  # Canonical production AI runtime (zero apps/ or offline/ imports)
  config/       # Typed ReleaseLock, RuntimePolicy domain schemas, fail-closed policy loader
  grounding.py  # EvidenceItem, QAClaim, GroundingAudit, citation checks
  perception/   # Media probing, shot detection, keyframes, EasyOCR/PaddleOCR, ASR
  retrieval/    # SigLIP-2 encoder, exact top-k, Vietnamese BM25, RRF, routing
  qa/           # Qwen3-VL adapter, dynamic resolution, Option C wrapper, RAG & selective policy
  serving/      # DeadlineScheduler, model loader, bounded dispatch, AIRuntime, internal FastAPI app
offline/        # Research, training, evaluation, release & Kaggle CLI (excluded from prod images)
  datasets/     # Dataset audit and corpus builders
  training/     # Unified SigLIP-2 & Qwen3-VL QLoRA trainers and checkpoint resume
  evaluation/   # Shared evaluators and modular validation suites
  release/      # Portable release bundle packager/verifier
  kaggle/       # Kaggle CLI controller and thin remote entrypoints
configs/        # models.json, datasets.plan.json, stages.json, releases/{release_lock,runtime_policy}.json
deployment/     # docker-compose.yml, Dockerfile.{api,worker,web}
tests/          # unit/{ai,data,infra}/ and integration/
docs/           # ARCHITECTURE, AI_PIPELINE, EVALUATION, DEPLOYMENT, API
```

## Installation, Configuration & Usage

### Local Verification (CPU)

```powershell
ruff check apps src offline tests
ruff format --check apps src offline tests
python -m offline.check_code_quality
vulture apps src offline --min-confidence 80 --exclude "*/migrations/*,*/__pycache__/*"
mypy --config-file pyproject.toml --follow-imports=skip src/vietmedia apps/api apps/worker
python -m compileall -q apps src offline tests
python -m unittest discover -s tests -q

# Frontend checks (apps/web)
npm --prefix apps/web run typecheck
npm --prefix apps/web run lint
npm --prefix apps/web run build
```

### Docker Compose Deployment

Copy `.env.example` to `.env`, set strong secrets (`POSTGRES_PASSWORD`, `VMS_S3_ACCESS_KEY`, `VMS_S3_SECRET_KEY`, `VMS_AUTH_JWT_SECRET`, `VMS_AI_SERVICE_TOKEN`), and place the locked release bundle at the path configured by `VMS_RELEASE_BUNDLE_HOST_DIR`. Resource limits (`mem_limit`, `cpus`), `VMS_AI_GPU_CONCURRENCY=1`, and lazy model loading (`VMS_AI_PRELOAD_MODELS=false`) are configured by default in [deployment/docker-compose.yml](deployment/docker-compose.yml).

```powershell
Copy-Item .env.example .env

# Full stack with single-GPU-owner ai-service (requires >= 16 GB NVIDIA VRAM):
docker compose -f deployment/docker-compose.yml --profile gpu up --build -d

# Resource-saving CPU-only demo stack (UI, Auth, Upload, MinIO, Postgres, Qdrant, Celery; AI endpoints fail closed with 503):
docker compose -f deployment/docker-compose.yml up --build -d
```

Default ports: Web UI `3000`, API `8000`, Qdrant `6333`, MinIO API/Console `9000`/`9001`.

### Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, data flows, concurrency, and security boundaries.
- [docs/AI_PIPELINE.md](docs/AI_PIPELINE.md) — Retrieval, OCR, Visual QA, selective answering, training, and serving internals.
- [docs/EVALUATION.md](docs/EVALUATION.md) — Evaluation protocols, verified benchmarks, ablations, and artifact provenance.
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Environment configuration, deployment, operations, and Kaggle CLI execution.
- [docs/API.md](docs/API.md) — Public REST API and internal `ai-service` contracts.

Secrets, `.env`, `runs/`, `data/`, `releases/`, and `*.safetensors` are excluded from Git. Released under the [Apache License 2.0](LICENSE).
