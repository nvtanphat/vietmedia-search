# VietMedia Search

[![CI](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml/badge.svg)](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Next.js 15.5](https://img.shields.io/badge/Next.js-15.5.12-000000?logo=next.js&logoColor=white)](apps/web/package.json)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Self-hosted Vietnamese multimodal media search and citation-grounded QA engine for **images, infographics, video clips/moments, and audio**. Built around open-weight models (`<= 8B`), zero paid external inference APIs, strict workspace multi-tenancy, and a flat editorial **Evidence Studio** frontend.

## Problem & Value

Journalists, analysts, and researchers working with Vietnamese visual and multimedia archives face fragmented workflows: finding exact charts, text-dense infographics, video moments, or spoken evidence across thousands of files, then answering numeric or comparative questions with verifiable citations. VietMedia Search unifies retrieval and grounded QA inside one self-hosted stack compatible with a single `16 GB` GPU (NVIDIA Tesla T4).

## Architecture

![VietMedia Search System Architecture](docs/assets/architecture.svg)

- **Web UI (`apps/web`):** Evidence Studio (`Next.js 15.5.12`, `React 19`, `TypeScript`), warm ivory editorial palette, 3-column split workspace across `/`, `/library`, `/upload`, and `/qa`, passing explicit `evidence_refs` (`segment_id`, `start_ms`, `end_ms`, `bbox`) and isolating saved QA history by `(user_id, workspace_id)`.
- **Control Plane (`apps/api`, `apps/worker`):** FastAPI REST API, JWT auth, workspace ACL, idempotent SHA-256 presigned uploads to MinIO, PostgreSQL 16 + Alembic migrations, Redis 7 + Celery CPU workers with monotonic fencing tokens and purge cleanup.
- **Single-GPU AI Service (`src/vietmedia/serving`):** Dedicated `ai-service` owns `SigLIP-2`, `Qwen3-VL-8B`, and opt-in `Qwen3-VL-Reranker-2B` behind `DeadlineScheduler` and `ModelResidencyManager` (`14,500 MB` budget, sequential swap on `16 GB` T4). `AIRuntime` and `RemoteAIRuntime` share `RuntimeProtocol` with zero silent fallback when reranking is enabled (`HTTP 503`).
- **Strict Boundaries:** `src/vietmedia/` never imports `apps/` or `offline/`; `apps/` never imports `offline/`; production Docker images exclude `offline/`.

## Multimodal Pipelines

| Modality / Stage | Production Default (`runtime_policy.json`) | Opt-In Candidate Extensions |
|---|---|---|
| **Image Retrieval (T2I / I2T)** | `SigLIP-2 SO400M Dual-LoRA` (`1152`-d `visual_vi`) | Region/crop `I2` fusion (`0.6` global + `0.4` best region) & crop I2I |
| **Infographic Text Search** | Clean `EasyOCR` (`lang=vi`) + Vietnamese Okapi BM25 | Polygon span provenance (`spans_json`) |
| **Video Retrieval** | `SigLIP-2` 4-frame uniform mean pooling | Streaming `plan_video_hierarchy` + `8f` clip + coarse-to-fine shot-free `16/32/48s` `max` (`beta=0.5`, `smooth=5`, Soft-NMS, opt-in `rerank_moments`) |
| **Audio Intelligence** | Upload/playback schema ready | **`Whisper Large V3 Turbo`** (`41f01f3f...`, FP16) + **`LAION-CLAP`** (`8fa0f1c6...`, separate `512`-d `audio_clap` collection + diacritic-normalized VI→EN map) |
| **RAG Reranking** | Disabled by default | **`Qwen/Qwen3-VL-Reranker-2B`** (inference-only binary head, `/internal/rerank`, fail-closed `HTTP 503`) |
| **Grounded QA** | `Qwen3-VL-8B-Instruct` NF4 (`FullCorpus_final`, `1.2M`, `32px` grid) | **`Balanced_warm_pilot`** (`800` rows `50/50`) + `strict_m3_s_prune` + calibrated `rerank_top1` selective gate (`QA-C0` & `QA-S`, cross-modal ASR/CLAP prompt) |

## Models, Datasets & Checkpoints

- **Historical Locked Defaults ([configs/releases/release_lock.json](configs/releases/release_lock.json)):**
  - `google/siglip2-so400m-patch14-384` + `R2_dual_lora` (`ba3d0cee...`)
  - `Qwen/Qwen3-VL-8B-Instruct` + `FullCorpus_final` (`7a76c467...`), rollback `ExpA_final` (`a47564ae...`)
- **Unified Candidate ([configs/releases/release_lock_unified_candidate.json](configs/releases/release_lock_unified_candidate.json) + [runtime_policy_unified_candidate.json](configs/releases/runtime_policy_unified_candidate.json)):**
  - Retrieval: `SigLIP-2` + **`FULL_J2_warm_dual_cont_150`** (`f376a3bc...`, `8f` clip / `4f` compatible)
  - Reranker: `Qwen/Qwen3-VL-Reranker-2B` (`4bd860ac...`, Apache-2.0; replaces deleted `0.6B`)
  - QA Reader: `Qwen3-VL-8B-Instruct` NF4 + **`Balanced_warm_pilot`** (`652d6d5b...`)
- **Datasets:** `UIT-OpenViIC`, `MSVD-Vi` (no audio tracks), `ViInfographicVQA` (disjoint `val_300` `120/60/120`, `dev_60`, `frozen_50`), plus extension benchmarks `TACoS`, `FLEURS vi_vn`, and `ESC-50`. See [docs/DATASETS.md](docs/DATASETS.md) and [docs/TRAINING.md](docs/TRAINING.md).

## Verified Benchmarks & Honest Status

All numbers come from SHA-256-verified runs on Tesla T4 (`runs/final_opt/sha256_manifest.json` + historical run IDs). Historical default policy stays immutable `2.1.0`; unified candidate decision is **`PROMOTE_CANDIDATE_WITH_EXPLICIT_GAPS`** (see [docs/RELEASE_DECISION.md](docs/RELEASE_DECISION.md)).

| Subsystem / Metric | Locked V2.1 Base | Unified Candidate | Gate / Reference | Status |
|---|---:|---:|---|---|
| `UIT-OpenViIC` test T2I (`2,001/10,000`) | `R@1=0.3944`, `R@5=0.6270`, `R@10=0.7141` | **`R@1=0.5450`, `R@5=0.7749`, `R@10=0.8432`** | `+15.06 pp R@1` (`CI95=[+14.19, +15.96] pp`) | **`PASS`** |
| `MSVD-Vi` test (`175/875`) | `4f R@1=0.6720`, `R@5=0.8994` | **`4f=0.6789` / `8f=0.6949`**, `MRR=0.7834` | `≤ 1 pp` drop vs locked | **`PASS`** |
| `TACoS` silent moment test (`25` vids / `150` q) | `mIoU=0.1645`, `R@5@0.5=0.2200` | **`mIoU=0.1657`**, **`R@5@0.5=0.3000`** | `R@5@0.5 ≥ 0.30` pass; `mIoU < 0.20` | **`PARTIAL_PASS`** |
| `FLEURS vi_vn` ASR (`Whisper Turbo` FP16) | `WER=0.1534` | `WER=0.1534`, `RTF=0.0903`, `1,966 MB` | No regression (opt-in) | **`PASS`** *(opt-in)* |
| `ESC-50` `LAION-CLAP` (VI→EN map) | — | `MRR=0.4295` (raw VI `0.0916`, EN `0.8912`) | Requires VI→EN map (opt-in) | **`PASS`** *(opt-in)* |
| `ViInfographicVQA` Oracle (`frozen_50`, `32px`) | `ANLS=0.7537` (`M=0.6055`) | **`ANLS=0.7932` (`S=0.8845, M=0.7018`)** | `≥ 0.7537` | **`PASS`** |
| `frozen_50` RAG `Evidence R@5` | `0.8767` | **`0.9400`** (`BM25(15) ∪ SigLIP(5) + 2B`) | `≥ 0.93` | **`PASS`** |
| `frozen_50` E2E RAG `ANLS` | `0.5704` (`M=0.4458`) | **`0.6769`** (`paper=0.6818`, **`M=0.6093`**) | `Multi ≥ 0.60` pass; `ANLS -0.31 pp` vs `0.68` | **`PARTIAL_PASS`** |
| `val300_hold` (`120`) E2E RAG `ANLS` | `0.4561` | **`0.5467`** (`S=0.5352, M=0.5564`) | `+9.06 pp` vs V3.1; `+1.36 pp` vs `FC` | **`IMPROVED`** |
| Selective gate (real logprobs, `thr=0.35`) | `cov=0.7333` *(V3.2)* | `hold`: **`cov=0.858, ref=1.000`**; `f50`: `0.940 / 0.800` | `cov ≥ 0.85, ref ≥ 0.90` | **`PARTIAL_PASS`** |
| Single-T4 live E2E (**S01–S19**, unified candidate `g_df68af39992aaa4d`) | Search `24.74 ms`, `69.7%` VRAM | **19/19 `PASS`**: audio `ESC-50` + `FLEURS vi_vn`, multi-shot video+audio, multi-image QA, audio-only & cross-modal QA, `QA-C0`/`QA-S` refusal, `404`/`422`/`503` fail-closed | Cold `2B↔8B` swap `~12s / ~91s` (`model_load_timeout_s=180`) | **`PASS`** *(19/19 T4)* |
| Single-T4 10-cycle stress (`audit_stress_900s.json`) | — | **`1,390.86 s`, `100/100` OK (`0` err)**: `VmRSS` `3,053.6 → 3,119.4 MB` (`+2.15%`, `device_map` + `malloc_trim(0)`), VRAM `9,256.0 / 14,912.7 MB` (`62.07%`, `0.0%` drift, `99.76%` freed), overload `7/12` `429` | Warm P95: search `99.4 ms`, rerank `539.7 ms`, QA img/vid/aud `8.1/4.7/7.3 s`; `10/10` cold swaps `> 60 s` | **`PASS`** *(warm/residency)* |
| **S20** Live GPU Browser E2E (Playwright Chromium, `127.0.0.1` in-VM, SQLite + local-path Qdrant, `enable_ocr=false`) | — | Login, search (`39.jpg` top-1), live `QA-C0` **`"68,6 triệu đồng/lượng"`** (`108.6 s` cold swap, `bbox=[0.15,0.15,0.85,0.85]`), `/qa` history, `/upload` & `/library` `200`, `console_errors=[]` | Zero public tunnel; distinct from Docker Compose GPU E2E | **`PASS`** *(in-VM T4)* |
| Live Browser E2E (CPU Docker Compose, Edge Playwright) | — | `/`, `/library`, `/upload`, `/qa` `200`, auth, upload, mobile `390×844` ok, AI `503` fail-closed | `apps/web/src/app/icon.svg` added for favicon | **`PASS`** *(CPU UI)* |
| `semantic_claim_support` / Dynamic Video-RAG / Full Audio-RAG / Live Docker Compose GPU E2E | — | — | Unannotated / not executed on Docker GPU host | **`NOT_EVALUATED`** |

## Quickstart & Local Checks

```bash
# Copy environment config and run CPU-only Docker stack (~464 MiB RAM; AI endpoints return 503):
cp .env.example .env
docker compose --env-file .env -f deployment/docker-compose.yml up --build -d

# Full stack with single-GPU-owner ai-service (>= 16 GB NVIDIA VRAM, historical locked 2.1.0):
docker compose --env-file .env -f deployment/docker-compose.yml --profile gpu up --build -d

# Full stack with verified unified candidate bundle (set in .env or shell):
#   VMS_RELEASE_BUNDLE_HOST_DIR=../releases/vms-unified-joint-bal-rerank2b-candidate
#   VMS_RUNTIME_POLICY_HOST_FILE=../configs/releases/runtime_policy_unified_candidate.json
#   VMS_AI_ALLOW_CANDIDATE_RELEASE=true
docker compose --env-file .env -f deployment/docker-compose.yml --profile gpu up --build -d

# Run CI quality gates locally
ruff format --check apps src offline tests
ruff check apps src offline tests
python -m offline.check_code_quality
vulture apps src offline --min-confidence 80 --exclude "*/migrations/*,*/__pycache__/*"
mypy --config-file pyproject.toml --follow-imports=skip src/vietmedia apps/api apps/worker
python -m unittest discover -s tests
npm --prefix apps/web run typecheck && npm --prefix apps/web run lint && npm --prefix apps/web run build
```

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — System topology, service boundaries, data flows, security
- [DATASETS.md](docs/DATASETS.md) — Approved datasets, disjoint splits, licenses, audits
- [AI_PIPELINE.md](docs/AI_PIPELINE.md) — Unified retrieval stack, `Qwen3-VL-Reranker-2B`, grounding, selective answering
- [TRAINING.md](docs/TRAINING.md) — Locked & candidate checkpoints, Joint SigLIP-2 & Balanced QLoRA pipelines
- [EVALUATION.md](docs/EVALUATION.md) — Protocols, immutable thresholds, verified results & CIs
- [API.md](docs/API.md) — Public REST API and internal `ai-service` contracts
- [DEPLOYMENT.md](docs/DEPLOYMENT.md) — Docker Compose, single-T4 sequential swap, remote GPU demos
- [DEVELOPMENT.md](docs/DEVELOPMENT.md) — Naming rules, code quality gates, local dev workflow
- [RELEASE_DECISION.md](docs/RELEASE_DECISION.md) — Final promotion verdict, gate matrix, and open gaps
- Historical experiment reports live in [docs/experiments/](docs/experiments/).

Secrets, `.env`, `runs/`, `data/`, `releases/`, and `*.safetensors` are excluded from Git. Released under [Apache License 2.0](LICENSE).
