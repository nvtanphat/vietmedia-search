# VietMedia Search

[![CI](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml/badge.svg)](https://github.com/nvtanphat/vietmedia-search/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Next.js 15.5](https://img.shields.io/badge/Next.js-15.5.12-000000?logo=next.js&logoColor=white)](apps/web/package.json)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Self-hosted **Vietnamese multimodal media search and citation-grounded QA engine** across images, infographics, video clips/moments, and audio — built around open-weight models (`<= 8B`), zero paid inference APIs, strict workspace multi-tenancy, and a flat editorial **Evidence Studio** UI.

![VietMedia Search Evidence Studio Overview](docs/assets/demo/overview.gif)

*End-to-end live flow on Tesla T4: bilingual retrieval over curated Vietnamese media, multi-image chart selection, numeric comparison QA (`17,6 > 12,6`), and interactive evidence citation focus.* *(Post-audit code lock notes: see [docs/AI_PIPELINE.md](docs/AI_PIPELINE.md); GPU E2E re-verification after the latest fusion/grounding refactor is `NOT_EVALUATED`.)*

## Core Capabilities

1. **Multimodal Vietnamese Search:** Semantic text-to-image/video search (`SigLIP-2`), clean Vietnamese OCR (`EasyOCR` + Okapi BM25), image-to-image and center-region search, plus audio transcript (`Whisper Large V3 Turbo`) and acoustic event (`LAION-CLAP`) retrieval.
2. **Temporal Moment & Audio Localization:** Streaming chunked decode with real PTS coverage, multi-scale shot-free temporal proposals (`16/32/48 s` + `Soft-NMS`) and opt-in `Qwen3-VL-Reranker-2B` moment reranking, returning explicit `[start_ms, end_ms]` strips and distinct anchor keyframes.
3. **Citation-Grounded QA & Selective Refusal:** Multimodal evidence reranking (`Qwen3-VL-Reranker-2B`), strict candidate pruning (`strict_m3_s_prune`), `Qwen3-VL-8B-Instruct` NF4 reader with `32 px` dynamic resolution, real `mean_logprob` selective refusal, clickable bounding-box/timestamp citations, and live `latency_breakdown_ms`.

## System Architecture

![VietMedia Search System Architecture](docs/assets/architecture.svg)

- **Frontend (`apps/web`):** Evidence Studio (`Next.js 15.5.12`, `React 19`, `TypeScript`), split-pane workspace (`/`, `/library`, `/upload`, `/qa`), multi-segment selection (`evidence_refs` preserving `segment_id`, `start_ms`, `end_ms`, `bbox`), search cancellation (`AbortController`), degraded status banners, and `(user_id, workspace_id)` QA history isolation.
- **Control Plane (`apps/api`, `apps/worker`):** FastAPI REST API, JWT + workspace ACL, presigned SHA-256 uploads (`MinIO`/S3), PostgreSQL 16 + Alembic migrations, Redis 7 + Celery CPU ingestion with fencing tokens and orphan cleanup.
- **Single-GPU AI Service (`src/vietmedia/serving`):** Dedicated `ai-service` owns all GPU models behind `DeadlineScheduler`, bounded queue (`HTTP 429`), and `ModelResidencyManager` (`14,500 MB` budget, Linux `malloc_trim(0)`). `AIRuntime` and `RemoteAIRuntime` implement `RuntimeProtocol` cleanly with fail-closed `HTTP 503` when enabled reranking fails.
- **Strict Code Boundaries:** `src/vietmedia/` never imports `apps/` or `offline/`; `apps/` never imports `offline/`; production Docker images exclude `offline/`.

## Models & Canonical Pipelines

| Modality / Stage | Historical Locked Default (`2.1.0`) | Unified Final Candidate (`release_lock_unified_candidate.json`) |
|---|---|---|
| **Visual / Video Retrieval** | `google/siglip2-so400m-patch14-384` + `R2_dual_lora` (`4f`, `ba3d0cee...`) | `SigLIP-2` + **`FULL_J2_warm_dual_cont_150`** (`8f` clip / `4f` compat, `f376a3bc...`) |
| **On-Screen Text & Lexical** | `EasyOCR` (`lang=vi`) + Vietnamese BM25 | `EasyOCR` + Okapi BM25 + `spans_json` polygon provenance |
| **Video Moment Localization** | 4-frame global fallback | Coarse-to-fine PTS windows + `Soft-NMS` + opt-in `rerank_moments` (`Qwen3-VL-Reranker-2B`) |
| **Speech & Acoustic Audio** | Upload / schema ready *(off in `2.1.0`)* | **`Whisper Large V3 Turbo`** (`41f01f3f...`, FP16) + **`LAION-CLAP`** (`8fa0f1c6...`, `512`-d `audio_clap` + VI→EN map) |
| **Multimodal Reranker** | Disabled | **`Qwen/Qwen3-VL-Reranker-2B`** (`4bd860ac...`, Apache-2.0, cache-before-load, fail-closed `HTTP 503`) |
| **Grounded QA Reader** | `Qwen3-VL-8B` NF4 + `FullCorpus_final` (`7a76c467...`, rollback `ExpA_final` `a47564ae...`) | `Qwen3-VL-8B` NF4 + **`Balanced_warm_pilot`** (`652d6d5b...`) + `BM25(15) ∪ SigLIP-2(5)` + `strict_m3_s_prune` |
| **Selective Gate** | `frozen_a2` (`mean_logprob`) | Calibrated logistic gate (`rerank_top1` + real `mean_logprob` + OCR overlap) |

## Feature Demos

All recordings below were captured via headless Chromium (`1920×1080` downscaled to crisp `1280×720` GIFs) against a live **Colab Tesla T4** backend (`PostgreSQL 16 + Redis + Qdrant v1.12.4 + moto S3 + Celery EasyOCR=true + FastAPI + ai-service GPU + Next.js`) over the curated public-license workspace **`Khám phá Du lịch Việt Nam`**. *(Long cold model-swap wait intervals between `Qwen3-VL-Reranker-2B` and `Qwen3-VL-8B` on T4 are trimmed in the GIFs; actual `latency_breakdown_ms` figures remain visible in the UI and benchmark tables below.)*

| Image & Region Retrieval (`I2I + Crop`) | Temporal Video & Audio Localization | Citation-Grounded QA & Selective Refusal |
| :---: | :---: | :---: |
| ![Image Retrieval Demo](docs/assets/demo/image-retrieval.gif) | ![Temporal Video and Audio Retrieval Demo](docs/assets/demo/temporal-retrieval.gif) | ![Grounded QA and Refusal Demo](docs/assets/demo/grounded-qa.gif) |
| Vietnamese text search, image-to-image lookup (`Hoa đăng Hội An.jpg`), and center-crop visual similarity. | Shot-free moment match (`00:13.5 – 00:28.5` for `"đường phố xe máy Hà Nội"`) + acoustic CLAP match (`"tiếng sóng biển"`). | Answerable numeric comparison with verifiable `[ev_0]`/`[ev_1]` citations + safe refusal on out-of-corpus queries. |

<details>
<summary>Curated Demo Workspace Licenses & Attribution (12 Public Media Items)</summary>

- **Photos (Wikimedia Commons `CC0`):** `Thung lũng Sa Pa.jpg` (`Rice terraces in Vietnam.jpg`, Eerin25), `Vịnh Hạ Long.jpg` (`20190926 Ha Long Bay-40.jpg`, Balon Greyjoy), `Bên hồ Hoàn Kiếm.jpg` (`Hoan Kiem Lake - Hanoi, Vietnam - DSC03693.JPG`, Daderot), `Hoa đăng Hội An.jpg` (`Glowing Paper Lanterns (Unsplash).jpg`, Peter Hershey), `Đêm trên sông Hoài.jpg` (`Hội An, Vietnam (Unsplash E ySzvSJRI).jpg`, Vincent Guth), `Sắc màu phố cổ.jpg` (`Outdoor Light Decor (Unsplash).jpg`, Peter Hershey).
- **Infographics (Self-Rendered):** `Du lịch Việt Nam 2023.png` and `Du lịch Việt Nam 2024.png` — plotted from public tourism statistics reported by *Cục Du lịch Quốc gia Việt Nam* (`12,6M → 17,6M` international; `108,2M → 110M` domestic arrivals).
- **Multi-Scene Video (`40.04 s`, `1280×720` muted H.264):** `Từ vịnh biển đến phố phường.mp4`, composed from `Halong Bay 20220801 060102271.webm` (L. Shyamal, `CC BY-SA 4.0`) and `Hanoi2.webm` (Poiana11, `CC0`).
- **Audio:** `Kỳ nghỉ và trải nghiệm.wav` (Google FLEURS `vi_vn` dev `3719603297869202172.wav`, `CC BY 4.0`); `Bản hòa âm thiên nhiên.wav` (`ESC-10` `sea_waves` + `rain`, `CC BY 3.0`); `Buổi sáng ở làng quê.wav` (`ESC-10` `dog` + `rooster`, `CC BY 3.0`).

</details>

## Verified Benchmarks & Honest Status

Candidate verdict: **`PROMOTE_CANDIDATE_WITH_EXPLICIT_GAPS`** — historical `2.1.0` default lock remains immutable; failing or unevaluated gates are never masked or relaxed. See [docs/EVALUATION.md](docs/EVALUATION.md) and [docs/RELEASE_DECISION.md](docs/RELEASE_DECISION.md) for paired bootstrap CIs, ablations, and SHA-256 manifests.

| Subsystem / Gate | V2.1 Base | Unified Candidate | Gate / Reference | Status |
|---|---:|---:|---|---|
| `UIT-OpenViIC` test T2I (`2,001/10,000`) | `R@1=0.3944`, `R@5=0.6270` | **`R@1=0.5450`, `R@5=0.7749`, `R@10=0.8432`** | `+15.06 pp R@1` (`CI95=[+14.19, +15.96]`) | **`PASS`** |
| `MSVD-Vi` test (`175/875`) | `4f R@1=0.6720`, `R@5=0.8994` | **`4f=0.6789` / `8f=0.6949`**, `MRR=0.7834` | `≤ 1 pp` drop vs locked | **`PASS`** |
| `TACoS` silent moment test (`25` vids / `150` q) | `mIoU=0.1645`, `R@5@0.5=0.2200` | **`mIoU=0.1657`**, **`R@5@0.5=0.3000`** | `R@5@0.5 ≥ 0.30`; `mIoU < 0.20` | **`PARTIAL_PASS`** |
| `FLEURS vi_vn` ASR & `ESC-50` `LAION-CLAP` | `WER=0.1534` *(ASR)* | `WER=0.1534` (`RTF=0.0903`); `CLAP MRR=0.4295` *(VI→EN)* | Non-regressing opt-in branches | **`PASS`** *(opt-in)* |
| `ViInfographicVQA` Oracle (`frozen_50`, `32px`) | `ANLS=0.7537` | **`ANLS=0.7932`** (`S=0.8845`, `M=0.7018`) | `≥ 0.7537` | **`PASS`** |
| `frozen_50` RAG (`Ev R@5` / `ANLS` / `Multi`) | `0.8767` / `0.5704` / `0.4458` | **`0.9400`** / **`0.6769`** / **`0.6093`** | `Ev ≥ 0.90`, `M ≥ 0.60` pass; `ANLS < 0.68` | **`PARTIAL_PASS`** |
| `val300_hold` (`120`) RAG `ANLS` & Selective Gate | `0.4561` | **`0.5467`**, `cov=0.858`, **`ref=1.000`** | `f50 ref=0.800 < 0.90` | **`PARTIAL_PASS`** |
| Single-T4 API E2E (**S01–S19**, `g_df68af39992aaa4d`) | — | **`19/19` multimodal scenarios pass** (`ESC-50`, `FLEURS`, 4-shot video, multi-img/audio QA, `503` fail-closed) | Live T4 host runtime | **`PASS`** *(T4)* |
| Single-T4 10-Cycle Stress (`audit_stress_900s.json`) | — | **`1,563.07 s`**, **`110/110` OK (`0` err)**, `VmRSS +0.17%`, `VRAM 61.73%` (`0%` drift, `99.76%` freed), `7/12` `429` | Cache hit while `8B` resident **`35.17 ms`**; `10/10` cold swaps `> 60 s` | **`PASS`** *(warm/residency)* |
| Full Native Stack E2E + Playwright `1080p` (`moto` S3 + PG16 + Qdrant + Celery `EasyOCR=true`) | — | `12/12` curated assets indexed, moment `[15500, 28500] ms` (`reranked=true`), multi-seg select (`2`), cancel, degraded banner, `/upload` OK | Colab T4 host stack (`moto` S3 server) | **`PASS`** *(native T4)* |
| `semantic_claim_support` / Dynamic Video-RAG / **Live Docker Compose GPU E2E** | — | — | Unannotated / not executed on Docker GPU host | **`NOT_EVALUATED`** |

## Quickstart & Local Verification

```bash
# 1. Copy environment config (CPU-only Compose stack runs ~464 MiB RAM; AI routes return 503):
cp .env.example .env
docker compose --env-file .env -f deployment/docker-compose.yml up --build -d

# 2. Full GPU Compose stack (>= 16 GB NVIDIA VRAM, historical locked 2.1.0 default):
docker compose --env-file .env -f deployment/docker-compose.yml --profile gpu up --build -d

# 3. Full GPU Compose stack with verified unified candidate bundle (set in .env or shell):
#   VMS_RELEASE_BUNDLE_HOST_DIR=../releases/vms-unified-joint-bal-rerank2b-candidate
#   VMS_RUNTIME_POLICY_HOST_FILE=../configs/releases/runtime_policy_unified_candidate.json
#   VMS_AI_ALLOW_CANDIDATE_RELEASE=true
docker compose --env-file .env -f deployment/docker-compose.yml --profile gpu up --build -d

# 4. Run full CI quality, type, unit, and frontend gates locally:
ruff format --check apps src offline tests
ruff check apps src offline tests
python -m offline.check_code_quality
vulture apps src offline --min-confidence 80 --exclude "*/migrations/*,*/__pycache__/*"
mypy --config-file pyproject.toml --follow-imports=skip src/vietmedia apps/api apps/worker
python -m unittest discover -s tests
npm --prefix apps/web run typecheck && npm --prefix apps/web run lint && npm --prefix apps/web run build
```

## Constraints & Operational Limits

- **Single-T4 sequential model swap:** On a `16 GB` T4 (`ModelResidencyManager` budget `14,500 MB`), `Qwen3-VL-Reranker-2B` (`~4.2 GB`) and `Qwen3-VL-8B` NF4 (`~8.9–13.4 GB`) swap sequentially (`20–24 s` and `80–96 s` cold reload via `ai_model_load_timeout_s=180`), exceeding the `60 s` hot SLA (`10/10` cycles). Warm inference P95 stays interactive (`search=99.45 ms`, `qa_img=2.31 s`, `qa_vid=4.81 s`, `qa_aud=7.80 s`). Use `>= 24 GB` VRAM (L4/A10G) to hold both models simultaneously in production.
- **Unmet target thresholds (`FAIL`):** `TACoS` moment localization achieves `R@5@0.5=0.3000` (`PASS`) but `mIoU=0.1657 < 0.20`; `frozen_50` RAG ANLS sits `-0.31 pp` below `0.68` (`0.6769`); small topic-clustered `frozen_50` selective refusal hits `0.80 < 0.90` (`holdout=1.000`).
- **Docker GPU & audio caveats:** Live E2E and stress suites ran natively on Colab Pro T4 (`17.87 CU` cumulative, VM stopped) using `moto` S3 server (`dl.min.io` binary 404); **Live Docker Compose GPU E2E** remains `NOT_EVALUATED`. Non-speech ambient clips processed through Whisper ASR can still emit short hallucinated transcripts when raw speech is absent.

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — Topology, strict import boundaries, security, data flow
- [DATASETS.md](docs/DATASETS.md) — Approved datasets, disjoint splits, licenses, audits
- [AI_PIPELINE.md](docs/AI_PIPELINE.md) — Retrieval fusion, `Qwen3-VL-Reranker-2B`, grounding, selective answering
- [TRAINING.md](docs/TRAINING.md) — Locked & candidate adapters, Joint SigLIP-2 & Balanced QLoRA pipelines
- [EVALUATION.md](docs/EVALUATION.md) — Protocols, immutable thresholds, T4 stress & native E2E provenance
- [API.md](docs/API.md) — Public REST API and internal `ai-service` contracts
- [DEPLOYMENT.md](docs/DEPLOYMENT.md) — Docker Compose, T4 sequential swap, glibc `malloc_trim(0)`, rollback
- [DEVELOPMENT.md](docs/DEVELOPMENT.md) — Naming rules, automated code quality gates, local development
- [RELEASE_DECISION.md](docs/RELEASE_DECISION.md) — Final promotion verdict, gate matrix, and open gaps
- Historical experiment reports live under [docs/experiments/](docs/experiments/).

Secrets, `.env`, `runs/`, `data/`, `releases/`, and `*.safetensors` are excluded from Git. Released under [Apache License 2.0](LICENSE).
