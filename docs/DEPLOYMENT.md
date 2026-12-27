# Deployment & Operations

## Prerequisites

- **Hardware (GPU profile):** 1× NVIDIA GPU with `>= 16 GB` VRAM (Tesla T4 class) and NVIDIA Container Toolkit.
- **Software:** Docker Engine + Docker Compose v2.
- **Release Bundle:** Locked bundle (`release_lock.json`, `runtime_policy.json`, and verified LoRA adapters) mounted at `VMS_RELEASE_BUNDLE_HOST_DIR` (default `../releases/vms-v2.1-g4-locked-fullcorpus-16119`), with policy file bind-mounted from `VMS_RUNTIME_POLICY_HOST_FILE` (default `../configs/releases/runtime_policy.json` → `/config/runtime_policy.json:ro`).

## Environment Configuration

Copy `.env.example` to `.env` and populate secrets before starting:

| Variable | Description | Default / Requirement |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | PostgreSQL 16 credentials | Password **required** |
| `VMS_S3_ACCESS_KEY`, `VMS_S3_SECRET_KEY`, `VMS_S3_BUCKET` | MinIO private bucket credentials | Keys **required**, bucket `vietmedia` |
| `VMS_AUTH_JWT_SECRET` | HMAC-SHA256 signing secret | **Required** |
| `VMS_AI_SERVICE_TOKEN` | Shared secret for `X-Internal-Token` | **Required** in production (`HTTP 503` if unset outside dev/test; Compose enforces `:?`) |
| `VMS_RUNTIME_POLICY_HOST_FILE` | Host policy JSON bind-mounted read-only into `/config/runtime_policy.json` | `../configs/releases/runtime_policy.json` |
| `VMS_RUNTIME_POLICY_PATH` | In-container policy path (`runtime_policy_unified_candidate.json` for unified candidate) | `/config/runtime_policy.json` |
| `VMS_AI_ALLOW_CANDIDATE_RELEASE` | Explicit opt-in required when `release_lock.status == "candidate"` (fails closed otherwise) | `false` |
| `VMS_AI_GPU_CONCURRENCY` | Active GPU slots inside `ai-service` | `1` (single T4) |
| `VMS_AI_QUEUE_MAX_SIZE` | Bounded queue before `429` rejection | `8` |
| `VMS_AI_INFERENCE_TIMEOUT_S` | Hot inference deadline (seconds) | `60` |
| `VMS_AI_MODEL_LOAD_TIMEOUT_S` | Additional cold model load/swap deadline added only when slot is not resident | `180` |
| `VMS_ENABLE_OCR` | Enable `EasyOCR` during ingestion | `true` (`.env.example` & Compose default) |
| `VMS_AI_PRELOAD_MODELS` | Preload and verify locked adapters before readiness | `false` |
| `VMS_CORS_ORIGINS` | Allowed browser origins | `http://localhost:3000,http://127.0.0.1:3000` |
| `NEXT_PUBLIC_API_BASE_URL` | API base URL used by `apps/web` | `http://localhost:8000` |

## Starting the Stack

```powershell
Copy-Item .env.example .env

# Full stack with single-GPU-owner ai-service (>= 16 GB NVIDIA VRAM, historical locked 2.1.0):
docker compose --env-file .env -f deployment/docker-compose.yml --profile gpu up --build -d

# Verified unified candidate demo (Joint SigLIP-2 + Qwen3-VL-Reranker-2B + Balanced Qwen3-VL):
# Set in .env:
#   VMS_RELEASE_BUNDLE_HOST_DIR=../releases/vms-unified-joint-bal-rerank2b-candidate
#   VMS_RUNTIME_POLICY_HOST_FILE=../configs/releases/runtime_policy_unified_candidate.json
#   VMS_AI_ALLOW_CANDIDATE_RELEASE=true
docker compose --env-file .env -f deployment/docker-compose.yml --profile gpu up --build -d

# CPU-only stack (UI, Auth, Upload, MinIO, Postgres, Qdrant, Celery; AI endpoints return 503):
docker compose --env-file .env -f deployment/docker-compose.yml up --build -d
```

- Resource caps (`mem_limit`, `cpus`) and lazy loading are pre-configured in [deployment/docker-compose.yml](../deployment/docker-compose.yml).
- **Single-T4 sequential swap & glibc heap trimming:** When enabling `Qwen3-VL-Reranker-2B` (`runtime_policy_unified_candidate.json` or `runtime_policy_rerank_candidate.json`, `enabled=true`), `ModelResidencyManager` (`budget_mb=14500`) swaps `Qwen3-VL-Reranker-2B` FP16 (`4,142–4,200 MB` @ `98k–131k` px) and `Qwen3-VL-8B` NF4 (`13,420 MB` worst-case / `8,908–9,206 MB` single-image `c=1`) sequentially. `Qwen3VLRerankerAdapter.load()` passes `device_map={"": target_dev}` on CUDA (avoiding 4.2 GB CPU heap staging), `Qwen3VLRerankerAdapter.score_candidates()` evaluates cache hits before triggering CUDA model load, and `release_cuda_cache()` invokes `libc.so.6` `malloc_trim(0)` on Linux after eviction. Post-fix 10-cycle stress test (`1,563.07 s`, `110/110` OK, `0` errors): `VmRSS` held at `3,103.2 → 3,108.5 MB` (`+0.17%`, peak HWM `8,329.3 MB`), VRAM reserved flat at `9,206.0 / 14,912.7 MB` (`61.73%`, `0.0%` drift, `99.76%` freed), cache hits while `8B` resident completed in `35.17 ms` P95 (`36.76 ms` selective test), and overload burst rejected `7/12` with `429`. Warm P95s: `search=99.45 ms`, `qa_img=2,311.46 ms`, `qa_vid=4,813.85 ms`, `qa_aud=7,802.31 ms`. Cold swap P95s: `rerank=23,521.76 ms`, `qa_img=95,548.24 ms` (`10/10` cold swaps exceeded `60 s` total deadline and succeeded via `ai_model_load_timeout_s=180`). For interactive low-latency traffic with `reranker.enabled=true`, provision `>= 24 GB` VRAM (L4/A10G).
- **Database migration `0003`:** `_dedupe_legacy_unit_keys()` assigns deterministic `unit_key` values to duplicate legacy `(asset_version_id, generation, kind, NULL)` rows before creating `ix_segments_ver_gen_unit`, and the self-referencing FK is explicitly named `fk_segments_parent_segment_id` for SQLite batch round-trips (verified live on both SQLite and PostgreSQL 16).
- **Pinned GPU dependencies:** `src/vietmedia/serving/requirements-gpu.txt` pins exact versions (`accelerate==1.16.0`, `huggingface-hub==1.33.0`, `qwen-vl-utils==0.0.14`, `transformers==5.20.2`, `bitsandbytes==0.51.0`, `peft==0.21.2`).
- MinIO uses pinned immutable digest `cgr.dev/chainguard/minio@sha256:c993248207127cc1e7d551822093bfc1c23b11b23fa27dea9b97544de95571b7` with bucket init via `minio-init`. Zero `:latest` tags remain in `deployment/docker-compose.yml`.
- Default ports: Web UI `3000`, API `8000`, Qdrant `6333`, MinIO API/Console `9000`/`9001`.

## Verification & Rollback

```powershell
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
curl http://localhost:8000/metrics
```

- **Candidate manifests:** [release_lock_unified_candidate.json](../configs/releases/release_lock_unified_candidate.json) + [runtime_policy_unified_candidate.json](../configs/releases/runtime_policy_unified_candidate.json) (unified Joint SigLIP-2 + `2B` Reranker + Balanced Qwen3-VL candidate, `enabled=true, fallback_on_error=false`), [runtime_policy_candidate.json](../configs/releases/runtime_policy_candidate.json) (multimodal flags), and [runtime_policy_rerank_candidate.json](../configs/releases/runtime_policy_rerank_candidate.json) (historical `ba3d0cee...` pin, `enabled=false, fallback_on_error=false`). Keep default [runtime_policy.json](../configs/releases/runtime_policy.json) active for historical `2.1.0` compatibility; see [RELEASE_DECISION.md](RELEASE_DECISION.md).
- **QA rollback:** Switch QA adapter to `FullCorpus_final` (`7a76c467...`) or `ExpA_final` (`a47564ae...`) via policy override without mutating historical `release_lock.json`.
- **Live E2E Verification:** Canonical FastAPI + `RemoteAIRuntime` + `ai-service` E2E passed **19/19** scenarios (`S01–S19`) on Colab Tesla T4 using `runtime_policy_unified_candidate.json` (`gen=g_df68af39992aaa4d`). Full native stack (`PG16 + Redis + Qdrant v1.12.4 + moto S3 server + Celery EasyOCR=true + FastAPI + ai-service + Next.js 15.5.12`) ingested `12/12` curated demo media, passed temporal moment search (`[15500, 28500] ms`, `reranked=true`), UI multi-segment selection, search cancel, degraded banner, and `/upload`. Post-fix 10-cycle stress (`1,563.07 s`, `110/110` OK, `VmRSS +0.17%`, VRAM `61.73%`, `0.0%` drift, `99.76%` freed, cache hit while `8B` resident `35.17 ms`) and earlier `S20` UI E2E passed on Colab T4. CPU-only Compose stack verified healthy with Edge Playwright Browser E2E (`apps/web/src/app/icon.svg` fixes `/favicon.ico` `404`). **Live Docker Compose GPU E2E** remains **`NOT_EVALUATED`**.

## Remote GPU Execution (Kaggle / Hybrid Demo)

Run reproducible offline GPU suites via [offline/kaggle/cli.py](../offline/kaggle/cli.py) (or Colab CLI when Kaggle GPU slots are full). For laptop demos without a local GPU, `ai-service` can run on Kaggle T4 via the `ai-tunnel` stage (`VMS_AI_SERVICE_URL=https://....trycloudflare.com`); note this is strictly for temporary demos, not production hosting.
