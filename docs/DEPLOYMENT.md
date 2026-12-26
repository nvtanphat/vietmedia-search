# Deployment & Operations

## Prerequisites

- **Hardware (GPU profile):** 1× NVIDIA GPU with ≥ 16 GB VRAM (Tesla T4 class) with NVIDIA Container Toolkit configured.
- **Software:** Docker Engine + Docker Compose v2.
- **Release Bundle:** Portable locked bundle (`release_lock.json`, `runtime_policy.json`, and verified LoRA adapters) placed at `VMS_RELEASE_BUNDLE_HOST_DIR` (default `../releases/vms-v2.1-g4-locked-fullcorpus-16119`).

## Environment Configuration

Copy `.env.example` to `.env` and populate all required secrets before starting:

| Variable | Description | Default / Requirement |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | PostgreSQL 16 credentials | Password **required** |
| `VMS_S3_ACCESS_KEY`, `VMS_S3_SECRET_KEY`, `VMS_S3_BUCKET` | MinIO private bucket credentials | Keys **required**, bucket `vietmedia` |
| `VMS_AUTH_JWT_SECRET` | HMAC-SHA256 signing secret (`secrets.token_urlsafe(32)`) | **Required** |
| `VMS_AI_SERVICE_TOKEN` | Shared internal secret for `X-Internal-Token` | Recommended in production |
| `VMS_RELEASE_BUNDLE_HOST_DIR` | Host path mounted read-only at `/release` | `../releases/vms-v2.1-g4-locked-fullcorpus-16119` |
| `VMS_AI_GPU_CONCURRENCY` | Active GPU slots inside `ai-service` | `1` (single T4) |
| `VMS_AI_QUEUE_MAX_SIZE` | Bounded waiting queue before controlled rejection | `8` |
| `VMS_AI_INFERENCE_TIMEOUT_S` | End-to-end inference deadline (seconds) | `60` |
| `VMS_ENABLE_OCR` | Enable `EasyOCR` extraction during ingestion | `false` (`true` for infographic RAG) |
| `VMS_AI_PRELOAD_MODELS` | Preload and verify both locked adapters before readiness | `false` (set `true` for predictable first request) |
| `VMS_CORS_ORIGINS` | Allowed browser origins | `http://localhost:3000` |
| `NEXT_PUBLIC_API_BASE_URL` | API base URL used by `apps/web` | `http://localhost:8000` |

Never commit `.env`, API tokens, `runs/`, `data/`, `releases/`, or `*.safetensors` to Git.

## Starting the Stack

```powershell
Copy-Item .env.example .env

# Full stack including single-GPU-owner ai-service (recommended):
docker compose -f deployment/docker-compose.yml --profile gpu up --build -d

# CPU-only API/infra stack (ai-service disabled; /health/ready and AI endpoints return 503):
docker compose -f deployment/docker-compose.yml up --build -d
```

### Resource-Constrained & Local Demo Mode

- `deployment/docker-compose.yml` configures explicit `mem_limit` and `cpus` caps per service (`postgres` 512M, `qdrant` 768M, `minio` 512M, `redis` 256M, `api` 768M, `worker-cpu` 1024M, `beat` 256M, `frontend` 512M, `ai-service` 8G), `VMS_AI_GPU_CONCURRENCY=1`, and `VMS_AI_PRELOAD_MODELS=false` (lazy load on first inference request).
- MinIO uses `cgr.dev/chainguard/minio:latest` and bucket initialization runs via `minio-init` (`boto3`) so no legacy Docker Hub `minio/minio` or `minio/mc` image is required.
- On personal machines without an NVIDIA GPU (`>= 16 GB` VRAM), run the CPU-only stack above for UI, Auth, Upload, MinIO, PostgreSQL, Qdrant, and Celery lifecycle demos (~464 MiB live footprint); `/health/ready`, `/v1/search`, and `/v1/qa` fail closed with HTTP `503` (`ai_service_unreachable`) without fabricating AI responses. Full GPU E2E and stress benchmarks run on Kaggle Tesla T4 via `offline/kaggle/cli.py`.

Database migrations (`alembic -c apps/api/migrations/alembic.ini upgrade head`) and MinIO bucket initialization run automatically via the one-shot `migrate` and `minio-init` services before `api` and `worker-cpu` start.

### Default Ports

- Web UI (`apps/web`): `http://localhost:3000`
- API (`apps/api`): `http://localhost:8000`
- Qdrant (`qdrant`): `http://127.0.0.1:6333`
- MinIO API / Console (`minio`): `http://127.0.0.1:9000` / `http://127.0.0.1:9001`

## Post-Start Verification

```powershell
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
curl http://localhost:8000/metrics
```

Verify that:
- `/health/ready` returns `200` (with matching `active_generation`, `runtime_policy_checksum`, and `config_hash`).
- Registering a user, uploading an image, polling the ingestion job to `READY`, searching in Vietnamese, running `/v1/qa`, and deleting the asset all succeed with zero orphan Qdrant points.

## Operational Notes

- **Policy / adapter changes:** Changing the effective retrieval adapter, preprocessing, or V3 feature-extraction flags updates `active_generation` automatically. Reindex assets before switching traffic so vector generations never mix.
- **V3 candidate manifests:** Experimental V3 settings live separately in `configs/releases/v3_candidate_lock.json` and `configs/releases/runtime_policy_v3_candidate.json` (`selective.enabled=false`). Do not switch production traffic to V3 candidate policy until Kaggle T4 ablation and stress gates pass; see [V3_RELEASE_DECISION.md](V3_RELEASE_DECISION.md).
- **Rollback:** Keep `ExpA_final` in the release bundle to roll back QA on multi-image-heavy deployments by updating `runtime_policy.json` (never mutate historical `release_lock.json`).
- **Shutting down cleanly:** `docker compose -f deployment/docker-compose.yml --profile gpu down` stops `ai-service` and releases GPU memory (keep named volumes to preserve DB, vectors, and media).

## Offline GPU Execution via Kaggle CLI

All offline GPU experiments, validation suites, and training jobs execute through [offline/kaggle/cli.py](../offline/kaggle/cli.py):

```powershell
python offline/kaggle/cli.py prepare --stage serving-smoke --owner <kaggle-username> --device t4 --internet `
  --dataset-source <owner>/vms-g4-locked-adapters-private `
  --dataset-source <owner>/vms-viinfographic-test `
  --env VMS_VALIDATION_MODE=final_regression
python offline/kaggle/cli.py push runs/<run_id> --timeout 3600
```

Outputs include `benchmark_report.json`, `per_sample_predictions.jsonl`, `performance_metrics.json`, `failure_report.json`, and a SHA-256 `manifest.json`. Do not expose Kaggle credentials or commit `runs/`.

### Hybrid Live Demo (Local CPU Docker + Kaggle T4 `ai-service`)

When demoing from a laptop without a 16 GB NVIDIA GPU, run `ai-service` on Kaggle T4 behind a Cloudflared HTTPS tunnel and point the local CPU Docker stack (`VMS_AI_SERVICE_URL`) to it:

```powershell
# 1. Prepare and push the Kaggle T4 ai-tunnel stage (match VMS_AI_SERVICE_TOKEN from local .env):
python -m offline.kaggle.cli prepare --stage ai-tunnel --owner <kaggle-username> --device t4 --internet `
  --dataset-source <owner>/vms-g4-locked-adapters-private `
  --env VMS_AI_SERVICE_TOKEN=<same-token-as-local-env> `
  --env VMS_TUNNEL_DURATION_S=3600
python -m offline.kaggle.cli push runs/<run_id> --timeout 4200

# 2. Stream logs until `VMS_AI_TUNNEL_URL=https://....trycloudflare.com` is printed:
kaggle kernels logs -f <owner>/vms-ai-tunnel-<run_id>

# 3. Set VMS_AI_SERVICE_URL in local .env to that URL and start/restart local CPU stack:
docker compose --env-file .env -f deployment/docker-compose.yml up -d
```
