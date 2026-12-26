# System Architecture

VietMedia Search separates interactive web/API services, asynchronous CPU ingestion, single-GPU AI inference, and offline research into explicit runtime and package boundaries.

## Component Topology

```mermaid
flowchart LR
  subgraph Client
    WEB["apps/web\nNext.js 15.5 + TypeScript"]
  end
  subgraph Control["CPU Control & Data Plane"]
    API["apps/api\nFastAPI + AuthZ + Services"]
    WORKER["apps/worker\nCelery CPU Worker"]
    PG[("PostgreSQL 16\nMetadata, Jobs, Outbox")]
    QD[("Qdrant v1.12.4\nVersioned Vectors")]
    S3[("MinIO / S3\nMedia & Thumbnails")]
    REDIS[("Redis 7\nBroker & Cache")]
  end
  subgraph GPU["Sole GPU Owner"]
    AI["ai-service\nFastAPI + DeadlineScheduler"]
    M1["SigLIP-2 SO400M\n+ R2 Dual LoRA"]
    M2["Qwen3-VL-8B NF4\n+ FullCorpus LoRA"]
  end

  WEB --> API
  API --> PG
  API --> QD
  API --> S3
  API --> REDIS
  REDIS --> WORKER
  WORKER --> PG
  WORKER --> QD
  WORKER --> S3
  API -->|"HTTP /internal/*\nX-Internal-Token"| AI
  WORKER -->|"HTTP /internal/*"| AI
  AI --> M1
  AI --> M2
```

## Service Responsibilities

| Service | Package | Runtime | Primary Responsibility |
|---|---|---|---|
| **Web UI** | `apps/web` | Node.js / Next.js | Auth, workspace switching, upload progress (image/video/audio), media library, semantic + image-to-image + region search, audio/video moment playback, Visual QA with citations (`src/lib/{api,storage,types}.ts`) |
| **API** | `apps/api` | CPU (FastAPI) | JWT auth, RBAC, upload intents, job creation/retry, routed hybrid/multimodal search orchestration, segment-aware grounded QA orchestration, health/metrics |
| **Worker** | `apps/worker` | CPU (Celery) | Asynchronous media probing, shot/keyframe/region/OCR extraction, embedding calls to `ai-service`, atomic multi-segment Qdrant batch upserts, outbox dispatch, lease recovery, delete/purge |
| **AI Service** | `src/vietmedia/serving` | GPU (1× Tesla T4) | Sole owner of `SigLIP-2` and `Qwen3-VL-8B` (plus future evictable audio slots via `ModelResidencyManager`); bounded deadline scheduling, adapter SHA-256 verification, optional model preloading |
| **Offline Suite** | `offline/` | Kaggle / CLI only | Dataset audits, fine-tuning, evaluation, multimodal ablations (`offline/evaluation/multimodal/`), release bundling, remote execution (excluded from production Docker images) |

## Dependency & Isolation Boundaries

Strict unidirectional imports are enforced by unit tests and CI AST checks:

- `apps/api`, `apps/worker` → `src/vietmedia`
- `offline/*` → `src/vietmedia`
- `src/vietmedia` **must never** import `apps/` or `offline/`.
- `apps/` **must never** import `offline/`.
- `deployment/Dockerfile.{api,worker}` and `.dockerignore` exclude `offline/`, `runs/`, `data/`, `releases/`, `.env`, and `*.safetensors`.

## Core Data Flows

1. **Upload & Ingestion**
   - Client requests `POST /v1/assets/uploads` with file metadata, SHA-256 digest, and `idempotency_key`. Duplicate uploads return `idempotent_replay=true` without re-writing objects.
   - Client uploads bytes directly to MinIO via presigned URL, then calls `POST /v1/assets/{id}/complete`.
   - API records a durable `jobs` row and transactional `outbox_events` entry; Celery dispatches `ingest_asset`.
   - Worker atomically claims the job via `UPDATE ... RETURNING` with a monotonic fencing token (`owner = worker_id:attempt`), probes media (`ffprobe`/OpenCV), builds segments (global/shot/keyframe/optional region crops) with stable `unit_key` and `parent_segment_id`, extracts clean `EasyOCR` text and `spans_json` when enabled, calls `ai-service` for embeddings, batch-upserts vectors to Qdrant (`visual_vi`, optional separate 512-d `audio_clap`) tagged with `generation` and `owner`, and marks `Asset`/`Job` `READY` once after the full batch commits.

2. **Hybrid & Multimodal Search**
   - API validates workspace membership, resolves active `index_generation` (which includes V3 feature-extraction flags when enabled), embeds the Vietnamese text query and/or optional reference image (`query_image_b64`, optional `query_bbox`) via `ai-service`, queries Qdrant (`workspace_id` + `generation` + `target_kind` filter), and fuses dense/lexical (`ocr`/`asr`) rankings via rank-space fusion (`rrf`, `weighted_rrf`, or `query_adaptive`) while preserving the winning child segment.

3. **Grounded Visual QA**
   - **Targeted (`QA-S`):** Client passes explicit `asset_ids` inside the authorized workspace; API fetches media from MinIO and forwards images to `ai-service` `/internal/qa`.
   - **Workspace RAG (`QA-C0`):** API retrieves top-`k` candidate segments using the active `RuntimePolicy` (`r1_ocr_bm25`, `fixed_k3` over clean OCR text), pins QA evidence loading to the exact retrieved `segment_id`/`asset_version_id`/`generation` (cropping region `bbox` or seeking to the video segment window), computes real visual similarity signals when selective answering is active, executes `/internal/qa`, runs `/internal/selective` (`A2_full`), and returns structured answer, evidence citations, latency breakdown (`retrieval_ms`, `media_load_ms`, `qa_inference_ms`, `selective_verify_ms`, `total_ms`), and `semantic_claim_support_status`.

See [MULTIMODAL_SPEC.md](MULTIMODAL_SPEC.md) for the additive schema migration (`0003_v3_multimodal_foundation`), multi-vector design, and candidate manifests.

4. **Reindex, Retry & Purge Consistency**
   - Stale workers holding superseded fencing tokens cannot overwrite newer DB state or delete newer Qdrant points.
   - `DELETE /v1/assets/{id}` enqueues a fenced purge task that removes Qdrant points, MinIO objects (`delete_object` per key for `botocore`/MinIO compatibility), and database references with zero orphan vectors.
   - If a purge or ingest step fails, `fail_job_fenced(...)` releases the fence cleanly and records retryable/terminal state.

## Security & Multi-Tenancy

- Passwords hashed with `scrypt`; bearer JWTs signed with HMAC-SHA256 (`VMS_AUTH_JWT_SECRET`).
- All workspace resources enforce membership checks via `require_workspace_role`. Non-members receive `404` on asset lookups/mutations to prevent UUID enumeration.
- Internal `ai-service` endpoints (`/internal/*`) require constant-time matched `X-Internal-Token` (`VMS_AI_SERVICE_TOKEN`).
- Presigned S3 URLs point to a private MinIO bucket (`mc anonymous set none`).
