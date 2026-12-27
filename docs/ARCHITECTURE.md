# System Architecture

VietMedia Search separates interactive web/API services, asynchronous CPU ingestion, single-GPU AI inference, and offline research into explicit runtime and package boundaries.

## Component Topology

```mermaid
flowchart LR
  subgraph Client
    WEB["apps/web\nEvidence Studio (Next.js 15.5)"]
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
    AI["ai-service\nDeadlineScheduler + ModelResidencyManager"]
    M1["SigLIP-2 SO400M\nR2 (default) / FULL_J2 (cand)"]
    M2["Qwen3-VL-8B NF4\nFullCorpus / Balanced (cand)"]
    M3["Qwen3-VL-Reranker-2B\n(cand, sequential swap)"]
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
  AI -.->|"opt-in /internal/rerank"| M3
```

## Service Responsibilities

| Service | Package | Runtime | Primary Responsibility |
|---|---|---|---|
| **Web UI** | `apps/web` | Node.js / Next.js | Evidence Studio UI (Stitch design, 90% density), JWT auth, workspace switching, upload queue, media library inspector, search (text/image/region/video/audio) with clickable `<MomentStrip>` chips and `AbortController` guards, moment/audio playback, grounded QA with user+workspace-isolated history (`src/lib/qa-history.ts`) |
| **API** | `apps/api` | CPU (FastAPI) | JWT auth, RBAC, upload intents, job creation/retry, routed hybrid/multimodal search, segment-aware grounded QA accepting `evidence_refs` (`segment_id`, `start_ms`, `end_ms`, `bbox`), fail-closed reranker orchestration |
| **Worker** | `apps/worker` | CPU (Celery) | Asynchronous media probing, shot/keyframe/region/OCR extraction, embeddings via `ai-service`, atomic multi-segment Qdrant batch upserts, outbox dispatch, lease recovery, purge |
| **AI Service** | `src/vietmedia/serving` | GPU (1× Tesla T4) | Sole owner of `SigLIP-2`, `Qwen3-VL-8B`, and opt-in `Qwen3-VL-Reranker-2B` behind `DeadlineScheduler` and `ModelResidencyManager` (`14,500 MB` budget, sequential swap); SHA-256 verification and fail-closed policy loading |
| **Offline Suite** | `offline/` | Kaggle / Colab / CLI | Dataset audits, training, evaluation, multimodal ablations, release bundling (excluded from production Docker images) |

## Dependency & Isolation Boundaries

Strict unidirectional imports enforced by AST tests and CI:

- `apps/api`, `apps/worker`, `offline/*` → `src/vietmedia`
- `src/vietmedia` **must never** import `apps/` or `offline/`.
- `apps/` **must never** import `offline/`.
- `deployment/Dockerfile.{api,worker}` and `.dockerignore` exclude `offline/`, `runs/`, `data/`, `releases/`, `.env`, and `*.safetensors`.

## Core Data Flows

1. **Upload & Atomic Multi-Segment Ingestion:** Client calls `POST /v1/assets/uploads` (SHA-256 + `idempotency_key`), PUTs directly to MinIO, then calls `POST /v1/assets/{id}/complete`. Worker claims a fenced lease (`worker_id:attempt`), probes media (`ffprobe`/OpenCV), streams video hierarchy via `plan_video_hierarchy()` + `iter_selected_keyframes(batch_size=12)` (`O(batch_size)` PIL RAM), builds segments with stable `unit_key` and `parent_segment_id`, extracts clean `EasyOCR` text + `spans_json`, computes embeddings via `ai-service`, batch-upserts vectors to Qdrant (`visual_vi`, optional separate 512-d `audio_clap`), and commits `Asset`/`Job` `READY` atomically.
2. **Hybrid & Multimodal Search:** Standalone `/v1/search` embeds Vietnamese text and/or reference image (`query_image_b64`, `query_bbox`) via `ai-service`, enforces `workspace_id` + `generation` + `target_kind`, fuses dense/lexical (`ocr`/`asr`) rankings in rank space, preserves winning child segments (`segment_id`, `start_ms`, `end_ms`, `bbox`), and runs canonical coarse-to-fine video moment localization (`fetch_segment_vectors` + `CANONICAL_MOMENT_CONFIG`, opt-in `rerank_moments`). See [AI_PIPELINE.md](AI_PIPELINE.md).
3. **Grounded Visual QA & Optional Multimodal Rerank:** `POST /v1/qa` accepts explicit `evidence_refs` (validating bounds before GPU work, preserving `segment_id`, `start_ms`, `end_ms`, `bbox`, and failing closed on invalid `segment_id`) or runs canonical workspace RAG (`execute_union_search` `BM25(15) ∪ SigLIP-2(5)`, adding CLAP/ASR/moments for non-visual-only queries → `Qwen3-VL-Reranker-2B` → `strict_m3_s_prune` → `Qwen3-VL-8B` → fail-closed `SelectiveAnswerPolicy`). Both `AIRuntime` and `RemoteAIRuntime` call `rerank_candidates(...)` (`POST /internal/rerank`, fail-closed HTTP `503` when enabled and unavailable), swapping `Qwen3-VL-Reranker-2B` (`device_map={"": target_dev}`) and `Qwen3-VL-8B` sequentially on `16 GB` T4 via `ModelResidencyManager` + `malloc_trim(0)` with separate cold-load timeouts (`ai_model_load_timeout_s=180.0`) and `observe_cost=is_slot_resident(slot)` so cold loads never poison the warm `RequestCostModel`. See [AI_PIPELINE.md](AI_PIPELINE.md).
4. **Reindex, Retry & Purge Consistency:** Monotonic fencing tokens block stale workers. `DELETE /v1/assets/{id}` enqueues a fenced purge removing Qdrant points, MinIO objects, and DB references without orphan vectors.

## Security & Multi-Tenancy

- Passwords hashed with `scrypt`; bearer JWTs signed with HMAC-SHA256 (`VMS_AUTH_JWT_SECRET`).
- Membership verified via `require_workspace_role`; non-members receive `404` on asset lookups/mutations.
- Internal `ai-service` endpoints (`/internal/*`) require constant-time matched `X-Internal-Token` (`VMS_AI_SERVICE_TOKEN`); production fails closed with `HTTP 503` when unset, and requests propagate `X-Request-ID`.
- Browser-saved QA sessions in `localStorage` are isolated by `(user_id, workspace_id)` (`vms_qa_history_v2:${userId}:${workspaceId}`).
