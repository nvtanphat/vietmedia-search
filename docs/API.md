# API Contracts

VietMedia Search exposes a public multi-tenant REST API (`apps/api`, default `:8000`) and a private internal inference API (`ai-service`, default `:8100`).

## Authentication & Error Semantics

- **Public routes:** Bearer JWT returned by `/v1/auth/register` or `/v1/auth/login` (`Authorization: Bearer <token>`).
- **Workspace isolation:** All workspace-scoped routes verify membership; unauthorized cross-workspace asset access returns `404` (non-enumeration) or `403`.
- **Internal routes (`/internal/*`):** Require `X-Internal-Token` matching `VMS_AI_SERVICE_TOKEN` (constant-time comparison; returns `401` when missing or invalid).
- **Backpressure:** When the GPU queue is full or the deadline expires, `ai-service` returns controlled rejection/timeout errors without silent fallbacks or dropped slots.

## Public REST API (`apps/api`)

### Health & Observability

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health/live` | None | Liveness probe (`200 OK`) |
| `GET` | `/health/ready` | None | Readiness probe verifying DB, Redis, Qdrant, MinIO, and `ai-service` policy parity (`503` if degraded) |
| `GET` | `/metrics` | None | Prometheus-compatible runtime metrics |

### Authentication & Workspaces

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/v1/auth/register` | `201` | Create user + default workspace; returns JWT and workspaces |
| `POST` | `/v1/auth/login` | `200` | Authenticate email/password; returns JWT and workspaces (`401` on bad credentials) |
| `GET` | `/v1/auth/me` | `200` | Return authenticated user profile and accessible workspaces |
| `POST` | `/v1/workspaces` | `201` | Create a new workspace owned by caller |
| `GET` | `/v1/workspaces` | `200` | List workspaces accessible to caller |

### Assets & Uploads

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/v1/assets/uploads` | `201` | Create upload intent (`workspace_id`, `filename`, `mime`, `size_bytes`, `sha256`, `idempotency_key`); returns presigned `PUT` URL and `idempotent_replay` flag |
| `POST` | `/v1/assets/{asset_id}/complete` | `202` | Confirm upload and enqueue async ingestion job |
| `GET` | `/v1/assets` | `200` | List assets in authorized workspace |
| `GET` | `/v1/assets/{asset_id}` | `200` | Get asset metadata, segments, and artifacts |
| `POST` | `/v1/assets/{asset_id}/reindex` | `202` | Enqueue reindexing job for asset |
| `DELETE` | `/v1/assets/{asset_id}` | `202` | Enqueue fenced purge job removing Qdrant vectors, MinIO objects, and DB refs |

### Jobs

| Method | Path | Status | Description |
|---|---|---|---|
| `GET` | `/v1/jobs/{job_id}` | `200` | Poll job state (`QUEUED`, `RUNNING`, `READY`, `FAILED_RETRYABLE`, `FAILED_TERMINAL`) |
| `POST` | `/v1/jobs/{job_id}/retry` | `202` | Retry a `FAILED_RETRYABLE` job |

### Search & Visual QA

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/v1/search` | `200` | Multimodal semantic/hybrid search (`workspace_id`, optional `query`, optional `query_image_b64`/`query_bbox`/`image_weight`, `target_kind` in `image`/`video`/`audio`, `top_k`, `mode`); returns winning segment metadata (`segment_kind`, `unit_key`, `bbox`, `matched_modality`, `snippet`), `degraded`/`degraded_reason`, and active `index_generation` |
| `POST` | `/v1/qa` | `200` | Grounded Visual QA (`workspace_id`, `question`, optional `asset_ids` for `QA-S` vs omitted for workspace RAG `QA-C0`); returns `status` (`answered` / `insufficient_evidence`), `answer_vi`, `citations` (with `media_type`, `start_ms`/`end_ms`, optional `bbox`), `schema_valid`, `semantic_claim_support_status` (`unannotated_not_evaluated`), `latency_ms`, and `latency_breakdown_ms` |

## Internal AI Service API (`src/vietmedia/serving/app.py`)

| Method | Path | Auth | Body Constraints | Description |
|---|---|---|---|---|
| `GET` | `/health/live` | None | — | Liveness check |
| `GET` | `/health/ready` | None | — | Reports model readiness, `config_hash`, `runtime_policy_checksum`, `active_generation` |
| `GET` | `/internal/meta` | `X-Internal-Token` | — | Active generation, loaded vs effective adapter SHA-256s, activation flags |
| `POST` | `/internal/embed/text` | `X-Internal-Token` | `texts` (`1..64`) | L2-normalized `SigLIP-2` text embeddings (`dim=1152`) |
| `POST` | `/internal/embed/pil-images` | `X-Internal-Token` | `images_b64` (`1..16`) | L2-normalized `SigLIP-2` image embeddings (`dim=1152`) |
| `POST` | `/internal/qa` | `X-Internal-Token` | `images_b64` (`1..4`), `evidence` (`1..4`), `qa_mode` (`QA-S`/`QA-C0`/`QA-C1`), `return_logprobs` | Grounded `Qwen3-VL-8B` answer, cited evidence IDs, optional `mean_logprob` |
| `POST` | `/internal/selective` | `X-Internal-Token` | `question_vi`, `candidate_answer`, `images_b64` (`1..4`), `ocr_snippets`, `retrieval_signals`, `mean_logprob` | Base-model sufficiency/verification + calibrated `A2_full` decision |
