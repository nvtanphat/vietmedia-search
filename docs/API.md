# API Contracts

VietMedia Search exposes a public multi-tenant REST API (`apps/api`, default `:8000`) and a private internal inference API (`ai-service`, default `:8100`).

## Authentication & Error Semantics

- **Public routes:** Bearer JWT returned by `/v1/auth/register` or `/v1/auth/login` (`Authorization: Bearer <token>`).
- **Workspace isolation:** All workspace-scoped routes verify membership; unauthorized cross-workspace asset access returns `404` (non-enumeration) or `403`.
- **Internal routes (`/internal/*`):** Require `X-Internal-Token` matching `VMS_AI_SERVICE_TOKEN` (constant-time comparison; returns `401` when missing or invalid, and fails closed with `503 internal_service_token_not_configured` when unset outside `dev`/`development`/`test`). Echoes `X-Request-ID` across API and `ai-service` with structured timing fields (`queue_wait_ms`, `model_load_ms`, `exec_ms`).
- **Backpressure & fail-closed errors:** Full GPU queues return `429` (`Retry-After: 2`), deadlines return `504`, and unavailable `ai-service` or disabled/failing reranker (`reranker.enabled=true, fallback_on_error=false`) returns `503` without silent fallback.

## Public REST API (`apps/api`)

### Health & Observability

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health/live` | None | Liveness probe (`200 OK`) |
| `GET` | `/health/ready` | None | Readiness probe verifying DB, Redis, Qdrant, MinIO, and `ai-service` policy parity (`503` if degraded) |
| `GET` | `/metrics` | None | Prometheus-compatible runtime metrics (`rate_limited_total`, `timeouts_total`, `search_degraded_total`, `qa_answered_total`, `qa_refusals_total`, latency counters) |

### Authentication & Workspaces

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/v1/auth/register` | `201` | Create user + default workspace; returns JWT and workspaces |
| `POST` | `/v1/auth/login` | `200` | Authenticate email/password; returns JWT and workspaces (`401` on bad credentials) |
| `GET` | `/v1/auth/me` | `200` | Return authenticated user profile and accessible workspaces |
| `POST` | `/v1/workspaces` | `201` | Create a new workspace owned by caller |
| `GET` | `/v1/workspaces` | `200` | List workspaces accessible to caller |

### Assets, Uploads & Jobs

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/v1/assets/uploads` | `201` | Create upload intent (`workspace_id`, `filename`, `mime` for image/video/audio, `size_bytes`, `sha256`, `idempotency_key`); returns presigned `PUT` URL and `idempotent_replay` |
| `POST` | `/v1/assets/{asset_id}/complete` | `202` | Confirm upload and enqueue async ingestion job |
| `GET` | `/v1/assets` | `200` | List assets in authorized workspace |
| `GET` | `/v1/assets/{asset_id}` | `200` | Get asset metadata, segments, and artifacts |
| `POST` | `/v1/assets/{asset_id}/reindex` | `202` | Enqueue reindexing job for asset |
| `DELETE` | `/v1/assets/{asset_id}` | `202` | Enqueue fenced purge job removing Qdrant vectors, MinIO objects, and DB refs |
| `GET` | `/v1/jobs/{job_id}` | `200` | Poll job state (`QUEUED`, `RUNNING`, `READY`, `FAILED_RETRYABLE`, `FAILED_TERMINAL`) |
| `POST` | `/v1/jobs/{job_id}/retry` | `202` | Retry a `FAILED_RETRYABLE` job |

### Search & Grounded Visual QA

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/v1/search` | `200` | Multimodal semantic/hybrid search (`workspace_id`, optional `query`, `query_image_b64`/`query_bbox`/`image_weight`, `target_kind` in `image`/`video`/`audio`, `top_k`, `mode`, `rerank_moments: bool = false`). Routes visual queries to `SigLIP-2`, acoustic queries to separate `512`-d `audio_clap` (diacritic-normalized VI→EN map), speech queries to `ASR-BM25`, and skips `visual_vi` for audio-only searches. Returns winning segment metadata (`segment_id`, `segment_kind`, `unit_key`, `start_ms`, `end_ms`, `bbox`, `matched_modality`, `snippet`), coarse-to-fine `moments` (shot-free `16/32/48s` `max`, `beta=0.5`, `smooth=5`, Soft-NMS, opt-in `2B` rerank, `segment_id` = global `clip` segment, `anchor_segment_id`, `reranked`), `degraded`/`degraded_reason`, and `index_generation`. Invalid `query_image_b64`/`query_bbox` returns `400`. |
| `POST` | `/v1/qa` | `200` | Grounded QA (`workspace_id`, `question`, optional `evidence_refs` items `{asset_id, segment_id?, start_ms?, end_ms?, bbox?}`, backwards-compatible `asset_ids`, `top_k`). Preserves distinct same-asset segments, validates client bounds *before* GPU execution (`422` on out-of-range overrides, protects authoritative `bbox_json`), fails closed on invalid `segment_id`, preserves `BM25(15) ∪ SigLIP-2(5)` for visual/infographic RAG while adding ASR/CLAP/moments for multimodal RAG, applies cross-modal ASR/CLAP context without raw OCR injection on pure image infographics, and executes selective gating on both `QA-C0` and `QA-S`. |

## Internal AI Service API (`src/vietmedia/serving/app.py`)

| Method | Path | Auth | Body Constraints | Description |
|---|---|---|---|---|
| `GET` | `/health/live` | None | — | Liveness check |
| `GET` | `/health/ready` | None | — | Reports model readiness, `release_status` (`locked`/`candidate`), `config_hash`, `runtime_policy_checksum`, `active_generation` |
| `GET` | `/internal/meta` | `X-Internal-Token` | — | Active generation, loaded vs effective adapter SHA-256s, activation flags |
| `POST` | `/internal/embed/text` | `X-Internal-Token` | `texts` (`1..64`) | L2-normalized `SigLIP-2` text embeddings (`dim=1152`) |
| `POST` | `/internal/embed/pil-images` | `X-Internal-Token` | `images_b64` (`1..16`) | L2-normalized `SigLIP-2` image embeddings (`dim=1152`) |
| `POST` | `/internal/rerank` | `X-Internal-Token` | `query_vi`, `candidates` (`1..32`, optional `image_b64`, `video_frames_b64`, `ocr_text`, `asr_text`, `audio_events`), `rerank_weight`, `base_weight` | Multimodal `Qwen3-VL-Reranker-2B` scoring with sequential T4 swap; returns `503` if enabled and unavailable (`fallback_on_error=false`) |
| `POST` | `/internal/qa` | `X-Internal-Token` | `images_b64` (`0..8`, non-empty text required when `0`), `evidence` (`1..8`), `qa_mode`, `return_logprobs` | Grounded `Qwen3-VL-8B` answer, cited evidence IDs, optional `mean_logprob` |
| `POST` | `/internal/selective` | `X-Internal-Token` | `question_vi`, `candidate_answer`, `images_b64` (`0..8`), `ocr_snippets` (`0..8`), `retrieval_signals`, `mean_logprob` | Base-model sufficiency/verification + calibrated selective policy (returns `422` on missing required features; mapped back to `ValueError` in `RemoteAIRuntime`) |
| `POST` | `/internal/audio/transcribe` | `X-Internal-Token` | `audio_b64`, `filename_ext`, `has_audio_stream`, `duration_ms` | `Whisper Large V3 Turbo` FP16 ASR via FFmpeg 16 kHz mono WAV (`503` if `asr_enabled=false`) |
| `POST` | `/internal/audio/embed` | `X-Internal-Token` | `audio_b64`, `filename_ext`, `window_s`, `stride_s` | `LAION-CLAP` `512`-d sliding-window embeddings via FFmpeg 48 kHz mono WAV (`503` if `audio_clap_enabled=false`) |
| `POST` | `/internal/audio/embed-text` | `X-Internal-Token` | `texts` (`1..32`) | `LAION-CLAP` `512`-d acoustic text query embeddings (`503` if `audio_clap_enabled=false`) |
