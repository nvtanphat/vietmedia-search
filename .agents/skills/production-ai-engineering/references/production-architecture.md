# Production Architecture Reference

Maintains VietMedia Search as a clean production AI application — strict isolation, single canonical pipelines, and zero speculative complexity.

## 1. Dependency Direction & Isolation Boundaries

```text
apps/web  -->  apps/api  -->  src/vietmedia/serving/client.py (RemoteAIRuntime)
                              -->  src/vietmedia/serving/app.py (ai-service, sole GPU owner)
                                   -->  src/vietmedia/{config,grounding,perception,retrieval,qa,serving}
apps/worker  -->  RemoteAIRuntime (CPU-only Celery tasks)
offline/  -->  imports src/vietmedia/ (one-way only)
```

- **Hard invariants (enforced by CI & runtime isolation subprocess):**
  - `apps/` and `src/vietmedia/` **must never** import `offline/`.
  - `src/vietmedia/` **must never** import `apps/`.
  - Production Docker images (`deployment/Dockerfile.{api,worker}`) **must not** contain `offline/`.
  - `src/vietmedia/serving/app.py` (`ai-service`) is the **single process owning the GPU**; `api` and `worker-cpu` delegate via `RemoteAIRuntime`.

## 2. Single Canonical Implementation & Parity

- **Immutable historical lock vs. versioned runtime policy:**
  - Never mutate `configs/releases/release_lock.json` (`vms-v2.1-g4-locked-fullcorpus-16119`) for post-G4 serving tuning.
  - Store effective runtime settings (`patch_multiple=32`, canonical OCR backend, retrieval strategy/`top_k`/RRF weights, fitted `SelectiveAnswerPolicy` weights + `policy_sha256`, scheduler policy) in `configs/releases/runtime_policy.json`, cryptographically bound to `base_release_id`, `base_retrieval_adapter_sha256`, and `base_qa_adapter_sha256` (path-independent across local, Docker, and Kaggle bundles).
- **End-to-end parity path:** API (`execute_search`, `execute_grounded_qa`, `preprocess_and_index_asset`) and offline validation (`offline/evaluation/validation/`) must invoke the **exact same** `SiglipRetrievalEncoder`, `VietnameseOCRAdapter`, `VietnameseBM25Index`, `rrf_fuse_rankings`, `select_evidence_adaptive`, `Qwen3VLAdapter`, `preprocess_qa_images`, and `SelectiveAnswerPolicy`.
- **Replace, don't duplicate:** Once a replacement passes correctness, regression, and parity checks, migrate every caller and delete the old code, dead config flags, and obsolete wrappers in the same change.

## 3. Infrastructure & Data-Consistency Boundaries

- **PostgreSQL (authoritative metadata & outbox):**
  - Atomic fenced job claiming via `UPDATE ... RETURNING`.
  - Complete `Job`, `Asset`, `Segment`, `EmbeddingRef`, and `Artifact` in **one atomic transaction** guarded by `Job.attempt == fence_attempt` and `Asset.deleted_at IS NULL`.
  - Batched reads on search/ACL checks (avoid N+1 queries).
- **Qdrant (derived vector index):**
  - Scope every vector write with `owner_token = "{job_id}:{attempt}"` (never `attempt` alone).
  - Treat PostgreSQL `EmbeddingRef.point_id` as the **sole authoritative pointer**; filter search hits against it before returning results.
  - On lost lease or mid-flight asset deletion, rollback DB and run compensating delete **only** for our own `point_id` so a stale worker never deletes or overwrites a newer worker's vector.
- **MinIO / S3-compatible blobs:** Verify SHA-256 on download before preprocessing/embedding; never resurrect a soft-deleted asset.
- **Redis / Celery:** Use transactional outbox with lease recovery; enforce idempotency keys on upload intents.
- **FastAPI contracts & HTTP backpressure:**
  - Validate inputs strictly with Pydantic v2; return `429` with `Retry-After` on `InferenceQueueFullError` and `504` on `InferenceTimeoutError`.
  - Fail closed when `auth_jwt_secret` is missing, token invalid, or `RemoteAIRuntime` `config_hash` mismatches `ai-service`.
  - Expose `/health/live`, `/health/ready` (`503` when shutting down, fail-closed, or queue saturated), and authenticated `/internal/*` endpoints.

## 4. Cleanliness & Anti-Overengineering Checklist

- [ ] Short, responsibility-based filenames (no `final_v2`, `fix_new`, `utils2`, `backup`, `legacy`).
- [ ] Review threshold: files `> 300` lines or functions `> 50` lines (cohesive split signal, not blind fragmentation).
- [ ] Explicit type hints at module/service boundaries; comments explain WHY, invariants, or trade-offs.
- [ ] Zero new abstraction layers, wrapper classes, or dependencies without a concrete production requirement.
- [ ] Zero hardcoded secrets, `.env`, `/runs/`, `/data/`, `/releases/`, `node_modules/`, or `*.safetensors` committed.
- [ ] Verify runtime isolation subprocess (`src/vietmedia/` importable with `offline/` and `apps/` absent) passes.
