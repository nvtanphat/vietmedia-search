# `src/vietmedia` — Production AI Runtime

Shared pure-production AI runtime package for VietMedia Search (`2.1.0`). Contains configuration validation, multimodal perception, retrieval, grounding, Visual QA, and single-GPU serving. Training, evaluation, dataset audits, and remote orchestration live strictly under `offline/`.

## Import Boundaries

Enforced automatically by unit tests and `python -m offline.check_code_quality`:

- `apps/{api,worker}` → `src/vietmedia`
- `offline/*` → `src/vietmedia`
- `src/vietmedia` **must never** import `apps/` or `offline/`.
- Production Docker images (`deployment/Dockerfile.{api,worker}`) exclude `offline/`.

## Package Layout

| Module / Subpackage | Responsibility |
|---|---|
| `config/` | Typed `ReleaseLock`, `RuntimePolicy` domain schemas (`QAPolicyConfig`, `OCRPolicyConfig`, `RetrievalPolicyConfig`, `SelectivePolicyConfig`, `SchedulerPolicyConfig`, `FeatureExtractionPolicyConfig`), fail-closed loader, and active generation hashing. |
| `grounding.py` | `EvidenceItem`, `QAClaim`, `GroundingAudit`, and citation validation. |
| `perception/` | Media probing, shot detection, keyframes (`media.py`, `video_moments.py`), multi-scale region crops (`regions.py`), OCR/ASR adapters (`ocr_asr.py`, `audio_asr.py`), and 512-d acoustic embeddings (`audio_clap.py`). |
| `retrieval/` | `SigLIP-2` encoder (`siglip.py`), exact top-k and normalization (`engine.py`), Vietnamese BM25 and parent-preserving RRF (`hybrid.py`), region/I2I ranking (`region_search.py`), temporal NMS and sequential DP (`temporal.py`), multimodal router (`router.py`), and rank-space fusion (`fusion.py`). |
| `qa/` | `Qwen3-VL-8B` adapter (`qwen.py`), dynamic pixel budgeting (`preprocessing.py`), prompt/wrapper contracts (`contracts.py`), multimodal context and selective citation helpers (`grounding_context.py`), `QA-S`/`QA-C0`/`QA-C1` pipelines (`pipeline.py`), generation helpers (`generation.py`), RAG helpers (`rag.py`), and calibrated selective gate (`selective.py`). |
| `serving/` | `DeadlineScheduler` (`scheduler.py`, `queue_policy.py`, `cost_model.py`), `ModelResidencyManager` (`residency.py`), model loading and bounded dispatch (`loader.py`, `dispatch.py`, `verification.py`), `AIRuntime` (`runtime.py`), `RemoteAIRuntime` (`client.py`), and internal FastAPI app (`app.py`). |
