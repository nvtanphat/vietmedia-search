# `src/vietmedia` — Pure Production AI Runtime

Package AI lõi dùng chung **chỉ chứa code production runtime** (configuration, retrieval, perception, grounding, QA, model serving). **Không chứa** training, evaluation, dataset audit hay Kaggle orchestration (tất cả nằm tại `offline/`).

Ranh giới phụ thuộc một chiều (khóa bằng test tự động và CI):
- `apps/{api,worker}` → `src/vietmedia`
- `offline/{training,evaluation,datasets,kaggle}` → `src/vietmedia`
- `src/vietmedia` **không** import `apps/` hay `offline/`.
- Production Docker images (`deployment/Dockerfile.{api,worker}`) **không** copy `offline/`.

| Module / Subpackage | Trách nhiệm chính |
|---|---|
| `config.py` | Typed config (`RetrievalConfig`, `QAConfig`, `LoRAAdapterSpec`, `ReleaseLock`, `GateResult`) và kiểm tra tương thích T4 / khóa phát hành. |
| `grounding.py` | `EvidenceItem`, `QAClaim`, `GroundingAudit`, `validate_claims()`. |
| `perception.py` | Probe metadata (`ffprobe`/OpenCV), shot boundaries, adaptive keyframes, OCR/ASR adapters (`no_audio_stream`). |
| `retrieval/` | `engine.py` (`normalize_query_vi`, `l2_normalize`, `aggregate_frame_embeddings`, exact top-k, frame sampling), `hybrid.py` (BM25, parent dedup, RRF, routing), `siglip.py` (`SiglipRetrievalEncoder`). |
| `qa/` | `contracts.py`, `preprocessing.py`, `pipeline.py` (`QA-S`/`QA-C0`/`QA-C1`), `qwen.py` (`Qwen3VLAdapter`, cooperative cancel & base-instruct toggle), `rag.py` (GT-free adaptive selection, OCR-BM25 + RRF, sufficiency/verification parsers, calibrated `SelectiveAnswerPolicy`). |
| `serving/` | `scheduler.py` (`RequestCostModel`, `DeadlineScheduler` S0/S2/S3/S4), `runtime.py` (`ServingSettings`, `AIRuntime`), `client.py` (`RemoteAIRuntime`), `app.py` (single-GPU-owner FastAPI service), `requirements-gpu.txt`. |
