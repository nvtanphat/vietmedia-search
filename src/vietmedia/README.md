# `src/vietmedia` — Shared AI Core

Package lõi dùng chung cho production backend (`backend/`), kiểm thử cục bộ và remote offline jobs (`kaggle/kernels/`, nhúng deterministic qua `scripts/package_core.py`).

**Ranh giới Production vs Offline:** `backend/` chỉ được phép import nhóm **Production Runtime** (không import `eval/`, `training/`, `kaggle/`, hay `scripts/`; được khóa bằng test tự động trong `tests/unit/ai/test_core_contracts.py`).

| Subpackage | Nhóm | Trách nhiệm chính |
|---|---|---|
| `configuration/` | Runtime | Typed config (`RetrievalConfig`, `QAConfig`, `LoRAAdapterSpec`, `ReleaseLock`, `GateResult`) và kiểm tra tương thích T4 / khóa phát hành. |
| `retrieval/` | Runtime (+ offline) | Runtime: `normalize_query_vi`, `l2_normalize`, `aggregate_frame_embeddings`, `SiglipRetrievalEncoder`, `validate_and_normalize_embeddings`, `chunked_exact_topk`, `VietnameseBM25Index`, `deduplicate_by_parent_asset`, `rrf_fuse_rankings`, `route_query`, `sample_uniform_frames*`. Offline training: `losses.py`, `temporal.py`. |
| `perception/` | Runtime | Phát hiện chuyển cảnh (`detect_shot_boundaries`), chọn keyframe thích ứng (`select_adaptive_keyframes`), probe metadata (`ffprobe`/OpenCV), adapter OCR và ASR (xử lý rõ `no_audio_stream`). |
| `grounding/` | Runtime | `EvidenceItem`, `QAClaim`, `GroundingAudit` và `validate_claims()` — tách bạch kiểm tra tham chiếu ID với hỗ trợ ngữ nghĩa. |
| `qa/` | Runtime (+ offline) | Runtime: hợp đồng `QA-S` / `QA-C0` / `QA-C1`, preprocessing dynamic-resolution (`preprocessing.py`), `Qwen3VLAdapter` (4-bit NF4 FP16 `sdpa`, từ chối fallback). Offline training: `qlora_config.py`. |
| `training/` | Offline only | Engine training hợp nhất (`engine.py`), vòng lặp QLoRA (`qlora_trainer.py`), hashing dataset/config, atomic v2 checkpoint (`checkpoint.py`) và khôi phục unseen corpus (`unseen_corpus.py`). |
| `eval/` | Offline only | Metrics (`Recall@K`, `Hit@K`, `MRR`, `mAP`, `nDCG@10`, `compute_anls`, `compute_paper_anls`, `compute_token_f1`, `compute_exact_match`), shared runners (`retrieval_eval.py`, `qa_eval.py`), `write_eval_manifest`, và fail-closed `assert_eval_isolation`. |
