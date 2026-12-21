# `src/vietmedia` — Shared AI Core

Package lõi dùng chung cho kiểm thử cục bộ, Kaggle kernels (nhúng deterministic qua `scripts/package_core.py`) và production backend (`backend/`). Các module domain không phụ thuộc Kaggle CLI hay web framework.

| Subpackage | Trách nhiệm chính |
|---|---|
| `configuration/` | Typed config (`RetrievalConfig`, `QAConfig`, `LoRAAdapterSpec`, `ReleaseLock`, `GateResult`) và kiểm tra tương thích T4 / khóa phát hành. |
| `retrieval/` | Chuẩn hóa text tiếng Việt, `SiglipRetrievalEncoder`, validation embedding, chunked exact top-k, `VietnameseBM25Index`, parent-asset dedup, RRF fusion, routing, multi-positive sigmoid/SIGROT losses (`losses.py`) và temporal pooling (`temporal.py`). |
| `perception/` | Phát hiện chuyển cảnh (`detect_shot_boundaries`), chọn keyframe thích ứng (`select_adaptive_keyframes`), probe metadata (`ffprobe`/OpenCV), adapter OCR và ASR (xử lý rõ `no_audio_stream`). |
| `grounding/` | `EvidenceItem`, `QAClaim`, `GroundingAudit` và `validate_claims()` — tách bạch kiểm tra tham chiếu ID với hỗ trợ ngữ nghĩa. |
| `qa/` | Hợp đồng `QA-S` / `QA-C0` / `QA-C1`, preprocessing dynamic-resolution (`preprocessing.py`), config QLoRA (`qlora_config.py`), `Qwen3VLAdapter` (4-bit NF4 FP16 `sdpa`, từ chối fallback khi LoRA thiếu/sai SHA-256). |
| `training/` | Engine training hợp nhất (`engine.py`), vòng lặp QLoRA (`qlora_trainer.py`), hashing dataset/config, atomic v2 checkpoint (`checkpoint.py`) và khôi phục unseen corpus (`unseen_corpus.py`). |
| `eval/` | `Recall@K`, `Hit@K`, `MRR`, `mAP`, `nDCG@10`, `compute_anls`, `compute_paper_anls`, `compute_token_f1`, `compute_exact_match` (chuẩn hóa tiếng Việt giữ dấu và an toàn số học); shared runners `retrieval_eval.py` và `qa_eval.py` (`write_eval_manifest`). |
