# `src/vietmedia` — Shared AI Core

Package lõi dùng chung cho kiểm thử cục bộ, Kaggle kernels (nhúng deterministic qua `scripts/package_core.py`) và dịch vụ Docker ở G5+. Các module domain không phụ thuộc Kaggle CLI hay web framework.

| Subpackage | Trách nhiệm chính |
|---|---|
| `configuration/` | Typed config (`RetrievalConfig`, `QAConfig`, `LoRAAdapterSpec`, `ReleaseLock`, `GateResult`) và kiểm tra tương thích T4 / khóa phát hành. |
| `retrieval/` | Chuẩn hóa text tiếng Việt, `SiglipRetrievalEncoder`, validation embedding, chunked exact top-k, `VietnameseBM25Index`, parent-asset dedup, RRF fusion và query routing. |
| `perception/` | Phát hiện chuyển cảnh (`detect_shot_boundaries`), chọn keyframe thích ứng (`select_adaptive_keyframes`), adapter OCR và ASR (xử lý rõ `no_audio_stream`). |
| `grounding/` | `EvidenceItem`, `QAClaim`, `GroundingAudit` và `validate_claims()` — tách bạch kiểm tra tham chiếu ID với hỗ trợ ngữ nghĩa. |
| `qa/` | Hợp đồng `QA-S` / `QA-C0` / `QA-C1`, prompt/parser chuẩn, `Qwen3VLAdapter` (4-bit NF4 FP16 `sdpa`, từ chối fallback khi LoRA thiếu/sai SHA-256). |
| `training/` | `build_multimodal_sft_batch` (assistant-only loss masking), vòng lặp QLoRA (`qlora_trainer.py`), hashing dataset/config và checkpoint save/restore đầy đủ RNG/optimizer/scheduler (`checkpoint.py`). |
| `eval/` | `Recall@K`, `Hit@K`, `MRR`, `mAP`, `nDCG@10`, `compute_anls`, `compute_token_f1`, `compute_exact_match` (chuẩn hóa tiếng Việt giữ dấu và an toàn số học). |
