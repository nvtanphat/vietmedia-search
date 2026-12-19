# VietMedia Search — Architecture Audit & Refactoring Report

## 1. Classified Findings

| ID | Severity | Finding | Root Cause | Architectural Correction |
|---|---|---|---|---|
| P0-1 | P0 | `citation_grounded_rate` conflated ID membership with semantic grounding | Kernels checked `eid in allowed` only | Added `src/vietmedia/grounding/validation.py` separating `citation_reference_valid`, `citation_complete`, `source_correct`, `quote_verified_claims`, and `semantic_claim_support_status="unannotated_not_evaluated"`. |
| P0-2 | P0 | Malformed JSON silently reclassified as `insufficient_evidence` | `parse_structured_qa_output()` defaulted parse failures to refusal | Updated `src/vietmedia/qa/contracts.py` to return `status="invalid_output"` with explicit `validation_error` and reject `answered` responses with empty/invalid citations. |
| P0-3 | P0 | Frozen-test evaluators hardcoded model config with no release lock | Missing lock schema & validation | Added `ReleaseLock` & `LoRAAdapterSpec` in `src/vietmedia/configuration/schemas.py` with SHA-256 verification and `configs/releases/release_lock.json`. |
| P0-4 | P0 | Supplied-image VQA vs Corpus RAG not separated | Single prompt/mode assumed | Added explicit `VALID_QA_MODES = {"QA-S", "QA-C0", "QA-C1"}` in `src/vietmedia/qa/contracts.py`. |
| P0-5 | P0 | Vietnamese numeric answer normalization collapsed decimals (`10,5` -> `10 5`) | Regex stripped `.` and `,` indiscriminately | Updated `src/vietmedia/eval/qa_metrics.py` to preserve decimal separators between digits and `%`, plus added `compute_exact_match()`. |
| P1-1 | P1 | Retrieval logic duplicated across `nb01/02/03/05/06` | Standalone single-file kernels bypassed `src/vietmedia/` | Added `src/vietmedia/retrieval/engine.py` and deterministic bundler `scripts/package_core.py`. |
| P1-2 | P1 | No resumable vs deployable checkpoint distinction | Only adapter config dataclass existed | Added `src/vietmedia/training/checkpoint.py` (`CheckpointMetadata`, `validate_resumable_checkpoint`). |
| P1-3 | P1 | No silent fallback prevention for LoRA adapters | Adapter loading not gated on mode/checksum | Updated `src/vietmedia/qa/qwen_vl_adapter.py` to raise `AdapterVerificationError` if `mode="qlora"` lacks a valid checksum-verified adapter. |
| P1-4 | P1 | Execution state (`SUCCESS`) conflated with gate pass | No explicit gate object | Added `GateResult` in `src/vietmedia/configuration/schemas.py`. |
| P2-1 | P2 | Stale `"fine_tuning": false` in `configs/models.json` | Outdated v1.4 config | Updated to `"qlora_supported": true`. |

## 2. Final Shared AI Core Structure

```text
src/vietmedia/
  configuration/    # RetrievalConfig, QAConfig, LoRAAdapterSpec, ReleaseLock, GateResult
  grounding/        # EvidenceItem, QAClaim, GroundingAudit, validate_claims
  retrieval/        # normalize_query_vi, validate_and_normalize_embeddings, chunked_exact_topk, sample_uniform_frames
  qa/               # QAResponse, Qwen3VLAdapter, QLoRAConfig, parse_structured_qa_output
  training/         # CheckpointMetadata, validate_resumable_checkpoint
  eval/             # retrieval_metrics (Recall/Hit/MRR/mAP/nDCG), qa_metrics (ANLS/F1/EM)
```

## 3. Remaining Limitations before Final G4 Lock

- `configs/releases/release_lock.json` is intentionally kept at `status="draft"` until the matched Base vs QLoRA dev evaluation completes and the winning model is selected.
- Existing Kaggle kernels (`nb02`–`nb06`) still contain inline copies from prior runs; migrating them to unpack `vietmedia_core.zip` produced by `scripts/package_core.py` should be completed before executing the final locked G4 run.
- Semantic visual claim support without independent claim-level annotations remains explicitly reported as `unannotated_not_evaluated`.
