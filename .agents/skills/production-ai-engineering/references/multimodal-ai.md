# Multimodal AI Engineering Reference

Tailored to VietMedia Search's two locked models: `google/siglip2-so400m-patch14-384` (Dual LoRA `R2`) and `Qwen/Qwen3-VL-8B-Instruct` (4-bit NF4, FP16, `FullCorpus_final`, rollback `ExpA_final`).

## 1. SigLIP 2 Retrieval Contract

- **Text preprocessing (strict training-serving parity):** Unicode NFC normalization, lowercase, `padding="max_length"`, `max_length=64`. Changing to dynamic padding or preserving case previously collapsed OpenViIC `R@1` from `0.3790` to `0.0472`.
- **Embeddings & scoring:** dimension `1152`, finite float32 check (reject NaN/Inf/zero-norm), L2-normalized vectors, exact cosine similarity (`cosine_exact`) for validation.
- **Adapter loading:** verify `adapter_model.safetensors` SHA-256 **and** `adapter_config.json` `base_model_name_or_path` before merging/attaching PEFT weights. Never fall back silently to base weights. Verify FP16 vs FP32 cosine parity (`>= 0.9999`) and confirm LoRA actually changes embeddings vs base.
- **Video representation:** sample `4` uniform frames with real decoded timestamps (`sample_uniform_frames_with_timestamps`), `mean` pool across normalized frame embeddings (`4f mean` locked baseline). Do not label whole-clip pooled vectors as segment-level retrieval.

## 2. Vietnamese OCR, BM25 & Hybrid Fusion

- **One canonical OCR engine:** Benchmark candidate engines (e.g., EasyOCR vs PaddleOCR) on the **exact same Vietnamese image subset** measuring non-empty rate, diacritic retention, numeric/unit token count, verbatim answer presence, latency, and downstream `R1` BM25 `R@5`/`MRR@10`. Lock **one** backend for both indexing and offline eval.
- **Index-time caching:** Extract OCR once at indexing time into versioned storage / SHA-256 cache JSON. Never run OCR across the gallery at query time.
- **Tokenization (`tokenize_vi`):** Normalize Unicode NFC, preserve Vietnamese diacritics, numbers, decimals, and units (do not strip `%`, digits, or negative signs critical to infographic QA).
- **Hybrid RRF (`rrf_fuse_rankings`):** Every candidate must carry an immutable `EvidenceCandidate(evidence_id, source_id, score, rank, modality, parent_id, text_snippet)`. Never combine scores from different strategies by list position.
- **Known negative evidence (do not re-adopt without new hypothesis):**
  - `R3_qwen_rerank`: `+5.7s` P50 overhead outweighed marginal MRR lift.
  - `R3_hierarchical_region`, `R4_query_adaptive_fusion`, `R5_mmr_diversity`: underperformed `R2_rrf_hybrid` on `AllRequiredRecall` / `R@5` (MMR dropped `AllReq@feed` by `15-16 pp` on multi-image questions).
  - `R3_SIGROT` / `R4_attn_pool`: underperformed `R2_dual_lora` (`0.6032` vs `0.6489` on MSVD-Vi dev).

## 3. Qwen3-VL Inference & QLoRA Integrity

- **Quantization & attention (Tesla T4):** 4-bit NF4, double quant, `bnb_4bit_compute_dtype=float16`, `attn_implementation="sdpa"`, `batch_size=1`, `temperature=0.0`. Reject `bf16` and `flash_attention_2`.
- **True spatial grid alignment:** Derive `spatial_factor = patch_size * spatial_merge_size` directly from the loaded processor/model config (`resolve_vision_grid_spec`). For pinned Qwen3-VL `0c351dd0`, `patch_size=16 * spatial_merge_size=2 = 32` (**not** Qwen2-VL's `28`).
- **Dynamic resolution & visual token budgeting:** Enforce `total_pixel_budget` (`1,200,000` default) and `per_image_min_pixels`/`per_image_max_pixels` snapped to `spatial_factor=32`. Measure actual post-resize visual tokens from `image_grid_thw` (`(T * H * W) // merge_size^2`).
- **Single-loaded dual-mode reuse:** Auxiliary base-instruct calls (e.g., sufficiency/verification) reuse the loaded `Qwen3VLAdapter` via `model.disable_adapter()` (`use_adapter=False`) with zero extra VRAM replicas.
- **Response strategy:** `option_c_direct_wrapper` wraps concise Vietnamese answers deterministically. Do not switch strategies without an identical-protocol ablation.

## 4. Grounding, Citation Integrity & Selective Answering

- **No-fabrication invariant:** Production API passes `annotated_relevant_sources=None`. Only keep citations explicitly referenced AND present in supplied evidence. Empty evidence returns `status="insufficient_evidence"` with `citations=[]`.
- **Separate reference validity from semantic grounding:** Structural `citation_reference_valid=1.0` never proves claim-level entailment. Report `semantic_claim_support_status="unannotated_not_evaluated"` when claim-span GT is absent.
- **Selective answering (`SelectiveAnswerPolicy`):**
  - Fit logistic weights strictly on the connected-component `fit` split; pick CRC/operating threshold strictly on independent `cal`; evaluate on disjoint `eval` (and zero-tuning cross-split regression).
  - Compare zero-extra-VLM-call signals (`top1_visual`, `visual_margin`, `ocr_overlap`, `bm25_top1_norm`, `mean_logprob`, `source_coverage`) against VLM-verified signals (`A1` sufficiency + `A2` supported/contradicted/insufficient) to justify any latency cost.
  - Persist fitted weights, bias, threshold, feature schema, `model_revision`, `adapter_sha256`, and deterministic SHA-256 in the versioned runtime policy artifact.

## 5. Retrieval-to-Answer Error Decomposition Checklist

When diagnosing any RAG ANLS gap (`Oracle - RAG`), run **paired counterfactuals** under the exact same QA prompt, decoding, and pixel budget:
- [ ] `Oracle + V0` vs `Retrieved + V0` (total end-to-end gap)
- [ ] `Retrieved-relevant-only (distractors removed, diagnostic only) + V0` (isolates distractor interference)
- [ ] Resolution budget ablation on identical evidence (e.g., `0.8M` vs `1.2M` vs `1.8M` total pixels)
- [ ] With vs without selective answering gate on identical predictions
- [ ] Mutually exclusive attribution: `missing_relevant_sources`, `incomplete_multi_image_evidence`, `distractor_interference`, `resolution_limited`, `numerical_cross_image_reasoning`, `numerical_reasoning_or_ocr`, `answer_format_mismatch`, `ocr_or_visual_perception`, `incorrect_abstention`
- [ ] Breakdown by `answer_source`, `single`/`multi`, GT image count, and numeric/non-numeric subsets

**Example lesson (proven on `dev_60` & `frozen_50`):** Over 95% of the `0.17-0.19` Oracle-to-RAG ANLS gap came from missing/incomplete multi-image retrieval and distractor interference (`gt_k=2..4`), not VLM reader weakness. Complex crop pipelines (`V1`/`V2`: `0.4324`/`0.4400`) and extract-then-synthesize (`V3`: `0.4762`, `2.75x` slower) underperformed plain `V0` (`0.5172`).
