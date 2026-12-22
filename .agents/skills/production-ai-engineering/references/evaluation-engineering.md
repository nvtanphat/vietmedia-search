# Evaluation Engineering Reference

Ensures every retrieval, QA, RAG, and selective-answering number in VietMedia Search is reproducible, leakage-free, and honestly reported.

## 1. Splits, Provenance & Leakage Prevention

- **Connected-component disjointness:** For multi-image QA datasets (`ViInfographicVQA`), partition `(fit, cal, eval)` using Union-Find across **all** `image_paths` referenced by each question (`build_connected_component_splits`). Sharing even a single image across splits is leakage.
- **Source-URL grouping:** For video datasets (`MSVD-Vi`), split by source URL group so near-duplicate clips never straddle train/dev/test.
- **Observed test discipline:** Once a subset (e.g., `frozen_50`) has been inspected in prior analyses, mark it explicitly as `is_regression_only_observed=True` — **never** claim it as a blind test, and never fit thresholds, prompts, OCR backends, or `top_k` on it.
- **Verified negatives:** Arbitrary non-GT images can contain the gold answer by coincidence. Require both low visual similarity **and** zero normalized gold-answer OCR token leak before labeling a distractor as a verified negative.
- **Dataset & manifest provenance:** Every evaluation bundle must write `benchmark_report.json`, `per_sample_predictions.jsonl`, `performance_metrics.json`, `failure_report.json`, and a SHA-256 `manifest.json` recording Git/core SHA, model revisions, adapter SHA-256s, dataset hashes, workload seed, and pre-declared thresholds.
- **Evaluation isolation:** Route dev vs frozen evaluations through `assert_eval_isolation()` fail-closed.

## 2. Canonical Metric Contracts

- **Retrieval (`evaluate_rankings` / `_evaluate_candidate_rankings`):**
  - Distinguish **true `Recall@K`** (`|hits[:K] ∩ GT| / |GT|`, bounded by `K / |GT|` for 5-caption I2T) from **any-of-M `Hit@K`** (`1` if any relevant item appears in top-K). Historical G4 OpenViIC I2T `0.584208` was `Hit@1`.
  - Track `AllRequiredRecall@5` and `AllRequiredRecall@feed` for multi-image RAG (partial recall breaks cross-image QA).
  - Track `MRR@10`, `nDCG@10`, `evidence_precision_at_feed`, and `avg_feed_images`.
- **QA (`score_qa_prediction`):**
  - Always report **Paper ANLS** separately from **VietMedia ANLS** (numeric-safe Vietnamese normalization), plus `Token-F1`, `Exact Match`, `single`/`multi` ANLS, per-`answer_source` breakdown, `schema_valid_rate`, and `ref_valid_rate`.
  - Join missing `answer_source` metadata strictly for reporting — never feed it to the model or selector.
- **Selective answering & calibration:**
  - Compute **risk-coverage curves & AURC** strictly from **pre-abstention candidate prediction losses** sorted by descending confidence. **Never** assign zero loss to abstained predictions before computing AURC.
  - Report both binary loss (`1[ANLS < 0.5 or negative]`) and continuous loss (`1 - ANLS`), plus `ECE`, `Brier score`, `answerable_coverage`, `verified_neg_refusal`, `combined_refusal` (separating real runtime missing-evidence refusals from hard negative distractors), `accepted_answer_avg_anls`, and `false_answer_rate`.
  - For Conformal Risk Control (CRC), report `n_cal`, `alpha`, `crc_bound`, and explicitly note exchangeability/sample-size limits (small `n_cal` = empirical risk control, not tight finite-sample guarantee).

## 3. Statistical Rigor & Controlled Ablations

- **Paired bootstrap CIs:** Compare candidate vs baseline on the exact same queries (`compute_paired_bootstrap_ci`, `>= 2,000` resamples, fixed seed). Report `mean_delta`, `95% CI [low, high]`, and `wins / losses / ties`. Use group-aware resampling when multiple queries share one image/video.
- **Single-variable ablations:** Never switch retrieval strategy, `top_k`, OCR engine, and QA prompt in one step and attribute the delta to one feature. Benchmark `R0`/`R1`/`R2` through the **exact same** `V0` QA pipeline, prompt, gallery, decoding, and pixel budget.
- **Optimize the true objective:** Choose retrieval + evidence selection policies on end-to-end `dev` ANLS (tie-break: `AllRequiredRecall`, fewer images/lower latency), not retrieval recall alone.

## 4. Protocol-Equivalent Paper Comparisons & Integrity

- **Comparability check before citing SOTA:** Verify identical dataset split, gallery size, metric definition, backbone size, training-data exposure (in-domain vs zero-shot transfer), and decoding. Mark mismatched protocols `non-comparable` explicitly.
- **Artifact integrity != quality PASS:** `manifest.json` SHA-256 verification confirms file integrity only. `overall_status` must be `FAIL` whenever **any** required quality or SLO gate fails. Never lower thresholds to turn `FAIL` into `PASS`.
- **Diagnostic Checklist:**
  - [ ] Zero GT fields (`answer`, `len(gt_set)`, `answer_source`) passed to retrieval, selector, or cost estimator.
  - [ ] Identical gallery IDs, query IDs, and preprocessing across every compared strategy.
  - [ ] `dev_60` / `val_300` selection frozen **before** `frozen_50` regression execution.
  - [ ] Every claim cites run ID, split size, and CI; failed gates remain visibly `FAIL`.
