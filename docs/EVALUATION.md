# Evaluation & Benchmarks

This document records the datasets, evaluation protocols, immutable acceptance thresholds, verified benchmark results, ablation outcomes, limitations, and artifact provenance. Acceptance statuses strictly distinguish **`PASS`**, **`FAIL`**, and **`NOT_EVALUATED`** — manifest SHA-256 integrity never overrides a failing quality gate, and `NOT_EVALUATED` gates are never promoted to `PASS`.

## Datasets

| Dataset | Revision / Split | Role |
|---|---|---|
| **`UIT-OpenViIC`** | `9,044` train / `2,006` dev / `2,001` test imgs (`10,000` test queries; `49` duplicates removed from train/dev) | Zero-shot Vietnamese image retrieval evaluation |
| **`MSVD-Vi`** | `NTQAI/MSVD-Video-Captioning-Vi` @ `aebe0f58168ce426ead23bb41c87dee3e6e1dd37` (`1,200` clips, `175` test / `875` queries; no audio) | Clip-level Vietnamese text-to-video training & frozen test |
| **`ViInfographicVQA`** | `duytranus/ViInfographicVQA` @ `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2` (`16,119` eligible train, `val_300`, `dev_60`, `frozen_50`) | Vietnamese infographic QA, RAG, and selective answering |

`val_300` (`476` images) has verified **0** image overlap against `eligible_full` (`16,119`), `dev_60`, and `frozen_50`. Connected-component disjoint partitioning (`seed=42`) splits `val_300` into `selection=120`, `calibration=60`, and `holdout=120`.

## Pre-Declared Acceptance Thresholds (Immutable)

Authoritative machine-readable protocol, baselines, and thresholds live in [configs/evaluation_protocol.json](../configs/evaluation_protocol.json) (loaded fail-closed by `offline/evaluation/validation/common.py`).

| Domain | Gate | Threshold |
|---|---|---|
| Retrieval | `R@1` drop vs locked reference | `≤ 1.0 pp` |
| Retrieval | Warm query `P95` / Live Qdrant `ANN Recall@10` | `≤ 500 ms` / `≥ 0.98` |
| RAG | Evidence `Recall@5` / Overall `RAG ANLS` / Multi `RAG ANLS` | `≥ 0.90` / `≥ 0.68` / `≥ 0.60` |
| RAG | Oracle `ANLS` drop vs locked reference | `≤ 1.0 pp` |
| Selective | Answerable coverage / Verified negative refusal | `≥ 0.85` / `≥ 0.90` |
| Output | Schema validity / Citation reference validity | `≥ 0.99` / `≥ 0.99` |
| Single-T4 | Operating load success (`c ≤ 4`) / `QA c=1 P95` | `≥ 0.99` / `≤ 15 s` |
| Single-T4 | Peak reserved VRAM / Memory growth / Shutdown freed | `≤ 90%` / `≤ 5%` / `≥ 95%` |
| Single-T4 | Sustained stress duration / Controlled overload rejection | `≥ 900 s` / `100%` |

## Verified Results

### 1. Retrieval (Frozen Tests, `4f mean` for Video)

| Dataset | Variant | T2I/V **R@1** | R@5 | R@10 | MRR | nDCG@10 | I2T **Hit@1** |
|---|---|---:|---:|---:|---:|---:|---:|
| `MSVD-Vi` (`175` / `875`) | `R0_pretrained` | `0.5566` | `0.7943` | `0.8697` | `0.6664` | `0.7111` | — |
| `MSVD-Vi` (`175` / `875`) | **`E0` (`R2_dual_lora`, default)** | `0.6720` | `0.8983` | `0.9349` | `0.7718` | `0.8097` | — |
| `MSVD-Vi` (`175` / `875`) | `E2` (`+Info text-LoRA`, candidate) | `0.6789` | `0.9017` | `0.9371` | `0.7750` | `0.8126` | — |
| `UIT-OpenViIC` (`2,001` / `10,000`) | `R0_pretrained` | `0.3488` | `0.5774` | `0.6624` | `0.4560` | `0.4977` | `0.5637` |
| `UIT-OpenViIC` (`2,001` / `10,000`) | **`E0` (`R2_dual_lora`, default, zero-shot)** | `0.3948` | `0.6274` | `0.7142` | `0.5030` | `0.5466` | `0.5847` |
| `UIT-OpenViIC` (`2,001` / `10,000`) | `E2` (`+Info text-LoRA`, candidate, zero-shot) | `0.4064` | `0.6428` | `0.7248` | `0.5163` | `0.5594` | `0.5952` |

`E2` (`efbf4f5d957c4687`) improved `OpenViIC T2I R@1` (`+0.0116`, `CI95=[+0.0074,+0.0161]`), `I2T Hit@1` (`+0.0105`), and `MSVD-Vi R@1` (`+0.0069`, `CI95=[-0.0034,+0.0171]`), and raised `ViInfographicVQA frozen_50` visual `R@5` (`0.8267 → 0.8567`). It remains **unpromoted** because `R@5 < 0.90`, `RAG ANLS < 0.68`, and `dev_60` `R1_ocr_bm25` (`0.6319`) outperformed both `R2_rrf_E0` (`0.6106`) and `R2_rrf_E2` (`0.6023`).

### 2. Visual QA Checkpoints (`ViInfographicVQA`)

| Split | Checkpoint | **ANLS** | Paper ANLS | Token-F1 | EM | Single | Multi | Avg (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `val_300` (`150/150`) | `E1_baseline` (`1,600` QA) | `0.6668` | `0.6614` | `0.6952` | `0.5100` | `0.7261` | `0.6075` | `4,940.9` |
| `val_300` (`150/150`) | `ExpA_final` (rollback, `4,800` QA) | `0.7084` | `0.7005` | `0.7163` | `0.5333` | `0.7510` | `0.6658` | `4,773.0` |
| `val_300` (`150/150`) | **`FullCorpus_final` (default, `16,119` QA)** | `0.7057` | `0.7050` | `0.7231` | `0.5533` | `0.7861` | `0.6254` | `3,944.3` |
| `frozen_50` (`25/25`, `28px` ref) | **`FullCorpus_final`** (Oracle QA-S) | `0.7447` | `0.7470` | `0.7662` | `0.5400` | `0.8760` | `0.6134` | `4,286.8` |
| `frozen_50` (`25/25`, `32px` grid) | **`FullCorpus_final`** (Oracle QA-S) | `0.7537` | `0.7620` | `0.7636` | `0.5400` | `0.9019` | `0.6055` | — |

### 3. End-to-End Multimodal RAG & Multi-Hop Ablations

- **`dev_60` baseline selection (`66a5fa70bc804718`, `1.2M`, `32px`, `EasyOCR`):** `R1_ocr_bm25 (fixed_k3)` reached `ANLS=0.5898` vs `R0_global_visual (0.4722)` and `R2_rrf_hybrid (0.5700)`. Resolution sweep on `R1 k=3`: `0.8M=0.4808`, **`1.2M=0.5898`**, `1.8M=0.5904` (`+48%` latency). Error attribution (`Oracle 0.6920 → R1 0.5898`, gap `-0.1022`): `distractor_interference` (`n=5`, `-0.0728`), `missing_relevant_sources` (`n=9`, `-0.0583`), `incomplete_multi_image_evidence` (`n=15`, `-0.0075`).
- **Rejected earlier variants:** `R3_hierarchical_region`, `R4_query_adaptive_fusion`, `R5_mmr_diversity`, crop-based `V1`/`V2`, and `k+1`-call `V3_extract_synth` (`6c1eaef5ceba4e7b`, `0.4762`, `10,355 ms`) were all rejected and removed from production `src/vietmedia/`.
- **Final multi-hop RAG ablation (`ae553209df8448dd`, `val_300` disjoint `120/60/120` + `frozen_50`, `9,374.71s`, `manifest_ok=True`):**

| Split | Config | **ANLS** | Paper | F1 | EM | Single | Multi | R@5 | AllR@5 | P@feed | P50 / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sel (120)` | `B0_bm25_k3` | `0.5672` | `0.5604` | `0.5784` | `0.3917` | `0.5842` | `0.5491` | `0.8167` | `0.7167` | `0.3806` | `3,656 / 6,626` |
| `sel (120)` | **`B1_bm25_r1_k3`** *(sel winner)* | `0.5748` | `0.5677` | `0.5893` | `0.4000` | `0.5842` | `0.5649` | `0.8250` | `0.7250` | `0.3917` | `6,626 / 12,185` |
| `sel (120)` | `B2_no_r1_r2` *(rejected)* | `0.4761` | `0.4758` | `0.4828` | `0.2833` | `0.5422` | `0.4053` | `0.7931` | `0.6750` | `0.3479` | `3,782 / 6,357` |
| `sel (120)` | `B2_r1_r2` *(rejected)* | `0.4901` | `0.4848` | `0.4951` | `0.3000` | `0.5422` | `0.4343` | `0.7958` | `0.6833` | `0.3465` | `6,978 / 12,143` |
| `sel (120)` | `B3_r1_r2_r3` *(rejected)* | `0.4440` | `0.4254` | `0.4839` | `0.2833` | `0.5126` | `0.3707` | `0.7958` | `0.6833` | `0.3465` | `12,936 / 23,244` |
| `hold (120)` | **`Oracle QA-S`** | `0.6706` | `0.6771` | `0.6765` | `0.4917` | `0.7827` | `0.5758` | `1.0000` | `1.0000` | `1.0000` | `3,419 / 5,913` |
| `hold (120)` | `B0_bm25_k3` | `0.4561` | `0.4557` | `0.4698` | `0.3250` | `0.4664` | `0.4474` | `0.7313` | `0.6500` | `0.4083` | `3,473 / 5,397` |
| `hold (120)` | **`B1_bm25_r1_k3`** | `0.4796` | `0.4790` | `0.4886` | `0.3417` | `0.4664` | `0.4907` | `0.7396` | `0.6583` | `0.4194` | `6,709 / 11,551` |
| `hold (120)` | `B2_no_r1_r2` | `0.4935` | `0.4961` | `0.5365` | `0.3333` | `0.5229` | `0.4686` | `0.7403` | `0.6250` | `0.3417` | `3,461 / 5,723` |
| `hold (120)` | `B2_r1_r2` | `0.4914` | `0.4943` | `0.5284` | `0.3333` | `0.5116` | `0.4743` | `0.7528` | `0.6583` | `0.3493` | `6,827 / 11,660` |
| `hold (120)` | `B3_r1_r2_r3` | `0.4106` | `0.4249` | `0.4465` | `0.2917` | `0.4750` | `0.3561` | `0.7528` | `0.6583` | `0.3493` | `13,139 / 20,773` |
| `frozen_50` | **`Oracle QA-S`** | `0.7537` | `0.7620` | `0.7636` | `0.5400` | `0.9019` | `0.6055` | `1.0000` | `1.0000` | `1.0000` | `3,602 / 7,016` |
| `frozen_50` | `B0_bm25_k3` | `0.5704` | `0.5726` | `0.6031` | `0.3800` | `0.6949` | `0.4458` | `0.8767` | `0.8200` | `0.5000` | `3,624 / 7,298` |
| `frozen_50` | **`B1_bm25_r1_k3`** | `0.5840` | `0.5864` | `0.6074` | `0.3800` | `0.6949` | `0.4731` | `0.8833` | `0.8400` | `0.4933` | `6,847 / 13,028` |

Paired bootstrap `95% CI` vs `B0_bm25_k3` on blind holdout (`n=120`):
- `B1_bm25_r1_k3`: `delta=+0.0235`, `CI95=[+0.0026, +0.0513]`, `6W/0L/114T` (statistically positive, zero regressions; kept offline only because absolute gates remain unmet).
- `B2_no_r1_r2`: `+0.0373`, `CI95=[-0.0378, +0.1039]`, `22W/19L/79T` (crosses zero, lost selection).
- `B2_r1_r2`: `+0.0353`, `CI95=[-0.0375, +0.1025]`, `21W/19L/80T` (crosses zero, lost selection).
- `B3_r1_r2_r3`: `-0.0455`, `CI95=[-0.1257, +0.0286]`, `18W/26L/76T` (`13` false abstentions, `P95=20,773 ms` > `15 s`).

Selective answering transfer (`holdout`, `n_pos=120`, `n_neg=20`; note verified negatives in the archived run used synthetic `mean_logprob=-1.2`):
- **Locked `frozen_a2` (`thr=0.7755`, active default):** coverage `0.9000` (**PASS**), refusal `1.0000` (**PASS**), `AURC=0.2667`, `Brier=0.3306`.
- Diagnostic `refit_a2` (`cal=60`, `thr=0.44`): coverage `0.7583` (**FAIL**), refusal `1.0000` (**PASS**), `AURC=0.2303`, `Brier=0.2048`.

### 4. Single-T4 Serving, Parity & Live Native E2E

| Suite (Provenance) | Key Results | Status |
|---|---|---|
| **Scheduler `S3` vs `S2`** (`0332c36bfabc4de2` vs `f20947f8bfd747df`) | `c ≤ 4`: `228/228` vs `212/212`; `closed_c16`: `0.7167` vs `0.5500 rps`; `open_loop`: `0.6444` vs `0.5778 rps`; mem growth `1.42%` vs `1.88%` | **PASS** |
| **Runtime Parity Regression** (`a896e42693534e43`) | `11/11` gates; `delta=0` token estimate parity; clean OCR-BM25 (`0` UUID prefix); `selective` parity (`e2e_avg=9,137.5 ms`, `verify_avg=4,018.2 ms`); real GPU OOM recovery; peak VRAM `70.03%`, freed `99.78%` | **PASS** |
| **Full Retrieval Regression** (`d2c3135cbd134f7c`, `566.34s`) | `OpenViIC` T2I `R@1=0.3948`, I2T `Hit@1=0.5847`; `MSVD-Vi` `R@1=0.6720`; warm query `P95=7.48 ms`, uncached `55.51 ms` | **PASS** |
| **RAG `frozen_50` Regression** (`29c269a39c364483`) | `Oracle ANLS=0.7537` (**PASS**), refusal `0.9333` (**PASS**), coverage `0.98` (**PASS**), schema `1.0` (**PASS**); `Evidence R@5=0.8767 < 0.90` & `RAG ANLS=0.5704 < 0.68` (**FAIL**) | **AI Quality FAIL** |
| **Live Native E2E (no Docker)** (`0ecd10848c7c4e3f`, `1,946.56s`) | Real PG16 + Redis + Qdrant `v1.12.4` + MinIO + Celery + API + `ai-service`; Functional `9/9` (**PASS**), Security `3/3` (**PASS**), Performance `7/7` (**PASS**: search `P95=24.74 ms`, QA-S `c=1 P95=9,341.51 ms`, `324/324` 15-min `c=4` wave-batched stress, peak VRAM `69.69%`, mem growth `4.12%`, freed `100%`), live Qdrant HNSW `ANN Recall@10=1.0000` (**PASS**); AI Quality gates from offline suite honestly **FAIL** (`R@5 < 0.90`, `RAG ANLS < 0.68`) | **Functional/Sec/Perf PASS; AI Quality FAIL** |
| **Live Docker Compose GPU E2E** | Not executed on target deployment host | **NOT_EVALUATED** |

## Methodological & System Limitations

1. **Suite-scoped VRAM in archived `ae553209df8448dd`:** `peak_vram_ratio=0.9371` (`13,974.0 / 14,911.7 MB`) reflected the unreset CUDA peak across all ablated configs including rejected `B3`. Current `multihop_rag.py` resets peak VRAM per config and reports `winner_peak_vram_reserved_ratio` separately from `suite_peak_vram_reserved_ratio`.
2. **Wave-batched E2E stress:** `run_mixed_stress` submits batches of 4 concurrent requests and waits for each batch rather than using a continuous sliding window.
3. **Unannotated semantic grounding:** `ViInfographicVQA` lacks claim-level evidence span annotations (`semantic_claim_support` = **`NOT_EVALUATED`**).
4. **Archived `mean_logprob` on negative probes:** In `multihop_eval.py`, verified negative selective-answering probes use a fixed synthetic `mean_logprob=-1.2` rather than executing generation on the negative image.
5. **No audio stream in `MSVD-Vi`:** ASR adapters exist structurally but have no Vietnamese WER benchmark.
6. **Hard ceiling on locked checkpoints:** `Oracle` holdout `ANLS=0.6706` (`multi=0.5758`) confirms further RAG gains require new fine-tuning/model upgrades beyond the locked release.

## Artifact Provenance

| Artifact / Suite | Run ID |
|---|---|
| `dev_60` RAG ablation (`R1_ocr_bm25` + `A2_full`) | `66a5fa70bc804718` |
| `frozen_50` zero-tuning regression (`32px`) | `fd8f07c2d02f43a0` |
| Single-T4 token parity & scheduler comparison | `aa3bc119c80f4dc1` |
| Sustained stress (`S2` / `S3`) | `f20947f8bfd747df` / `0332c36bfabc4de2` |
| Final AI Core parity regression (post-refactor) | `a896e42693534e43` (archived `ecfe9ba07e944ec4`) |
| Full retrieval regression (`OpenViIC` + `MSVD-Vi`) | `d2c3135cbd134f7c` |
| RAG `frozen_50` regression | `29c269a39c364483` |
| Infographic `E2` train / eval / parity audit | `c1c5f4bf95824476` / `b6dae225f1104c37` / `efbf4f5d957c4687` |
| Live Native Production E2E (no Docker, post-refactor) | `0ecd10848c7c4e3f` (archived `ee9693cde8c444de`) |
| Final multi-hop RAG ablation (`B0–B3` + `frozen_50`) | `ae553209df8448dd` |

Machine-readable hashes and adapter lineage live in [configs/releases/release_lock.json](../configs/releases/release_lock.json) and [configs/releases/runtime_policy.json](../configs/releases/runtime_policy.json).

## Multimodal Extension Evaluation

Multimodal extension benchmarks (`multimodal-image-eval`, `multimodal-video-eval`, `multimodal-audio-eval`, `multimodal-qa-eval`) live under `offline/evaluation/multimodal/` and were evaluated on a Google Colab Tesla T4 runtime (SHA-256 verified). See [MULTIMODAL_BENCHMARKS.md](MULTIMODAL_BENCHMARKS.md), [V3.1_OPTIMIZATION_REPORT.md](V3.1_OPTIMIZATION_REPORT.md), [V3.2_RAG_OPTIMIZATION_REPORT.md](V3.2_RAG_OPTIMIZATION_REPORT.md), and [RELEASE_DECISION.md](RELEASE_DECISION.md).

## V3.2 Multimodal Reranker Candidate Summary (`Qwen3-VL-Reranker-2B`)

Full 4-way ablations, paired bootstrap 95% CIs, real-logprob calibration, T4 sequential swap E2E, and 19/19 SHA-256 manifest live in [V3.2_RAG_OPTIMIZATION_REPORT.md](V3.2_RAG_OPTIMIZATION_REPORT.md) (frozen lock in [RETRIEVAL_ARCHITECTURE_LOCK.md](RETRIEVAL_ARCHITECTURE_LOCK.md)):
- **`frozen_50` (`pool=10`, T4):** `Evidence R@5` **`0.8767 → 0.9300`** (**PASS `≥ 0.90`**); `RAG ANLS` `0.5704 → 0.6295` (`R2_mm`, `CI95=[+0.0126, +0.1222]`, `5W/0L`) / `0.6684` (`R2_mm_prune`, `CI95=[+0.0224, +0.1828]`, **FAIL `< 0.68`**); `multi` `0.4458 → 0.5387 / 0.5153` (**FAIL `< 0.60`**).
- **`val300_hold` (`120`):** `R@5` `0.7312 → 0.7597` (`CI95=[+0.0069, +0.0556]`); `RAG ANLS` `0.4561 → 0.5207 / 0.5211` (`+6.46 / +6.50 pp`). Real-logprob `SelectiveAnswerPolicy`: `refusal=1.0000` (**PASS**), `coverage=0.7333` (**FAIL `< 0.85`**), `Brier=0.1837`.
- **Single-T4 residency:** `8B` NF4 `return_logprobs=True` peaks at `13,420 MB` (`90.0%`); `2B` peaks at `4,128 MB` (`128`-tok) / `10,472 MB` (`256`-tok), requiring sequential swap (`shutdown_freed_ratio=0.9984`). Remains **opt-in candidate (`enabled=false`)**; `Qwen3-Reranker-0.6B` deleted.
