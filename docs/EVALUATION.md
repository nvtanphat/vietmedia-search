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

## Multimodal Extension & Reranker Evaluations

Detailed reports, paired bootstrap CIs, failure attributions, and SHA-256 artifact manifests are archived under `docs/experiments/`:

- [experiments/MULTIMODAL_BENCHMARKS.md](experiments/MULTIMODAL_BENCHMARKS.md) — Image region (`I2`), Crop I2I, `Whisper Large V3 Turbo`, `LAION-CLAP`, and earlier video/QA ablations.
- **Temporal & Multimodal RAG Progression (`2.1.0` → Unified Candidate):**
  - **Temporal PTS & `TACoS` baseline:** `mIoU=0.1489`, `R@5@0.5=0.2133`, `Oracle R@0.5=0.7933`, `MSVD-Vi` locked `4f R@1=0.6720`.
  - **`Qwen3-VL-Reranker-2B` vs `0.6B` (`pool=10`, T4):** `2B` replaced deleted `0.6B`; on `frozen_50`, `Evidence R@5` rose `0.8767 → 0.9300` (**`PASS`** `≥ 0.90`), `RAG ANLS` `0.5704 → 0.6295 / 0.6684`, `val300_hold` `0.4561 → 0.5207 / 0.5211`.
  - **Single-T4 residency:** `8B` NF4 `return_logprobs=True` peaks at `13,420 MB` (`90.0%`); `2B` peaks at `4,128 MB` (`128`-tok) / `10,472 MB` (`256`-tok), requiring sequential swap (`shutdown_freed_ratio=0.9984`).
- [RELEASE_DECISION.md](RELEASE_DECISION.md) — Current unified candidate verdict (`PROMOTE_CANDIDATE_WITH_EXPLICIT_GAPS`). Historical `2.1.0` lock remains at [configs/releases/release_lock.json](../configs/releases/release_lock.json).

## Unified Final Optimization Benchmarks (`runs/final_opt/`)

All runs below executed on **Colab Pro Tesla T4 (`14,912.7 MB`)** (`11.17 CU` total, `194.10 → 182.93 CU`) and are pinned in `runs/final_opt/sha256_manifest.json` (`30` files). Candidate configs: [release_lock_unified_candidate.json](../configs/releases/release_lock_unified_candidate.json) + [runtime_policy_unified_candidate.json](../configs/releases/runtime_policy_unified_candidate.json).

### 1. Joint `OpenViIC + MSVD-Vi` SigLIP-2 Dual-LoRA (`joint_siglip2_report.json`)

Dev selection (`ov_dev=2,006/9,976`, `ms_dev=188/940`): `R0_pretrained` (`0.3789 / 0.5149`), `R2_dual_lora` (`0.4219 / 0.6489`), `J1_warm_text` (`0.4588 / 0.6468`), **`J2_warm_dual` pilot winner** (`0.5094 / 0.6489`, peak `0.6500` @ step 60), `J3_fresh_dual` (`0.5127 / 0.6160`). Continuation `FULL_J2_warm_dual_cont_150` (`step450`, SHA-256 `f376a3bc...`) won cleanly (1 corrupt train JPEG `00000007169.jpg` filtered explicitly; 3 trailing truncated test JPEGs logged).

| Frozen Test (`2,001/10,000` & `175/875`) | `R2_dual_lora` | `FULL_J2` Winner | Paired Δ / 95% Bootstrap CI |
|---|---:|---:|---|
| `UIT-OpenViIC` T2I `R@1` | `0.3944` | **`0.5450`** | **`+15.06 pp`** (`[+14.19, +15.96] pp`) |
| `UIT-OpenViIC` T2I `R@5` | `0.6270` | **`0.7749`** | **`+14.79 pp`** (`[+14.00, +15.56] pp`) |
| `UIT-OpenViIC` T2I `R@10` | `0.7141` | **`0.8432`** | **`+12.91 pp`** (`[+12.16, +13.65] pp`) |
| `UIT-OpenViIC` T2I `MRR` / `nDCG@10` | `0.5029 / 0.5465` | **`0.6491 / 0.6913`** | — |
| `UIT-OpenViIC` I2T `Hit@1` / `Hit@5` / `Hit@10` | `0.5852 / 0.8151 / 0.8886` | **`0.7241 / 0.9190 / 0.9585`** | — |
| `MSVD-Vi` `4f` `R@1` / `R@5` / `R@10` | `0.6720 / 0.8994 / 0.9349` | **`0.6789 / 0.9063 / 0.9394`** | `R@1 +0.69 pp` (`[-0.92, +2.29] pp`) |
| `MSVD-Vi` **`8f`** `R@1` / `MRR` / `nDCG@10` | — | **`0.6949 / 0.7834 / 0.8190`** | `16f`: `0.6857 / 0.7799 / 0.8170` |

### 2. `TACoS` Silent Moment Localization (`tacos_opt_results.json`, `tacos_vlm_rerank.json`)

- Val sweep (`16` vids / `80` q): `base_v1` `mIoU=0.1132, R@5@0.5=0.2000`; embedding-space background centering **rejected** (`ctr_a1.0`: `mIoU=0.0974, R@5@0.5=0.1375`). `b1.0_raw` won val (`0.1240`) but regressed test (`0.1028`, CI `[-9.79, -2.42] pp`).
- Root cause: `100%` of static-camera `TACoS` videos emitted degenerate full-video `[0, duration]` shots bypassing `contrast_beta` (fixed in `_append_shot_proposals()`).
- Final test (`25` vids / `150` q): `noshot_16_32_48_max_b0.5` + `Qwen3-VL-Reranker-2B` (`3f`, `98k` px, `4,142 MB` VRAM, `1,759.33 s`): **`mIoU=0.1657`** (**`FAIL`** `< 0.20`), **`R@1@0.5=0.1333`**, **`R@5@0.5=0.3000`** (**`PASS`** `≥ 0.30`).

### 3. Balanced QLoRA, Unified RAG & Selector Ablation (`balanced_vqa_pilot_summary.json`, `stage3b/`, `stage3c/`)

- `dev_60` QLoRA pilot (`800` balanced `50/50` rows, `lr=2e-5`, SHA-256 `652d6d5b...`): `ExpA_final` `0.6269` (`S=0.6077, M=0.6461`), `FullCorpus_final` `0.6920` (`S=0.7243, M=0.6597`), **`Balanced_warm_pilot` `0.7105`** (`S=0.7577, M=0.6634, F1=0.7448, EM=0.5833, P95=5,334.9 ms`).
- `frozen_50` Oracle QA (`32px`, `BAL`): **`ANLS=0.7932`** (`S=0.8845, M=0.7018, F1=0.7874, EM=0.5600, P95=6,804.2 ms`).
- Retrieval (`BM25(15) ∪ SigLIP(5) + 2B`): **`frozen_50 Ev R@5=0.9400`** (`PASS ≥ 0.93`, `all_r5=0.9000`); `val300_hold Ev R@5=0.7882`.
- Selector ablation (`dev_60` winner: `BAL_strict_m3_s_prune=0.5998` vs `FC_m3=0.5852`, `BAL_m4=0.5821`, `FC_m4=0.5656`; earlier `intent_prune` rejected due to `plan.is_complex` misrouting):

| Split | Variant | **ANLS** | Paper | F1 | EM | Single | Multi | Fed R / AllR | `avg_k` | P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val300_hold (120)` | `FC_strict_m3_s_prune` | `0.5331` | `0.5307` | `0.5474` | `0.3750` | `0.5110` | `0.5518` | `0.7604 / 0.6583` | `3.00` | `5,531.8` |
| `val300_hold (120)` | **`BAL_strict_m3_s_prune`** | **`0.5467`** | `0.5445` | `0.5478` | `0.3833` | `0.5352` | `0.5564` | `0.7604 / 0.6583` | `3.00` | `5,770.4` |
| `frozen_50 (50)` | `FC_strict_m3_s_prune` | `0.6389` | `0.6439` | `0.6446` | `0.4000` | `0.7815` | `0.4962` | `0.9133 / 0.8200` | `2.74` | `6,958.1` |
| `frozen_50 (50)` | **`BAL_strict_m3_s_prune`** | **`0.6769`** | `0.6818` | `0.6639` | `0.3800` | `0.7444` | **`0.6093`** | `0.9133 / 0.8200` | `2.74` | `7,299.8` |

Fresh paired bootstrap `95% CI` (`n_boot=5,000, seed=42`, `BAL - FC`):
- `val300_hold`: overall **`+1.36 pp`** (`[-2.88, +5.93] pp`), single `+2.42 pp` (`[-3.78, +9.06]`), multi `+0.46 pp` (`[-5.50, +6.42]`).
- `frozen_50`: overall **`+3.80 pp`** (`[-2.83, +10.46] pp`), single `-3.71 pp` (`[-12.57, +2.01]`), **multi `+11.31 pp` (`[+2.36, +21.72] pp`)**.

### 4. Real-Logprob Selective Gate & Live Single-T4 E2E (`final_t4_e2e.json`)

- `SelectiveAnswerPolicy` fitted on `val_300_cal` (`rerank_top1=2.664, mean_logprob=2.725, ocr_overlap=1.135, bias=-1.422, thr=0.35`): `val300_hold` **`cov=0.858, ref=1.000`** (`selA=0.581`); `frozen_50` `cov=0.940, ref=0.800` (**`FAIL`** `< 0.90`).
- Live T4 sequential `2B ↔ 8B` swap (`14,912.7 MB`):
  - **Component serving (`final_t4_e2e.json`):** warm `/internal/embed/text` P95 **`5.15 ms`** (cold `40,725.16 ms`), `/internal/rerank` cold `21,863.27 ms` / swapback `20,364.91 ms` / **warm `209.72 ms`** (gold `c1: 0.8071` vs `c2: 0.3074`), `/internal/qa` cold swap `80,799.42 ms` / **warm P95 `1,226.77 ms`** (`mean_logprob=-0.020933`), peak reserved VRAM **`8,908.0 MB (59.73%)`**, shutdown freed **`99.75%` (`22.0 MB` left)**.
  - **Full API→RemoteAIRuntime→`ai-service` E2E (`final_audit_e2e.json`, `vms-unified-joint-bal-rerank2b-candidate`, `gen=g_f2fe4cf1b370d4e1`):** Alembic `0001→0003` SQLite head, candidate fail-closed gate, `build_video_hierarchy` (`global=8, shots=4, kfs=8, cov=1.0`), honest audio rejection, auth/tenant isolation, text/I2I/video search, `QA_RAG_ANSWERABLE` (`status=answered`, `66,5 triệu đồng`, `cites=1`, cold `wall_ms=104,499.41`), `QA_RAG_UNANSWERABLE` (`status=insufficient_evidence`, `cites=0`), `QA_VIDEO_8F` (`status=answered`, `4` colors / `4` citations), `QA_INVALID_SEG_FAILCLOSED`, `FAIL_CLOSED_503_UNAVAILABLE` all **`PASS`**. Warm embed P95 **`40.97 ms`**, warm QA `P50/P95` **`1,504.03 / 1,514.22 ms`**, 2-cycle `2B↔8B` swap VRAM **`[8,846.0, 8,846.0] MB`** (zero drift), peak **`9,072.0 MB (60.83%)`**, shutdown freed **`99.76%` (`22.0 MB` left)**. Total Colab Pro T4 spend including this audit: **`12.56 CU`** (`194.10 → 181.54 CU`, `Active assignments: 0`).

### 5. Final Audit T4 Stress & In-VM Browser E2E (`S20`)

All runs below executed on **Colab Pro Tesla T4 (`14,912.7 MB` VRAM, `12,975 MB` CPU RAM, `0B` swap)** (`1.52 CU`, `180.21 → 178.69 CU`; followed by a final `2.46 CU` post-fix sprint `178.69 → 176.23 CU`, `Active assignments: 0`; cumulative project spend `17.87 CU`).

- **Post-fix selective T4 regression (`selective_regression_t4.json`, SHA-256 `57c202ea4ed95c1c16c08d81c75d9bbf30e9abd69165a9cbf67166780e0ab7d9`):**
  - Verified adapters (`FULL_J2` `f376a3bc...`, `Balanced_warm_pilot` `652d6d5b...`), `active_generation="g_df68af39992aaa4d"`, `duration_clamp_ok=true`.
  - Live `Qwen3-VL-Reranker-2B` reordered `"vid::hanoi"` to top-1 (`0.516406`, raw `0.645508`) over `"vid::bay"` (`0.453711`, raw `0.317139`, `model_load_ms=23,574.94`, `rerank_ms=1,859.98`).
  - Live `Qwen3-VL-8B` answered `"17,6"` (`mean_logprob=-0.002176`, `model_load_ms=79,435.78`); repeated `2B` rerank hit cache in **`36.76 ms`** (`cache_hits=2`, `scored_count=0`) while preserving `qa_qwen3_vl` residency (`qa_8b_still_resident=true`, peak VRAM `7,108.0 MB`).
- **Full Native Stack E2E with EasyOCR Enabled (`native_e2e_and_recordings.json`, SHA-256 `9a14b2aabfeb2630d7cf10b6a8f1ac8b21fe9e6bf4aa33ed7604448726ed4778`):**
  - Stack: `PostgreSQL 16 + Redis + Qdrant v1.12.4 + moto S3 server` *(MinIO binary URL returned HTTP 404)* `+ Celery (VMS_ENABLE_OCR=true) + FastAPI + ai-service (GPU) + Next.js 15.5.12` on `127.0.0.1` (`g_df68af39992aaa4d`).
  - Curated public-license workspace (`12/12` READY assets: `6` CC0 photos, `2` tourism infographics `6` OCR segments each, `1` 40.04 s 3-scene video `28` segments, `3` FLEURS/ESC-10 audio files `4/4/1` segments).
  - Real API path: temporal video moment search `"đường phố xe máy Hà Nội"` localized `[15500, 28500] ms` (`score=0.719531`, `modality="hybrid_moment"`, `reranked=true`); live `latency_breakdown_ms` reported (`retrieval=399.94`, `rerank=509.96`, `media_load=58.78`, `qa_inference=4,345.80`, `selective_verify=3,562.21`, `model_load=101,832.54`, `total=110,888.97 ms`).
  - Headless Chromium `1920×1080` Playwright UI verification: multi-segment selection (`multi_segment_badge=true`, count `2`), search cancel (`AbortController` + `"Hủy tìm"`, `search_cancel_ok=true`), degraded banner (`degraded_banner_ok=true`), `/upload` (`ui_upload_ready=true`), and 4 real-UI GIF recordings (`docs/assets/demo/{overview,image-retrieval,temporal-retrieval,grounded-qa}.gif`).
- **Live GPU component validation (`audit_gpu_validation.json`):**
  - Streaming `45s` 4fps MP4: `planned=25, yielded=25, max_batch_len=12, coverage_ratio=1.0, tracemalloc_peak_mb=2.95, all_plan_images_none=true`.
  - Video rerank (`Qwen3-VL-Reranker-2B`): `score=[0.501465], load_ms=19,781.7, latency_ms=2,990.82` (non-fatal `transformers 5.24.1` `video_metadata` fps warning).
  - Coarse-to-fine moments (`FULL_J2` embeddings, only `kf_0` in `dense_hits`): localized `[27500, 36500] ms`, `segment_id="clip_g"`, `anchor_segment_id="kf_8"`, `qa_bounds_accepted=[27500, 36500, null]`.
  - Diacritic-normalized CLAP VI→EN mapping (`dim=512, norm=1.0`): `"tiếng chó sủa" → "dog barking"`, `"cho dang sua ngoai san" → "dog barking"`, `"tieng mua roi" → "rain falling"`, `"em be khoc" → "crying baby"`, OOV `"tiếng đàn bầu cổ"` preserved.
- **10-cycle multi-residency stress test (`audit_stress_900s.json`, post cache-before-load + `device_map` + `malloc_trim(0)` fix):**
  - **`duration_s=1,563.07`**, **`cycles=10/10`**, **`110/110` requests OK (`0` failed, `0` timeout)**, **overload burst (`12` concurrent, `c=1, q=4`): `5` OK, `7` rejected `429`, `0` other**. *(Note: audio residency cycles used curated FLEURS/ESC-10 WAV media.)*
  - **`VmRSS`:** `3,070.7` (C1) → `3,103.2` (C2 warmup) → `3,108.5 MB` (C10) (**`+0.17%`**, peak HWM `8,329.3 MB`, `9,023.9 MB` host RAM free) vs pre-fix OOM kill in cycle 3 (`7,798.7 → 9,258.1 MB`).
  - **VRAM reserved:** flat **`9,206.0 / 14,912.7 MB` (`61.73%`, `0.0%` drift)**, post-shutdown **`22.0 MB` (`99.76%` freed)**.
  - **Latency P95 (ms):** `search_warm=99.45` (`n=19`), `rerank_cold_swap=23,521.76`, `rerank_cache_8b_resident=35.17` (`n=10`, hits `2B` cache without evicting `8B`; earlier warm unswapped `rerank_warm` P95 `539.74 ms`), `qa_img_cold_swap=95,548.24`, `qa_img_warm=2,311.46`, `qa_vid_warm=4,813.85`, `qa_aud_warm=7,802.31`, `asr=13,511.15`, `clap=6,386.62` (`10/10` `qa_img_cold_swap` exceeded `60 s` total deadline and succeeded via `ai_model_load_timeout_s=180`).
- **S20 In-VM Live GPU Browser E2E (`s20_browser_e2e.json`, strictly `127.0.0.1`, zero public tunnel):**
  - Stack: Next.js `15.5.12` + FastAPI + `RemoteAIRuntime` + `ai-service` (mandatory `VMS_AI_SERVICE_TOKEN`, `VMS_ENVIRONMENT=production`) + **SQLite + local-path Qdrant + local disk blob store (`enable_ocr=false`)** — explicitly distinct from **Live Docker Compose GPU E2E (`NOT_EVALUATED`)**.
  - Results (`console_errors=[]`): `login=ok`, `search("giá vàng") → 39.jpg top-1`, `POST /v1/qa` (`QA-C0`, `"Giá vàng lúc 9h30 ngày 15/9/2023 là bao nhiêu?"`) → **`status="answered"`, `"68,6 triệu đồng/lượng"`, `108,567.22 ms` cold swap**, `citation[0]` (`segment_id`, `asset_version_id`, `media_type="image_region"`, `bbox=[0.15, 0.15, 0.85, 0.85]`), `/qa` history persisted under `S20 Demo`, `/upload` & `/library` HTTP `200`. (`latency_breakdown` field returned `null` in JSON; later verified live in `native_e2e_and_recordings.json`.)
- **SHA-256 of Final Audit Artifacts:**
  - `selective_regression_t4.json`: `57c202ea4ed95c1c16c08d81c75d9bbf30e9abd69165a9cbf67166780e0ab7d9`
  - `native_e2e_and_recordings.json`: `9a14b2aabfeb2630d7cf10b6a8f1ac8b21fe9e6bf4aa33ed7604448726ed4778`
  - `audit_stress_900s.json` (`1,563.07 s` final run): `e0b795054fb5a171a8a93920a62d78a2c7b92d21a7f27cf724afd550385d0c64`
  - `audit_gpu_validation.json`: `926afc7f0f03099c48e9257f3bd5f068c9c821937f29949752e9f30e98f0fa73`
  - `s20_browser_e2e.json`: `75b67ec59312abe11f91dc41704ece145b967c46ad1ad6cc2c8f5af4f9bda73a`
  - `overview.gif`: `fbd3681cc5e2fab02e0e63ad08428d8add337bf95082252ab564ab833b115aec`
  - `image-retrieval.gif`: `b9af6bc0d83bb8ae973d8485a82b4abd4d33eeb7266831dbfc103daf330e6cd7`
  - `temporal-retrieval.gif`: `f9b6ee6b2f73c66c104df51a6c6f4c5c1ae329e6c7888cee4dc87d5fd6d75deb`
  - `grounded-qa.gif`: `c8e30ef9fc3fea818f5c8ddea97672450aac5b4a5e3a69f1b828e0a5fd5d9db1`

### 6. Post-Refactor Live Native T4 E2E & Wire-Parity Fixes (`2633224`)

Executed on **Colab Pro Tesla T4 (`15,360 MB`, `1.41 CU`: `139.64 → 138.23 CU`, `Active assignments: 0`)** against real `PostgreSQL 16 + Redis + Qdrant v1.12.4 (client 1.12.2, 0 warnings) + moto S3 + Celery (VMS_ENABLE_OCR=true) + FastAPI (RemoteAIRuntime) + ai-service + Next.js 15` (`g_df68af39992aaa4d`, `FULL_J2` `f376a3bc...`, `Balanced_warm_pilot` `652d6d5b...`).

- **7 real production bugs caught & fixed from live E2E:**
  1. `/internal/qa` HTTP wire dropped `numeric_consistency_status` (`src/vietmedia/serving/app.py`, `client.py`), causing API responses to always show `"not_evaluated"`.
  2. `/internal/rerank` HTTP wire dropped `score_type` (`audio_client.py`, `rerank_api.py`), forcing `"raw"` on distributed serving.
  3. `numeric_grounding.py` missed `"tổng lượng"` in `_SUM_RE` and blindly summed all numbers on multi-metric EasyOCR posters, falsely rejecting the exact sum **`"30,2"`** (`12,6 + 17,6`) as `invalid_output`; fixed to align `_SUM_RE` and return `unverified` (`multi_metric_operands_ambiguous`) on multi-label OCR dumps.
  4. `load_video_evidence_spans()` (`provenance.py`) and `_apply_lexical_rrf()` (`temporal.py`) allowed filename BM25 matches on zero-OCR/zero-ASR videos (`Từ vịnh biển đến phố phường.mp4`) to receive a false `"hybrid_moment"` label; fixed to require real non-empty `Artifact` text (`"multiscale"` after fix).
  5. Quiet real Vietnamese speech (`Kỳ nghỉ và trải nghiệm.wav`, `pcm_f32le`, `rms=0.001784`, `peak=0.01357`) was dropped as `"silence"` at `0.002`; fixed `-c:a pcm_s16le` and unified digital silence floor `0.0005` (`-66 dBFS`) across `audio_asr.py` and `audio_clap.py` *(audio CLAP threshold fix committed post-E2E, re-verified by unit tests; `NOT_EVALUATED` on live re-ingest)*.
  6. `_MSG_NO_VALID_IMAGES` in `qa.py` updated to cover image, text, and audio evidence.
  7. Verified post-fix `2633224` results: `12/12` READY (`0` Qdrant point collisions), `Kỳ nghỉ` ASR top-1 (`"asr"`), `VID_MOMENTS` `[15500, 28500] ms` `multiscale` `reranked=true`, `QA_MULTI_CMP` `"12,6; 17,6"` (`consistent`, `2` cites, `89.5 s` cold), `QA_C0_INFO` `"110"` (`consistent`, `2` cites), `QA_C0_SUM` `"30,2"` (`answered`, `unverified`, `2` cites), `QA_REFUSAL` refused, `404` tenant isolation, `422` invalid segment before GPU, `reindex` `202 → READY`, shutdown VRAM **`3.0 / 15,360.0 MB` (`99.98%` freed)**, Playwright UI smoke (`bm25_ui_ok=true`, `library_ok=true`, `upload_form_ok=true`, `console_errors=[]`, `api_http_errors=[]`).
- **Live `AB_CTX` (`Balanced_warm_pilot` + real `EasyOCR` on 5 tourism infographic questions):** Both `include_evidence_context=False` (`Q0`) and `True` (prod) achieved **`5/5` exact numeric accuracy** (`"17,6"`, `"108,2"`, `"110"`, `"17,6 > 12,6"` vs `"12,6; 17,6"`, `"30,2"`), with `ctx=True` adding `~0.2–0.7 s` latency on multi-image prompts.
- **Open empirical finding (domain-shifted selective calibration):** Locked `SelectiveAnswerPolicy` (`rerank_logprob_ocr`, `thr=0.35`, fitted purely on OCR-heavy `ViInfographicVQA`) falsely abstained on exact answers for open-ended OCR-free audio/video QA (`DIAG_AUD`: raw `"du lịch"`, `mean_logprob=-0.5271`, `ocr_overlap=0.0`, `score=0.1989 < 0.35`; `DIAG_VID`: raw `"Đảo, xe hơi, đường phố, tàu."`, `mean_logprob=-0.5449`, `ocr_overlap=0.0`, `verification="supported"`, `score=0.1913 < 0.35`). Locked threshold kept immutable; modality-conditioned selective calibration remains future work.
- **Still `NOT_EVALUATED`:** Full post-refactor `E0–E7` ablation on frozen `OpenViIC`/`MSVD-Vi`/`TACoS` splits (encoder weights unchanged), live `MinIO` binary (substituted with `moto`), and Live Docker Compose GPU E2E.

### 7. Targeted Post-Refactor RAG Context A/B & CLAP Fix (`7f1e02c` → parser fix)

Because retrieval/VLM weights and `select_strict_multimodal_evidence()` outputs (`0` diffs across `dev_60`, `cal_60`, `hold_120`, `frozen_50`) remained unchanged, `OpenViIC`, `MSVD-Vi`, `Whisper FLEURS vi_vn`, `TACoS`, and `10-cycle T4 stress` were not re-run. Executed targeted single-variable paired A/B on **Colab Pro Tesla T4 (`14,912.7 MB`, `0.99 CU`: `138.23 → 137.24 CU`, `Active assignments: 0`)** comparing `include_evidence_context=False` (`Q0` baseline) vs `True` (production prompt) on **`Balanced_warm_pilot` (`652d6d5b...`)** + cached `rk_{dev,hold,f50}_bm15_sig5.json` (`use_selective_citations=True`, `allow_visual_fallback=False`, `total_pixel_budget=1,200,000`).

| Split (`n`) | Variant | Raw **ANLS** | Gated ANLS *(pre-fix → post-fix)* | Paper | F1 | EM | `invalid_output` *(pre → post)* | P50 / P95 (ms) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_60` (`60`) | `Q0_ctx_false` | **`0.5998`** (`S=0.6634, M=0.5362`) | `0.5059 → 0.5059` | `0.5830` | `0.6575` | `0.4833` | `10 → 9` (`16.7% → 15.0%`) | `2,955 / 7,080` | `7,214 MB` |
| `dev_60` (`60`) | `PROD_ctx_true` | `0.5936` (`S=0.6243, M=0.5629`) | `0.4918 → 0.5035` | `0.5885` | `0.6398` | `0.4667` | `9 → 8` (`15.0% → 13.3%`) | `4,312 / 6,504` | `8,320 MB` |
| `val300_hold` (`120`) | `Q0_ctx_false` | `0.5467` (`S=0.5352, M=0.5564`) | `0.4576 → 0.4731` | `0.5445` | `0.5478` | `0.3833` | `18 → 16` (`15.0% → 13.3%`) | `3,087 / 6,076` | `8,320 MB` |
| `val300_hold` (`120`) | `PROD_ctx_true` | **`0.5574`** (`S=0.5354, M=0.5761`) | `0.4722 → 0.4870` | `0.5463` | `0.5756` | `0.4333` | `17 → 15` (`14.2% → 12.5%`) | `4,067 / 7,042` | `8,320 MB` |
| `frozen_50` (`50`) | `Q0_ctx_false` | **`0.6769`** (`S=0.7444, M=0.6093`) | `0.5550 → 0.5550` | `0.6818` | `0.6639` | `0.3800` | `10 → 10` (`20.0% → 20.0%`) | `3,239 / 7,076` | `8,320 MB` |
| `frozen_50` (`50`) | `PROD_ctx_true` | `0.6654` (`S=0.7473, M=0.5835`) | `0.5530 → 0.5530` | `0.6697` | `0.6729` | `0.4200` | `9 → 9` (`18.0% → 18.0%`) | `4,274 / 9,028` | `8,320 MB` |

- **Exact reproducibility:** `Q0_ctx_false` reproduced `stage3c_selector_ablation.json` to 4 decimal places on all three splits (`0.5998`, `0.5467`, `0.6769`).
- **Paired bootstrap `95% CI` (`PROD_ctx_true - Q0_ctx_false`, `n_resamples=5,000, seed=42`, raw ANLS):**
  - `dev_60`: `-0.62 pp` (`[-7.51, +5.92] pp`, `6W/6L/48T`).
  - `val300_hold`: `+1.07 pp` (`[-2.16, +4.16] pp`, `13W/7L/100T`).
  - `frozen_50`: `-1.15 pp` (`[-9.33, +7.58] pp`, `9W/11L/30T`).
  - All CIs cross zero while `PROD_ctx_true` adds `+32%` to `+46%` P50 latency (`~+1.0–1.4 s/query`). *(Note: synthetic negative rows in this script used a `rerank_top1=0.05` placeholder instead of real distractor rerank scores, so negative refusal rates from this run are excluded from release gating; positive answerable coverage at `thr=0.35` was `0.9167 → 0.95` on `dev_60`, `0.8417 → 0.8833` on `val300_hold`, `0.94 → 0.92` on `frozen_50` pre-gating, dropping to `0.7167–0.80` after hard `numeric_mismatch` gating.)*
- **Two live bugs caught & fixed in this pass:**
  1. **`audio_clap._load_wav_48k_mono()` (`7f1e02c`):** crashed with `wave.Error: unknown format: 3` on IEEE-float `pcm_f32le` `.wav` (`Kỳ nghỉ và trải nghiệm.wav`, `rms=0.001784`). Fixed by catching `wave.Error` and falling back to FFmpeg `-c:a pcm_s16le`; live T4 CLAP check (`laion/clap-htsat-unfused` @ `8fa0f1c6...`) yielded `windows_old_0002=0 → windows_new_00005=1`, `shape=[1, 512]`, `norm=[1.0]` (`Buổi sáng`: `3` windows, `Bản hòa âm`: `3` windows). *(Limitation: `translate_acoustic_query_vi_to_en()` leaves `"bản nhạc hòa âm"` and `"tiếng người nói chuyện"` untranslated Vietnamese, and `"chirping birds"` ranked `Kỳ nghỉ` `0.1377` vs `Buổi sáng` `0.1372`.)*
  2. **`numeric_grounding.py` parser bugs + wrapper policy (`contracts.py`):** fixed attached-unit backtracking (`1.300kg` → `1.0` now `1300.0`) and range hyphens parsed as negative signs (`0,5%-1%`, `26/7 -11/8/2024`, `9-17/11/2024`). Then updated `wrap_direct_answer_as_grounded_response()` to hard-reject only explicit contradictions (`unit_mismatch`, `entity_or_year_binding_conflict`, `contradicts_full_set_operation`, `operation_mismatch:*`), surfacing OCR-absent `unmatched_numeric_value` as `status="answered"` with `numeric_consistency_status="unverified"` instead of falsely dropping valid answers. Re-evaluated directly via `wrap_direct_answer_as_grounded_response()` on all 6 saved GPU JSONLs and ground truth:
     - **`GT_ORACLE` false `invalid_output`:** `val300_hold` **`26/120 (21.7%) → 1/120 (0.8%)`** (`multi::3073`), `frozen_50` **`10/50 (20.0%) → 1/50 (2.0%)`** (`3146`).
     - **`ANLS_gated` / `invalid_output` (vs pre-fix):** `dev_60 Q0` `0.5059 → 0.5824` (`10 → 2`, `22` unverified), `dev_60 PROD` `0.4918 → 0.5848` (`9 → 1`, `21` unverified), `val300_hold Q0` `0.4576 → 0.5467` (`18 → 0`, `44` unverified), `val300_hold PROD` `0.4722 → 0.5574` (`17 → 1`, `42` unverified, catching `multi::9380` `ANLS=0.0`), `frozen_50 Q0` `0.5550 → 0.6583` (`10 → 1`, `19` unverified), `frozen_50 PROD` `0.5530 → 0.6454` (`9 → 1`, `18` unverified). *(Residual `0.8–2.0%` false-reject rate stems from cross-clause year-binding collisions on multi-chart posters.)*
- **Artifact SHA-256 (`scratch/rebench_7f1e02c/`):** `dev_60_Q0` `b8d4b5fe...`, `dev_60_PROD` `f702fa53...`, `val300_hold_Q0` `24536e79...`, `val300_hold_PROD` `0e335c0b...`, `frozen_50_Q0` `8d33c353...`, `frozen_50_PROD` `d88d8322...`, `clap_check.json` `4173daab...`.

### 8. Final Locked Regression on `HEAD 08d3329` (Release Lock Run)

Executed on a single **Colab Pro Tesla T4 (`14,912.7 MB` / `15,360 MB` reported by `nvidia-smi`)** with zero code changes, zero training/fine-tuning, zero threshold edits, and exact locked datasets/adapters/seeds (`2.64 CU`: `137.24 → 134.60 CU`, `Active assignments: 0`). GitHub Actions CI run `52681795584` on `08d3329`: **`completed / success` (`4/4` jobs)**.

| Subsystem / Dataset | Reference (`runs/final_opt/` or `v3`) | `HEAD 08d3329` Measured | Δ vs Reference | Status |
|---|---|---|---:|---|
| `UIT-OpenViIC` (`2,001/10,000`, `FULL_J2` `f376a3bc...`) | T2I `R@1=0.5450`, `R@5=0.7749`, `R@10=0.8432`; I2T `Hit@1=0.7241` | T2I **`R@1=0.5456`**, `R@5=0.7753`, `R@10=0.8431`; I2T **`Hit@1=0.7246`** (`MRR=0.6494/0.8097`) | `+0.06 / +0.04 / -0.01 / +0.05 pp` *(FP32 vs FP16 rounding)* | **`PASS`** |
| `MSVD-Vi` `4f` (`175/875`, `FULL_J2`) | `R@1=0.6789`, `R@5=0.9063`, `R@10=0.9394`, `MRR=0.7752` | **`R@1=0.6789`**, `R@5=0.9063`, `R@10=0.9394`, `MRR=0.7752` | **`0.000000`** | **`PASS`** |
| `MSVD-Vi` `8f` (`175/875`, `FULL_J2`) | `R@1=0.6949`, `R@5=0.9006`, `R@10=0.9371`, `MRR=0.7834` | **`R@1=0.6949`**, `R@5=0.9006`, `R@10=0.9371`, `MRR=0.7837` | **`0.000000` `R@1`** | **`PASS`** |
| `TACoS` (`25v/150q`, `R2_dual_lora` `ba3d0cee...` + `2B` `3f`/`98k`) | `mIoU=0.1657`, `R@1@0.5=0.1333`, `R@5@0.5=0.3000` | **`mIoU=0.1657`**, **`R@1@0.5=0.1333`**, **`R@5@0.5=0.3000`** *(pre-rerank `0.1270 / 0.2867`, `4,140 MB`)* | **`0.0 / 0.0 / 0.0`** | **`R@5 PASS` / `mIoU FAIL`** |
| `Whisper Large V3 Turbo` (`FLEURS vi_vn 60`, `extract→transcribe`) | `WER=0.1534`, `CER=0.0704` | **`WER=0.153421`**, **`CER=0.070419`**, `RTF=0.0637`, `1,980 MB` (`edge_cases` `5/5`) | **`+0.000021` WER** | **`PASS`** |
| `LAION-CLAP` (`ESC-50 fold 5`, `200` / `37` classes) | `EN MRR=0.8912`, `Raw VI=0.0916`, `Mapped=0.4295` (`Hit@1=0.4054`) | `EN=0.8912`, `Raw VI=0.0916`, **`Mapped=0.4520`** (`Hit@1=0.4324`, `1,180 MB`); demo `encode_audio_file_windows()` `3/3/1` (`norm=1.0`) | **`+0.0225` Mapped MRR** | **`PASS`** |
| `Qwen3-VL-Reranker-2B` raw score parity (`f50 70`, `hold 150`) | `runs/final_opt/stage3b/rk_*_bm15_sig5.json` | **`max_abs_diff = 0.0`** on both `frozen_50` and `val300_hold` (`4,262 MB`) | **`0.000000`** | **`PASS`** |
| `RAG` single-pass authoritative (`PROD_ctx_true` + `08d3329` wrapper) | `Q0` (`stage3c`): `f50=0.6769`, `hold=0.5467` | `f50`: `ANLS_raw=0.6654`, `gated=0.6454`; `hold`: `ANLS_raw=0.5574`, `gated=0.5574` *(see §7; `phase2` double-weighted note below)* | `f50 -1.15 pp` / `hold +1.07 pp` vs `Q0` *(CI crosses `0`)* | **`f50 FAIL` (`<0.68`)** |
| `Selective` (`thr=0.35`, **real `2B` + real `8B` LP on negs**) | `hold ref=1.00`, `f50 ref=0.80` *(prior cached run)* | `val300_hold` (`30` neg): **`ref=0.9333` (`28/30`)**, `neg_rk=0.2595, neg_lp=-0.7224`; `frozen_50` (`20` neg): **`ref=0.7500` (`15/20`)**, `neg_rk=0.3137, neg_lp=-0.5073` | Honest real-rerank neg evaluation | **`hold PASS` / `f50 FAIL`** |
| Full Native GPU E2E (`08d3329`, `PG16+Redis+Qdrant+moto+Celery EasyOCR+API+ai-service+Next build`) | `2633224` (`12/12` READY) | `12/12` READY (`0` Qdrant collisions), **`Kỳ nghỉ` `embedding_refs=1` + `timed_asr_chunks=2` + `hybrid:audio_clap+asr` top-1**, warm img **`39.0 ms`**, `VID_MOMENTS` `[15500,28500]` `multiscale` `reranked=true`, `QA_MULTI_CMP` `"12,6; 17,6"` `consistent`, `QA_C0_INFO` `"110"` `consistent`, `QA_C0_SUM` `"30,2"` `answered`/`unverified`, `QA_REFUSAL` refused, `404`/`404`/`422`/`no_token` fail-closed, `reindex` `202→READY`, shutdown VRAM **`0.0 / 15,360.0 MB` (`100.0%` freed)** | Zero regressions | **`PASS`** *(w/ noted limits)* |
| Live Docker Compose GPU E2E / `MinIO` binary / `semantic_claim_support` | — | Not executed (`moto` S3 used; no span-level NLI annotations) | — | **`NOT_EVALUATED`** |

- **Disclosed methodological notes & minor residual issues:**
  1. **`phase2_audio_rag.py` double-weighting confounder (excluded from release claims):** when re-running `rerank_modality_aware()` on positive pools, `phase2_audio_rag.py` accidentally passed stage-3b's `fused` score as `base_score`, applying `2B` reranking a second time (`0.9375*rk + 0.0625*raw`). That inflated `Ev R@5` (`f50=0.9533`, `hold=0.8097`), `ANLS_raw` (`f50=0.6927`, `hold=0.5778`), and positive `coverage` (`0.94`/`0.8833`). Only raw `2B` parity (`max_abs_diff=0.0`) and pure single-pass negative probes (`base_score=0.5`, `refusal=0.7500/0.9333`) from `phase2_rag_selective.json` are used for gating; single-pass §7 numbers remain authoritative for `ANLS_raw`/`gated`.
  2. **Direct-caller `UnifiedASRAdapter.transcribe()` edge-case:** passing a `pcm_f32le` `.wav` directly without calling `extract_audio_wav_16k()` first raises `wave.Error: unknown format: 3` inside `_load_wav_array_16k()` (production worker flow `extract_audio_wav_16k() → transcribe()` succeeded cleanly).
  3. **Whisper on wordless music WAVs:** `Buổi sáng ở làng quê.wav` and `Bản hòa âm thiên nhiên.wav` triggered Whisper's standard silence/music hallucination (`"Hãy subscribe cho kênh Ghiền Mì Gõ..."`); real Vietnamese speech (`Kỳ nghỉ và trải nghiệm.wav`) transcribed accurately.
  4. **OCR-free QA selective domain shift:** `QA_VID` and `QA_AUD` in `phase3_e2e_08d3329` were conservatively refused (`insufficient_evidence`) by the ViInfographicVQA-calibrated `thr=0.35` gate (locked threshold untouched).
  5. **`phase3` trailing test-helper exit:** optional `_compare_q0_vs_ocr_context()` at the end of `phase3_e2e_08d3329.py` passed `str` instead of `Path` to `RemoteAIRuntime` after all API/GPU checks had completed and saved `phase3_e2e_08d3329.json`; `next build` compiled cleanly (`0` errors), while Playwright runtime smoke was not re-run in `phase3` (prior `2633224` smoke passed with `0` console/API errors and `apps/web/` was untouched).
- **Final Regression SHA-256 Manifest (`scratch/final_reg_08d3329_out/`):**
  - `phase1_retrieval.json`: `de48251d250cf42edd86582e5e99c0ec33875f16848d84db4ed30639b96b958b`
  - `phase1b_openviic.json`: `67e7b98302e38bb288930ed1b9853eed63dd3f95de5d69b5d0c0a067ff33185c`
  - `phase1_tacos.json`: `874f6c9286f274b9dbe1b3f004b83d1374d9164501597865d0a2f6693cb1144d`
  - `phase2_audio.json`: `a9d13a81a5f7167010cee0dfa7556faab98369beccd403dae7c57dcae3744da7`
  - `phase2_rag_selective.json`: `9087326428af77bc37771f109c3f8fa23e5e799a6bc4e8e84db7d7291b96c83b`
  - `phase3_e2e_08d3329.json`: `f15d4ffe96d2a3f649db0b02b92958f7ad0dc6fa9fee2dc44a3b45d96a67d8a0`
  - `live_2b_rerank_scores.json`: `8007d7edb62735cf7f985e8a31852556a1fa5801b41611701bb4995f6e1fb861`
  - `prod_rag_frozen_50.jsonl`: `ca2319898543a39bb3f3f75337d7cbe1a92145b54479cfbf63ccfc8e7db9d260`
  - `prod_rag_val300_hold.jsonl`: `ec414d4159030422a5e4da7835290e8149fe3b47749ba87e991571cdbf02d9dc`
