# VietMedia Search

Vietnamese multimodal retrieval (text-to-image, text-to-video) and grounded infographic QA built with open-weight local models.

- Technical spec: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md)
- Engineering rules: [AGENTS.md](AGENTS.md)
- Release lock: [configs/releases/release_lock.json](configs/releases/release_lock.json) (`vms-v2.1-g4-locked-fullcorpus-16119`)

## Status

| Stage | Scope | Status | Summary |
|---|---|---|---|
| **G0** | Data audit | **PASS** | 3 datasets audited; 0 decode errors, 0 cross-split leakage after removing 49 duplicate entries (46 exact SHA-256) from OpenViIC train/dev. Official test untouched. |
| **G1** | Model smoke | **PASS** | Verified SigLIP2 (`1.136B` total: `428M` vision / `708M` text, dim `1152`) and `Qwen/Qwen3-VL-8B-Instruct` 4-bit NF4 FP16 `sdpa` on NVIDIA T4. |
| **G2** | Retrieval baselines | **PASS** | OpenViIC dev (`2,006` images / `9,976` queries), MSVD-Vi dev (`188` clips / `940` queries). |
| **G3** | Ablations, QLoRA & Retrieval FT | **PASS / LOCKED** | **Retrieval:** `R2_dual_lora` (`caps=4, lr=1e-4`, ep2) hits `R@1=0.6489` (`+13.40%`), `R@10=0.9043` on MSVD-Vi dev (`188/940`). **QA:** promoted `FullCorpus_final` (`16,119` eligible QA: `single=0.7861`, `paper_ANLS=0.7050`, `EM=0.5533`, `dev_60=0.7104`, latency `-17.4%`), keeping `ExpA_final` (`val_300=0.7084`, `multi=0.6658`) as rollback. |
| **G4** | Frozen test & release bundle | **PASS** | **Retrieval frozen test:** `MSVD-Vi` **`R@1=67.20%`**, `UIT-OpenViIC` official test (zero-shot) T2I **`R@1=39.49%`** / I2T **`R@1=58.42%`**; serving parity FP16 vs FP32 cosine **`1.000000` / `0.999998`**. **QA frozen test (`50` items):** overall **ANLS `0.7447`**, **Paper ANLS `0.7470`**, `F1=0.7662`, `EM=0.5400`, `single=0.8760`, `multi=0.6134`, `100%` structural validity. Portable release bundle verified. |
| **G5** | Backend, Frontend & Packaging | **SOURCE READY** | Single-GPU-owner `ai-service` + bounded queue/deadline backpressure, CPU-only `api`/`worker-cpu`, atomic job claims/lease recovery/outbox, strict no-fabrication QA citations, honest whole-clip video indexing (`4f mean`), scrypt+JWT AuthZ (`/v1/auth/*`), Next.js `15.5.12` studio UI with lockfile, Docker Compose, and CI. Local Docker E2E pending G6. |
| **G6** | Local Docker E2E & Hardening | Pending | Scheduled for local deployment validation (live upload/ingest/search/QA, load/security checks, ANN parity). |

## Models & Datasets

Upstream model revisions are pinned in [configs/models.json](configs/models.json) and [configs/releases/release_lock.json](configs/releases/release_lock.json).

- **Retrieval:** `google/siglip2-so400m-patch14-384` (`e8e487298228002f3d8a82e0cd5c8ea9c567f57f`) — `padding="max_length"`, `max_length=64`, `lowercase=True`, `float16`, `batch_size=32`, `embedding_dim=1152`, video `4` uniform frames + `mean` pooling, `cosine_exact`.
- **Multimodal QA:** `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`) — HF Transformers, BitsAndBytes 4-bit NF4, double quant, `float16` compute, `sdpa`, frozen vision encoder, language-only LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `batch_size=1`, `max_new_tokens=256`, `temperature=0.0`).
- **Locked QA inference preprocessing:** dynamic resolution with shared `1.2M` total pixel budget (`per_image_min=200,704`, `per_image_max=1,003,520`, snapped to Qwen3-VL's true `32px` grid: `patch_size=16 × spatial_merge_size=2`) and `response_strategy="option_c_direct_wrapper"`. Effective runtime policy (reconciling historical `patch_multiple=28` in immutable `release_lock.json`, canonical `easyocr`, `r1_ocr_bm25` `fixed_k3` for QA RAG, `A2_full` selective answering, and `cost_aware_deadline` scheduler) is versioned in [configs/releases/runtime_policy.json](configs/releases/runtime_policy.json).
- **Single-T4 serving default:** `DeadlineScheduler` with `cost_aware_deadline` (`S3`, quantile latency estimator + exact processor/tokenizer token counting `delta=0` + memory-aware admission + cooperative generation cancellation). Sustained `1,051.6s` T4 stress (`0332c36bfabc4de2`): `0` timeouts / `0` failures across all 6 stages, `c ≤ 4` `228/228 = 100%`, `closed_c16` `0.7167 rps` (`+30.3%` vs `S2` `0.5500 rps`), `open_loop` `0.6444 rps` (`+11.5%` vs `S2` `0.5778 rps`), memory growth `1.42%`, peak reserved VRAM `69.46%`, shutdown freed `99.78%`.
- **Canonical QA RAG parity (`vms-runtime-v1-dev60-locked`):** `dev_60` (`66a5fa70bc804718`) selected `EasyOCR` + `R1_ocr_bm25 (fixed_k3)` (`ANLS=0.5898`, `+0.1176` vs `R0=0.4722`) + `A2_full` (`thr=0.7755`, `cov=94.4%`, `refusal=100%`); zero-tuning `frozen_50` regression (`fd8f07c2d02f43a0`) achieved `Oracle=0.7537`, `RAG=0.5704` (`+0.0449` vs `R0=0.5255`), `cov=98.0%`, `refusal=93.33%` (`14/15`), `AURC_bin=0.2654`, `token_estimate_parity=5/5` (`evidence_recall_at_5=0.8767` and `rag_anls=0.5704` remain honestly `FAIL` vs `0.90` / `0.68`).
- **Final AI Core stabilization & parity freeze (`ecfe9ba07e944ec4`, 11/11 gates PASS):** verified fail-closed `RuntimePolicy` loading, UUID-free clean OCR-BM25 parity, real `top1_visual`/`visual_margin`/`mean_logprob` propagation in `bm25` selective mode (`12/12` features), end-to-end `latency_ms` including selective verification (`avg 9,336.5 ms` incl. `4,164.0 ms` verify), exact processor token estimation (`delta=0`), peak reserved VRAM `70.03%`, real GPU OOM recovery, zero slot leaks, and `99.78%` shutdown cleanup (`8,508.7 → 18.3 MB`).
- **Locked LoRA adapter (`FullCorpus_final`, `16,119` QA) SHA-256:** `7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8` (rollback `ExpA_final`: `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`, `E1`: `3543de5197f5c82b79d4e75a582340185dfe3c33061e2884894f8dbaa404064a`).
- **Datasets (3 approved):**
  1. `UIT-OpenViIC` — Vietnamese image retrieval (`9,044` train / `2,006` dev / `2,001` test images).
  2. `MSVD-Vi` (`NTQAI/MSVD-Video-Captioning-Vi`, rev `aebe0f58168ce426ead23bb41c87dee3e6e1dd37`) — clip retrieval (`1,200` clips, `858` unique URLs, `39,268` captions; no audio streams).
  3. `ViInfographicVQA` (`duytranus/ViInfographicVQA`, rev `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2`) — Vietnamese infographic QA (`18,399` official train, `16,119` eligible after excluding `dev_60`/`val_300`/test image groups; full-corpus continuation across all `16,119` completed, final `val_300`/`dev_60` evaluation pending).

## Measured Results

### 1. Retrieval preprocessing ablation (pretrained SigLIP-2)

Switching SigLIP2 text encoding to its training contract (`padding="max_length", max_length=64, lowercase=True`):

| Dataset | Variant | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| `openviic_dev` | `pad_dynamic_orig` | `0.0472` | `0.0999` | `0.1305` | `0.0780` | `0.0842` |
| `openviic_dev` | **`pad_max64_lower`** | **`0.3790`** | **`0.6049`** | **`0.6944`** | **`0.4867`** | **`0.5289`** |
| `msvd_vi_dev` | `pad_dynamic_orig` | `0.0511` | `0.1202` | `0.1660` | `0.0987` | `0.1013` |
| `msvd_vi_dev` | **`pad_max64_lower`** | **`0.5149`** | **`0.7553`** | **`0.8330`** | **`0.6232`** | **`0.6681`** |

### 2. Video frame count × pooling ablation (`MSVD-Vi` dev, `189` clips / `945` queries)

| Config | R@1 | R@5 | R@10 | MRR | nDCG@10 | Encode time |
|---|---:|---:|---:|---:|---:|---:|
| **`4f mean` (locked)** | **`0.5132`** | **`0.7545`** | **`0.8328`** | **`0.6221`** | **`0.6672`** | **`195.06s`** |
| `4f max` | `0.5079` | `0.7333` | `0.8201` | `0.6132` | `0.6566` | `195.06s` |
| `8f mean` | `0.5132` | `0.7481` | `0.8286` | `0.6200` | `0.6643` | `415.19s` |
| `8f max` | `0.4741` | `0.7291` | `0.8169` | `0.5891` | `0.6379` | `415.19s` |

### 3. MSVD-Vi dual-tower LoRA sweep & ablations (`837` train clips, `188` dev clips / `940` queries)

Controlled 3-epoch sweep (`batch_clips=8`, `4f mean`, `r=16, alpha=32, dropout=0.05`, cosine warmup `5%`, `seed=42`):

| Config | `caps/clip` | `lr` | **R@1** | **R@5** | **R@10** | **MRR** | **nDCG@10** | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `R0_pretrained` | — | — | `0.5149` | `0.7553` | `0.8330` | `0.6233` | `0.6682` | Baseline |
| `R3_SIGROT` (`w=0.5`, ep1) | `2` | `5e-5` | `0.6032` | `0.8394` | `0.8947` | `0.7063` | `0.7484` | Rejected |
| `R4_attn_pool` (ep1) | `2` | `5e-5` | `0.6032` | `0.8394` | `0.8947` | `0.7061` | `0.7482` | Rejected |
| `R2_dual_lora` | `2` | `1e-5` | `0.5926` | `0.8181` | `0.8872` | `0.6930` | `0.7362` | Rejected |
| `R2_dual_lora` | `4` | `1e-5` | `0.5947` | `0.8277` | `0.8894` | `0.6965` | `0.7395` | Rejected |
| `R2_dual_lora` | `2` | `2e-5` | `0.6096` | `0.8372` | `0.8968` | `0.7086` | `0.7508` | Rejected |
| `R2_dual_lora` | `4` | `2e-5` | `0.6106` | `0.8383` | `0.8936` | `0.7099` | `0.7508` | Rejected |
| `R2_dual_lora` (rollback) | `2` | `5e-5` | `0.6351` | `0.8489` | `0.8957` | `0.7283` | `0.7653` | Rollback |
| `R2_dual_lora` | `4` | `5e-5` | `0.6372` | `0.8468` | `0.8979` | `0.7316` | `0.7683` | Superseded |
| **`R2_dual_lora` (locked, ep2)** | **`4`** | **`1e-4`** | **`0.6489`** | **`0.8553`** | **`0.9043`** | **`0.7387`** | **`0.7754`** | **Promoted** |
| `R2_dual_lora` | `4` | `2e-4` | `0.6457` | `0.8457` | `0.9032` | `0.7351` | `0.7725` | Peak passed |

**Zero-shot cross-dataset transfer (`UIT-OpenViIC dev`, `2,006` images / `9,976` queries, trained solely on MSVD-Vi):**
- `R0_pretrained`: `R@1=0.3786`, `R@5=0.6050`, `R@10=0.6949`, `MRR=0.4866`, `nDCG@10=0.5289`
- `R2_msvd_transfer` (`caps=2, lr=5e-5`, rollback): `R@1=0.4232 (+0.0446)`, `R@5=0.6575`, `R@10=0.7373`, `MRR=0.5307 (+0.0442)`, `nDCG@10=0.5736`
- **`R2_msvd_transfer` (`caps=4, lr=1e-4`, locked):** **`R@1=0.4219 (+0.0433)`**, **`R@5=0.6536`**, **`R@10=0.7361`**, **`MRR=0.5292 (+0.0426)`**, **`nDCG@10=0.5722`**

**One-shot frozen retrieval test (`G4`, zero test tuning, locked adapter SHA-256 `ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`):**

| Frozen Test Split | Variant | T2I/V **R@1** | R@5 | R@10 | MRR | nDCG@10 | I2T **R@1** | I2T R@5 | I2T R@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MSVD-Vi` (`175` clips / `875` queries) | `R0_pretrained` | `0.5566` | `0.7943` | `0.8697` | `0.6664` | `0.7111` | — | — | — |
| `MSVD-Vi` (`175` clips / `875` queries) | **`R2_dual_lora` (locked)** | **`0.6720` (+11.54%)** | **`0.8994`** | **`0.9349`** | **`0.7719`** | **`0.8097`** | — | — | — |
| `UIT-OpenViIC` (`2,001` imgs / `10,000` queries) | `R0_pretrained` | `0.3488` | `0.5774` | `0.6624` | `0.4560` | `0.4977` | `0.5637` | `0.8006` | `0.8716` |
| `UIT-OpenViIC` (`2,001` imgs / `10,000` queries) | **`R2_dual_lora` (zero-shot transfer)** | **`0.3949` (+4.61%)** | **`0.6271`** | **`0.7145`** | **`0.5030`** | **`0.5467`** | **`0.5842` (+2.05%)** | **`0.8151`** | **`0.8896`** |

*Comparison note against `ViSigLIP-OT` (arXiv:2602.22678, `221M` params trained in-domain on OpenViIC: T2I `R@1=39.19% / R@5=66.71% / R@10=76.04%`, I2T `R@1=57.21% / R@5=83.83% / R@10=90.79%`): our locked `SigLIP-2 + R2 LoRA` uses a larger `1.14B` backbone (`8.0M` trainable LoRA params, zero OpenViIC training images), exceeding `ViSigLIP-OT` on T2I/I2T `R@1` while trailing on `R@5`/`R@10`.*

**Paired bootstrap (`MSVD-Vi`, 2,000 resamples, seed `42`):**
- `R2 (caps=4, lr=1e-4)` vs `R2 (caps=2, lr=5e-5)`: `MRR +0.0104` (`95% CI [+0.0024, +0.0188]`), `R@1 +0.0138` (`[0.0000, +0.0298]`, `W/L/T = 157/85/698` on MRR).
- Locked retrieval adapter SHA-256: `ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`.

Retrieval training smoke verified FP32 multi-positive sigmoid loss (`4.22372`), SIGROT unbalanced OT (`0.40245`, `transport_mass=0.43738`), `TemporalAttentionPool` (`grad_norm=1.973327`), `nonfinite_grads=0`, peak VRAM `8,760.5 MB`.

### 4. QA: Independent `val_300` learning curve (`1.2M` dynamic res + Option C)

`val_300` (`150` single + `150` multi, `476` unique images) has **zero image-group overlap** with E1/E2 training, Experiment A training, `dev_60`, and official test.

| Checkpoint | Total QA exposure | Overall ANLS | Paper ANLS | Token-F1 | EM | Single (`150`) | Multi (`150`) | Avg / P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_baseline_val300` | `1,600` | `0.6668` | `0.6614` | `0.6952` | `0.5100` | `0.7261` | `0.6075` | `4940.9` / `4336.3` / `8431.0` |
| `ExpA_step1600_val300` | `3,200` | `0.6862` | `0.6811` | `0.7066` | `0.5233` | `0.7401` | `0.6324` | `4861.6` / `4328.8` / `8194.6` |
| `ExpA_final_val300` (rollback, 50/50 balanced) | `4,800` | **`0.7084`** | `0.7005` | `0.7163` | `0.5333` | `0.7510` | **`0.6658`** | `4773.0` / `4287.0` / `7685.6` |
| **`FullCorpus_final_val300` (locked, 100% eligible)** | **`16,119`** | `0.7057` | **`0.7050`** | **`0.7231`** | **`0.5533`** | **`0.7861`** | `0.6254` | **`3944.3` / `3394.4` / `7633.7`** |

**Paired bootstrap (`val_300`, 2,000 resamples, seed `42`):**
- `ExpA_final` vs `E1_baseline`: **`+0.0417` ANLS**, `95% CI [+0.0168, +0.0690]`, `W/L/T = 34/11/255`.
- `ExpA_final` vs `ExpA_step1600`: **`+0.0222` ANLS**, `95% CI [+0.0051, +0.0405]`, `W/L/T = 16/5/279`.
- `FullCorpus_final` vs `ExpA_final`: overall ANLS `-0.0027` (`[-0.0263, +0.0219]`, statistically tied), `paper_ANLS +0.0045`, `EM +0.0200`, **single `+0.0351` (`[+0.0025, +0.0712]`, `21W/6L`)**, **multi `-0.0405` (`[-0.0765, -0.0073]`, `16W/29L`)** → promoted `FullCorpus_final` for 100% corpus coverage, stronger single-image/paper_ANLS/F1/EM/`dev_60`, and `17.4%` lower latency; retained `ExpA_final` as rollback for multi-image-heavy workloads.

*`FullCorpus_final` per-`answer_source` (`val_300` ANLS): `question-span` `0.9384`, `image-span` `0.8587`, `non-extractive` `0.6892`, `Non-Span` `0.6677`, `multi-span` `0.6596`, `Multi-Image Spans` `0.6280`, `Cross-Image Synthesis` `0.5657`.*

**Cross-session exact resume parity (`2× Tesla T4`, v2 atomic checkpoints):**
- Verified identical `dataset_hash`, `config_hash`, `ordered_qid_sha256`, `opt_steps=6`, `data_cursor=12`, `exposure_count=12`, and **`max_abs_loss_diff = 0.000000`** across all 8 resumed samples (`cuda:0 = 5,438.5 MB`, `cuda:1 = 7,312.6 MB`).

### 5. Historical QA regression (`dev_60`)

| Config | Overall ANLS | Paper ANLS | Token-F1 | EM | Single | Multi | Avg latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base direct VQA | `0.3330` | `0.3109` | `0.4645` | `0.2333` | `0.5267` | `0.1393` | `6097.0` |
| `E1_dyn_1.2M` | `0.6595` | `0.6610` | `0.6882` | `0.5167` | `0.6863` | `0.6327` | `3836.8` |
| `ExpA_final_dev60` (locked) | `0.6785` | `0.6873` | `0.7224` | `0.5167` | `0.6939` | `0.6631` | `4509.6` |
| `FullCorpus_final_dev60` | **`0.7104`** | **`0.7180`** | **`0.7469`** | **`0.5500`** | **`0.7577`** | `0.6631` | **`3582.8`** |

### 6. Frozen QA test (`G4`, `FullCorpus_final`, `1.2M` dynamic res + Option C)

Evaluated via canonical `offline/kaggle/kernels/evaluation/qa.py` (`VMS_EVAL_MODE=frozen`, `Qwen3VLAdapter` with SHA-256 + `adapter_config.json` verification):

| Split (`50`-item frozen subset) | **ANLS** | **Paper ANLS** | **Token-F1** | **EM** | Schema / Ref valid | Avg / P50 / P95 (ms) | Peak VRAM (`cuda:0` / `cuda:1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`50`)** | **`0.7447`** | **`0.7470`** | **`0.7662`** | **`0.5400`** | `100% / 100%` | `4286.8` / `3683.6` / `9688.1` | `3,673 / 4,100 MB` |
| **Single-image (`25`)** | **`0.8760`** | **`0.8604`** | **`0.9058`** | **`0.7600`** | `100% / 100%` | `3447.4` / `2965.7` / `7955.4` | — |
| **Multi-image (`25`)** | **`0.6134`** | **`0.6337`** | **`0.6265`** | **`0.3200`** | `100% / 100%` | `5126.1` / `4341.8` / `10240.1` | — |

**Serving parity (NVIDIA T4):** `SiglipRetrievalEncoder` FP16 vs FP32 cosine = **`1.000000` (text) / `0.999998` (image)**; base vs LoRA cosine = `0.962708` (text) / `0.975741` (image).

## Architecture

```text
apps/
  api/                  # FastAPI /v1/* routes, SQLAlchemy DB, Alembic migrations, storage (s3/qdrant), services
  worker/               # Thin Celery CPU tasks (ingest, purge, outbox dispatch, lease recovery)
  web/                  # Next.js 15.5.12 + React 19 + TypeScript studio UI
src/vietmedia/          # Pure production AI runtime (zero offline/training/eval imports; zero upward apps/ imports)
  config.py             # ReleaseLock, RuntimePolicy, RetrievalConfig, QAConfig, LoRAAdapterSpec, GateResult
  grounding.py          # EvidenceItem, EvidenceCandidate, QAClaim, GroundingAudit, citation validation
  perception.py         # ffprobe/OpenCV probe, shot boundaries, adaptive keyframes, OCR (EasyOCR/PaddleOCR 3.x) & ASR
  retrieval/            # engine.py, hybrid.py (BM25 + RRF + numeric tokenize_vi), siglip.py
  qa/                   # contracts.py, preprocessing.py (32px Qwen3-VL grid), pipeline.py, qwen.py (exact token est), rag.py
  serving/              # scheduler.py (DeadlineScheduler S0-S3), runtime.py (AIRuntime + RuntimePolicy), client.py, app.py
offline/                # Strictly excluded from production Docker images via .dockerignore & COPY rules
  datasets/             # audit.py, corpus_manifest.py, qlora_corpus.py
  training/             # engine.py, qlora.py, qlora_config.py, checkpoint.py, unseen_corpus.py, retrieval_losses.py, temporal.py
  evaluation/           # retrieval_*, qa_*, validation/{common,counterfactual,retrieval,rag,profiling,stress}.py
  release/              # build_bundle.py (portable G4 release bundle builder/verifier)
  kaggle/               # cli.py, package_core.py, metadata.json, kernels/{ablation,baselines,evaluation,perception,smoke,training}/
deployment/             # docker-compose.yml, override example, Dockerfile.{api,worker,web}
configs/                # stages.json, datasets.plan.json, models.json, releases/{release_lock,runtime_policy}.json
tests/                  # unit/{ai,data,infra}/ and integration/
docs/                   # Technical specification, ADRs, architecture docs
```

## Known Limitations

- **QA single/multi trade-off:** Full-corpus continuation over all `16,119` eligible QA (`76.2%` single / `23.8%` multi in the unseen pool) significantly improved single-image `val_300` ANLS (`0.7510 → 0.7861`, `+0.0351`) and `dev_60` (`0.6785 → 0.7104`) while reducing latency by `17.4%`, but regressed multi-image `val_300` ANLS (`0.6658 → 0.6254`, `-0.0405`). `FullCorpus_final` is promoted in `v2.1`; `ExpA_final` (`50/50` balanced) is packaged as rollback inside the portable release bundle.
- **Frozen QA test scope:** `frozen_qa.json` contains `50` items (`25` single + `25` multi), not the full `2,010`-item official `ViInfographicVQA` test split.
- **Answer-level SFT only:** `ViInfographicVQA` provides question-answer pairs without claim-level evidence spans, so `semantic_claim_support_status` is reported as `unannotated_not_evaluated`.
- **No audio in MSVD-Vi:** clips lack audio streams; Vietnamese ASR is implemented and tested structurally, not benchmarked for WER.
- **Deployment status:** G4 frozen evaluation is complete across all 3 datasets (`MSVD-Vi`, `UIT-OpenViIC`, `ViInfographicVQA` 50-item subset); G5 backend/frontend/Docker/CI artifacts are implemented and unit/API-tested, while live Docker deployment and end-to-end validation (G6) have not yet been executed.

## Local Verification & Startup

```powershell
ruff check apps src offline tests --select F401,F841,F811,F821
python -m unittest discover -s tests -v
```

To start the full stack locally after preparing `.env` (copied from `.env.example`) and ensuring the portable release bundle exists at `releases/vms-v2.1-g4-locked-fullcorpus-16119/`:

```powershell
Copy-Item .env.example .env
# Edit .env with strong POSTGRES_PASSWORD, VMS_S3_ACCESS_KEY, VMS_S3_SECRET_KEY, and VMS_AUTH_JWT_SECRET
docker compose -f deployment/docker-compose.yml --profile gpu up --build -d
# CPU-only API/infra smoke (ai-service disabled; /health/ready reports 503 until ai-service runs):
docker compose -f deployment/docker-compose.yml up --build -d
```

Secrets, `.env`, `runs/`, `data/`, `releases/`, and model weights are excluded from Git.
