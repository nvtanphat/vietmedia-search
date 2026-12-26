# Multimodal Benchmark Report

This report records the locked `2.1.0` reference baselines and the **completed Google Colab Tesla T4** (`14,912.69 MB`, PyTorch `2.14.1+cu130`, CUDA `13.0`) evaluation of the multimodal extension suites plus single-T4 verification. All 9 downloaded artifacts are SHA-256 verified against `bundle_sha256_manifest.json` (`runs/v3_colab_results/`, Colab VM released with zero active sessions).

> **Execution Environment Note:** Because Kaggle account `qucthai` batch GPU slots were occupied by unrelated `vietadaband-*` jobs (left untouched), all multimodal GPU benchmarks were executed on an official **Google Colab Tesla T4** runtime (`vms-v3-t4`) using the canonical `offline/evaluation/multimodal/` and `src/vietmedia/` modules and the locked release bundle (`ba3d0cee...`, `7a76c467...`). Zero fine-tuning was performed and no thresholds were lowered.

---

## 1. Preserved `2.1.0` Reference Baselines (Immutable Provenance)

From [configs/evaluation_protocol.json](../configs/evaluation_protocol.json) and [configs/releases/release_lock.json](../configs/releases/release_lock.json) (`vms-v2.1-g4-locked-fullcorpus-16119`):

| Metric | Split / Source | Exact Value | V2.1 Gate Status |
|---|---|---:|---|
| OpenViIC T2I R@1 / R@5 / R@10 / MRR | `2,001` imgs / `10,000` queries (zero-shot) | `0.3949` / `0.6271` / `0.7145` / `0.5030` | Reference |
| OpenViIC I2T Hit@1 / R@5 / R@10 | `2,001` imgs (any-of-5) | `0.584208` / `0.8151` / `0.8896` | Reference |
| MSVD-Vi T2V R@1 / R@5 / R@10 / MRR / nDCG@10 | `175` videos / `875` queries (`4f mean`) | `0.6720` / `0.8994` / `0.9349` / `0.7719` / `0.8097` | Reference |
| Oracle VQA ANLS (`frozen_50`, `28px` / `32px`) | `25` single + `25` multi | `0.7447` / `0.7537` | Reference |
| End-to-End RAG ANLS (`frozen_50`, `B0_bm25_k3`) | V2.1 default `E0` + `R1_ocr_bm25` | `0.5704` (multi `0.4458`) | **FAIL** (`< 0.68` / `< 0.60`) |
| RAG Evidence R@5 (`frozen_50`) | V2.1 default `E0` + `R1_ocr_bm25` | `0.8767` | **FAIL** (`< 0.90`) |
| Warm HTTP search P95 / HNSW ANN Recall@10 | Live Native E2E (`0ecd10848c7c4e3f`) | `24.74 ms` / `1.0000` | **PASS** |
| Semantic claim support | `ViInfographicVQA` (no span annotations) | — | **NOT_EVALUATED** |

---

## 2. V3 Colab Tesla T4 Benchmark Results (Proven, SHA-256 Verified)

### 2.1 GATE V3-2 — Image Region & I2I Retrieval (`v3_image_ablation.json`)

Protocol: strict **dev selection** (`UIT-OpenViIC` `dev`, `150` images / `746` queries / `750` region vectors) followed by **zero-tuning frozen test evaluation** (`test`, `300` images / `1,498` queries / `1,500` region vectors).

| Split | Mode | T2I R@1 | T2I R@5 | T2I R@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| `dev` (`150` / `746`) | `I0` (Global) | `0.7681` | `0.9236` | `0.9517` | `0.8398` | `0.8653` |
| `dev` (`150` / `746`) | `I1` (Region-only) | `0.7480` | `0.9303` | `0.9638` | `0.8291` | `0.8606` |
| `dev` (`150` / `746`) | **`I2` (Global + Region — dev winner)** | **`0.7748`** | **`0.9410`** | **`0.9719`** | **`0.8502`** | **`0.8790`** |
| `test` (`300` / `1,498`) | `I0` (Global baseline) | `0.5461` | `0.8017` | `0.8805` | `0.6606` | `0.7094` |
| `test` (`300` / `1,498`) | **`I2` (Global + Region)** | **`0.5648`** (`+1.87 pp`) | **`0.8164`** (`+1.47 pp`) | **`0.8979`** (`+1.74 pp`) | **`0.6759`** (`+1.53 pp`) | **`0.7257`** (`+1.62 pp`) |

- **Paired bootstrap 95% CI (`I2 - I0`, R@5):** dev `+0.0174` (`[+0.0080, +0.0282]`), frozen test **`+0.0147` (`[+0.0033, +0.0254]`, strictly > 0)**.
- **Global I2T (`test`):** `Hit@1=0.7667`, `Hit@5=0.9533`, `Hit@10=0.9833`, `MRR=0.8461`.
- **Crop I2I Retrieval (`300` queries):** **`R@1=0.9633`**, `R@5=0.9933`, `MRR=0.9772`, `nDCG@10=0.9810`.
- **Peak VRAM:** `3,454.0 MB` (`23.2%` of T4); elapsed `324.81 s`.
- **Gate Status:** **`PASS`** (subset protocol; note `I3/I4` OCR fusion not evaluated inside `v3_image_ablation.json`).

### 2.2 GATE V3-3 — Video Regression & Real Timestamped Moment Retrieval (`v3_video_ablation.json`)

- **MSVD-Vi Clip Regression (`80` `.avi` videos / `396` queries):** `R@1=0.8005`, `R@5=0.9343`, `R@10=0.9697`, `MRR=0.8652`, `nDCG@10=0.8896`, **`total_shots_retained=125`**, **`zero_dropped_shots=true`**.
- **Real Timestamped Moment Retrieval (`TACoS` from `yeliudev/VideoMind-Dataset`, `273` raw `.mp4` videos extracted, `50` timestamped queries):**

| Mode | mIoU | R@1@IoU=0.5 | R@5@IoU=0.5 | Notes |
|---|---:|---:|---:|---|
| `V0` (4-frame global = full video) | **`0.0759`** | `0.00` | `0.00` | Static-camera cooking baseline |
| `V1` (Keyframe) | `0.0238` | `0.02` | **`0.10`** | Localized hits, lower mean IoU |
| `V2` (Shot) | **`0.0759`** | `0.00` | `0.00` | Static camera yields 1 shot |
| `V3` (Hierarchical) | `0.0238` | `0.02` | **`0.10`** | `ΔmIoU vs V0 = -0.0521`, `CI95=[-0.0835, -0.0121]` |
| `V4` (Hierarchical + OCR/ASR) | `0.0238` | `0.02` | **`0.10`** | `ocr_hits=0`, `asr_hits=0` (silent cooking clips) |
| `V5` (Temporal smoothing + NMS) | `0.0365` | `0.00` | `0.02` | `ΔmIoU vs V0 = -0.0394`, `CI95=[-0.0706, -0.0074]` |

- **Peak VRAM:** `2,520.0 MB` (`16.9%` of T4); elapsed `297.35 s`.
- **Gate Status:** MSVD-Vi retention **`PASS`** (`zero_dropped_shots=true`); TACoS `V3–V5` moment localization **`FAIL`** (`mIoU` significantly below `V0` on static-camera frozen clips, even though `V1/V3` achieved higher `R@5@IoU=0.5=0.10` vs `0.00`).

### 2.3 GATE V3-4 — Vietnamese ASR & LAION-CLAP Audio (`v3_audio_benchmark.json`)

- **Runtime compatibility finding:** `faster_whisper` (`ctranslate2`) requires `libcublas.so.12` and is incompatible with CUDA `13.0` (`torch 2.14.1+cu130` on Colab, `2.11.0+cu130` on Kaggle lock). Evaluated native PyTorch `transformers` FP16 instead. `vinai/PhoWhisper-small` is gated (`401` without `HF_TOKEN`), so ungated `openai/whisper-small` served as the transparent baseline.
- **Vietnamese ASR (`google/fleurs` `vi_vn` test, `60` samples, CC-BY-4.0):**

| Model | Mean WER | Mean CER | Mean RTF | Peak VRAM | Gate |
|---|---:|---:|---:|---:|---|
| `openai/whisper-small` (baseline) | `0.2740` | `0.1450` | `0.1164` | `856.0 MB` | Baseline |
| **`openai/whisper-large-v3-turbo`** | **`0.1534`** | **`0.0704`** | **`0.0903`** | **`1,966.0 MB`** | **`PASS`** (`RTF <= 0.15`, `VRAM <= 5.5 GB`) |

- **Paired bootstrap 95% CI (`turbo - small` WER):** **`-0.1206` (`CI95=[-0.1445, -0.0978]`, statistically significant `-12.06 pp` error reduction)**.
- **Zero-Shot Sound Retrieval (`laion/clap-htsat-unfused`, `512`-d separate space, `ashraq/esc50` fold 5, `200` clips / `37` categories, `48 kHz` resampled, Peak VRAM `1,192.0 MB <= 2.0 GB`):**

| Query Condition | MRR | mAP | nDCG@10 | Hit@1 | Hit@5 | Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| **Raw Vietnamese (authentic 50-class queries)** | `0.0916` | `0.0720` | `0.0561` | `0.0541` | `0.0541` | `0.0257` |
| **Offline VI → EN term mapping** | **`0.4295`** | **`0.4119`** | **`0.4021`** | **`0.4054`** | **`0.4324`** | **`0.3140`** |
| **English prompt (upper bound)** | `0.8912` | `0.8516` | `0.8759` | `0.8378` | `0.9459` | `0.7154` |

- **Edge cases verified:** `no_audio_stream`, `silence`, `decode_error`, `missing_file` (`decode_error`), `audio_not_indexed` (`audio_indexing_pipeline_not_enabled`) — all **`PASS`**.
- **Gate Status:** **`PASS`** (with documented limitation: CLAP requires offline VI→EN query mapping/translation and performs weakly on raw Vietnamese prompts; `PhoWhisper-small` gated).

### 2.4 GATE V3-5 — End-to-End Visual QA (`dev_60.jsonl`, `v3_qa_rag_ablation.json`)

Real end-to-end `Qwen3-VL-8B-Instruct` `FullCorpus_final` (`7a76c467...`, `adapter_active=true`) inference on all 60 items (`30` single + `30` multi).

| Variant | ANLS | Paper ANLS | Token-F1 | EM | Single | Multi | Ref Valid | Avg Cites | P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V2.1_baseline`** (uniform pixel budget) | **`0.6920`** | **`0.6986`** | **`0.7241`** | **`0.5500`** | `0.7243` | **`0.6597`** | `1.00` | `1.88` | `2,956.6 / 4,831.0` |
| `V3_candidate` (decay weights, no OCR + selective cites) | `0.6418` | `0.6500` | `0.6935` | `0.5167` | `0.7243` | `0.5594` | `1.00` | `1.00` | `2,939.9 / 5,077.2` |

- **Paired bootstrap 95% CI (`V3 - V2.1` ANLS):** **`-0.0502` (`CI95=[-0.1057, -0.0092]`, statistically significant regression!)**.
- **Root cause:** Without OCR text overlap, `compute_question_aware_allocation_weights()` falls back to rank decay (`1/sqrt(idx+1)`), starving later evidence images in multi-image questions (`multi_ANLS -10.03 pp`).
- **Peak VRAM:** `7,110.0 MB` (`47.7%` of T4); elapsed `474.77 s`.
- **Gate Status:** **`FAIL`** (rejected from promotion; V2.1 uniform dynamic pixel budget retained). `semantic_claim_support_status = unannotated_not_evaluated`.

### 2.5 Single-T4 Serving Verification (`v3_single_t4_verification.json`)

| Check | Result | Gate |
|---|---|---|
| Warm `SigLIP-2` text encode `P50 / P95` | `51.11 ms / 60.96 ms` | **`PASS`** (`<= 500 ms`) |
| `SigLIP-2` peak reserved VRAM ratio | `0.1548` (`2,308 / 14,912.69 MB`) | **`PASS`** (`<= 0.90`) |
| Real GPU OOM recovery | `oom_recovered = true` | **`PASS`** |
| Shutdown freed VRAM ratio | `1.0000` | **`PASS`** (`>= 0.95`) |
| `ModelResidencyManager` LRU eviction | Evicted `whisper_turbo` while protecting pinned core models | **`PASS`** |
| Locked selective policy | `vms-runtime-v1-dev60-locked`, `enabled=true`, `thr=0.7755` | **`PASS`** |

---

## 3. Verified Artifact SHA-256 Manifest (`runs/v3_colab_results/`)

| Artifact | SHA-256 |
|---|---|
| `artifact_manifest.json` | `11b628a10f9599aa41dc5d8f5de3c57f45665b8417191028d85564603ead9e97` |
| `colab_smoke.json` | `169616b89425228e5127affce25925f65ce622d74f0e16325db23b88cd9bf2c8` |
| `v3_audio_benchmark.json` | `ca62ff38945e5179cf9883fba092d33415ca77d7691d8f0413b5603a6efe601c` |
| `v3_image_ablation.json` | `bd23f4e43a8fcbfe014153a2baa124d64dab085500081b8b73e99b1fb8ab630f` |
| `v3_qa_baseline_preds.jsonl` | `aebb29d0575de8e52c8e95caedb6f1f8d6e2d4235345a2b9041786f8eec6cb5e` |
| `v3_qa_candidate_preds.jsonl` | `37e69c44b1bfdcb1f8d1abd2364fcba3c6789d255a5f1f58f0401922bb52ace7` |
| `v3_qa_rag_ablation.json` | `c2f9944ef00e8d22084bce40fd00328d44c4176b985b82505281088a727ca068` |
| `v3_single_t4_verification.json` | `89572d2a6fb01a7f958336eaa855db85a69830c3e5f4394949dfd05b53b394d4` |
| `v3_video_ablation.json` | `b1b4468f138b1349f6757088568776937f7add3090fd064082f55a10e97dd637` |
