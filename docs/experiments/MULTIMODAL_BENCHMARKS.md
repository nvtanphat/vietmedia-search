# Multimodal Extension Benchmarks

Empirical evaluation of the opt-in multimodal extensions executed on a single **Google Colab Tesla T4** (`14,912.69 MB` VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`) using the canonical `offline/evaluation/multimodal/` and `src/vietmedia/` modules and the locked `2.1.0` release bundle (`ba3d0cee...`, `7a76c467...`). Zero fine-tuning was performed and no acceptance thresholds were relaxed.

Baseline `2.1.0` reference metrics are documented in [EVALUATION.md](../EVALUATION.md). Per-capability promotion decisions are summarized in [RELEASE_DECISION.md](RELEASE_DECISION.md). The follow-up V3.1 Video Retrieval & Grounded QA fixes (stratified 25-video `TACoS`, locked `MSVD-Vi 175/875`, `Q0`/`Q1` QA ablations, and audio-only/multi-frame E2E) are reported in [V3.1_OPTIMIZATION_REPORT.md](V3.1_OPTIMIZATION_REPORT.md).

## 1. Image Region & Image-to-Image Retrieval (`v3_image_ablation.json`)

Protocol: select the winning strategy strictly on `UIT-OpenViIC` `dev` (`150` images / `746` queries / `750` region vectors), then evaluate the baseline vs. winner on the frozen `test` subset (`300` images / `1,498` queries / `1,500` region vectors) with zero test tuning.

| Split | Mode | T2I R@1 | T2I R@5 | T2I R@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| `dev` (`150` / `746`) | `I0` (Global) | `0.7681` | `0.9236` | `0.9517` | `0.8398` | `0.8653` |
| `dev` (`150` / `746`) | `I1` (Region-only) | `0.7480` | `0.9303` | `0.9638` | `0.8291` | `0.8606` |
| `dev` (`150` / `746`) | **`I2` (Global + Region — dev winner)** | **`0.7748`** | **`0.9410`** | **`0.9719`** | **`0.8502`** | **`0.8790`** |
| `test` (`300` / `1,498`) | `I0` (Global baseline) | `0.5461` | `0.8017` | `0.8805` | `0.6606` | `0.7094` |
| `test` (`300` / `1,498`) | **`I2` (Global + Region)** | **`0.5648`** (`+1.87 pp`) | **`0.8164`** (`+1.47 pp`) | **`0.8979`** (`+1.74 pp`) | **`0.6759`** (`+1.53 pp`) | **`0.7257`** (`+1.62 pp`) |

- **Paired bootstrap 95% CI (`I2 - I0`, R@5):** dev `+0.0174` (`[+0.0080, +0.0282]`), frozen test **`+0.0147` (`[+0.0033, +0.0254]`)**.
- **Global I2T (`test`):** `Hit@1=0.7667`, `Hit@5=0.9533`, `Hit@10=0.9833`, `MRR=0.8461`.
- **Crop I2I retrieval (`300` queries):** `R@1=0.9633`, `R@5=0.9933`, `MRR=0.9772`, `nDCG@10=0.9810`.
- **Resources:** peak VRAM `3,454.0 MB` (`23.2%`), elapsed `324.81 s`. OCR-augmented `I3`/`I4` fusion was not part of this run.
- **Result:** **`PASS`** (subset protocol).

## 2. Video Shot Retention & Moment Retrieval (`v3_video_ablation.json`)

- **MSVD-Vi clip regression (`80` `.avi` videos / `396` queries):** `R@1=0.8005`, `R@5=0.9343`, `R@10=0.9697`, `MRR=0.8652`, `nDCG@10=0.8896`, `total_shots_retained=125`, **`zero_dropped_shots=true`**.
- **Timestamped moment retrieval (`TACoS`, `273` raw `.mp4` videos, `50` queries):**

| Mode | mIoU | R@1@IoU=0.5 | R@5@IoU=0.5 | Notes |
|---|---:|---:|---:|---|
| `V0` (4-frame global) | **`0.0759`** | `0.00` | `0.00` | Full-video span baseline |
| `V1` (Keyframe) | `0.0238` | `0.02` | **`0.10`** | Localized hits, lower mean IoU |
| `V2` (Shot) | **`0.0759`** | `0.00` | `0.00` | Static camera yields single shot |
| `V3` (Hierarchical) | `0.0238` | `0.02` | **`0.10`** | `ΔmIoU vs V0 = -0.0521`, `CI95=[-0.0835, -0.0121]` |
| `V4` (Hierarchical + OCR/ASR) | `0.0238` | `0.02` | **`0.10`** | `ocr_hits=0`, `asr_hits=0` (silent cooking clips) |
| `V5` (Temporal smoothing + NMS) | `0.0365` | `0.00` | `0.02` | `ΔmIoU vs V0 = -0.0394`, `CI95=[-0.0706, -0.0074]` |

- **Resources:** peak VRAM `2,520.0 MB` (`16.9%`), elapsed `297.35 s`.
- **Result:** Shot retention **`PASS`**; `TACoS` moment `mIoU` **`FAIL`**.

## 3. Vietnamese ASR & Acoustic Retrieval (`v3_audio_benchmark.json`)

- **Runtime notes:** `faster_whisper` (`ctranslate2`) requires `libcublas.so.12` and is incompatible with CUDA `13.0`; ASR ran via native PyTorch `transformers` FP16. Because `vinai/PhoWhisper-small` is gated (`401` without a Hugging Face token), ungated `openai/whisper-small` served as the baseline.
- **Vietnamese ASR (`google/fleurs` `vi_vn` test, `60` samples, CC-BY-4.0):**

| Model | Mean WER | Mean CER | Mean RTF | Peak VRAM |
|---|---:|---:|---:|---:|
| `openai/whisper-small` (baseline) | `0.2740` | `0.1450` | `0.1164` | `856.0 MB` |
| **`openai/whisper-large-v3-turbo`** | **`0.1534`** | **`0.0704`** | **`0.0903`** | **`1,966.0 MB`** |

- **Paired bootstrap 95% CI (`turbo - small` WER):** **`-0.1206` (`[-0.1445, -0.0978]`)**.
- **Zero-shot acoustic retrieval (`laion/clap-htsat-unfused`, `512`-d separate space, `ashraq/esc50` fold 5, `200` clips / `37` classes, `48 kHz`, peak VRAM `1,192.0 MB`):**

| Query Condition | MRR | mAP | nDCG@10 | Hit@1 | Hit@5 | Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| Raw Vietnamese (50-class authentic queries) | `0.0916` | `0.0720` | `0.0561` | `0.0541` | `0.0541` | `0.0257` |
| Offline VI → EN term mapping | **`0.4295`** | **`0.4119`** | **`0.4021`** | **`0.4054`** | **`0.4324`** | **`0.3140`** |
| English prompt (upper bound) | `0.8912` | `0.8516` | `0.8759` | `0.8378` | `0.9459` | `0.7154` |

- **Edge cases verified:** `no_audio_stream`, `silence`, `decode_error`, `missing_file` (`decode_error`), `audio_not_indexed` (`audio_indexing_pipeline_not_enabled`).
- **Result:** **`PASS`** (with documented VI → EN mapping requirement for CLAP).

## 4. End-to-End Visual QA Pixel-Budget & Citation Ablation (`v3_qa_rag_ablation.json`)

Paired end-to-end `Qwen3-VL-8B-Instruct` `FullCorpus_final` (`7a76c467...`, `adapter_active=true`) inference on `dev_60.jsonl` (`30` single + `30` multi).

| Variant | ANLS | Paper ANLS | Token-F1 | EM | Single | Multi | Ref Valid | Avg Cites | P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (uniform pixel budget)** | **`0.6920`** | **`0.6986`** | **`0.7241`** | **`0.5500`** | `0.7243` | **`0.6597`** | `1.00` | `1.88` | `2,956.6 / 4,831.0` |
| Candidate (rank-decay weights without OCR + selective cites) | `0.6418` | `0.6500` | `0.6935` | `0.5167` | `0.7243` | `0.5594` | `1.00` | `1.00` | `2,939.9 / 5,077.2` |

- **Paired bootstrap 95% CI (`candidate - baseline` ANLS):** **`-0.0502` (`[-0.1057, -0.0092]`)** — statistically significant regression caused by rank-decay weights starving secondary images in multi-image questions when OCR overlap is absent (`multi_ANLS -10.03 pp`).
- **Resources:** peak VRAM `7,110.0 MB` (`47.7%`), elapsed `474.77 s`.
- **Result:** **`FAIL`** (`semantic_claim_support_status=unannotated_not_evaluated`).

## 5. Single-T4 Serving & Residency (`v3_single_t4_verification.json`)

| Check | Measured Result | Threshold | Status |
|---|---|---|---|
| Warm `SigLIP-2` text encode `P50 / P95` | `51.11 ms / 60.96 ms` | `<= 500 ms` | **`PASS`** |
| `SigLIP-2` peak reserved VRAM ratio | `0.1548` (`2,308 / 14,912.69 MB`) | `<= 0.90` | **`PASS`** |
| Real GPU OOM recovery | `oom_recovered=true` | Required | **`PASS`** |
| Shutdown freed VRAM ratio | `1.0000` | `>= 0.95` | **`PASS`** |
| `ModelResidencyManager` LRU eviction | Evicted `whisper_turbo` while protecting pinned models | Required | **`PASS`** |
| Locked selective policy check | `vms-runtime-v1-dev60-locked`, `enabled=true`, `thr=0.7755` | Valid | **`PASS`** |

## 6. Artifact SHA-256 Manifest

Local archive path (git-ignored): `runs/v3_colab_results/`. Every file matched `bundle_sha256_manifest.json` bit-for-bit after download.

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
