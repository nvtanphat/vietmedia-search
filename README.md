# VietMedia Search

Vietnamese multimodal retrieval (text-to-image, text-to-video) and grounded infographic QA built with open-weight local models.

- Technical spec: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md)
- Engineering rules: [AGENTS.md](AGENTS.md)
- Release lock: [configs/releases/release_lock.json](configs/releases/release_lock.json) (`vms-v1.7-g3-final-e1-dynres`)

## Status

| Stage | Scope | Status | Summary |
|---|---|---|---|
| **G0** | Data audit | **PASS** | 3 datasets audited; 0 decode errors, 0 cross-split leakage after removing 49 duplicate entries (46 exact SHA-256) from OpenViIC train/dev. Official test untouched. |
| **G1** | Model smoke | **PASS** | Verified SigLIP2 (dim `1152`) and `Qwen/Qwen3-VL-8B-Instruct` 4-bit NF4 FP16 `sdpa` on NVIDIA T4 (peak VRAM `3244.9 MB`). |
| **G2** | Retrieval baselines | **PASS** | OpenViIC dev (`2,006` images / `9,976` queries), MSVD-Vi dev (`188` clips / `940` queries). |
| **G3** | Ablations, QLoRA & diagnostics | **LOCKED** | Locked SigLIP2 preprocessing, `Qwen3-VL-8B-Instruct` QA, **E1 adapter + dynamic `1.2M` px inference + Option C wrapper**, exact training-serving parity, and `ffprobe`/PTS video extraction. E3 OCR-enhanced SFT rejected on measured evidence. |
| **G4** | Frozen test benchmark | Pending | Held until requested. |
| **G5–G6** | Docker / API / UI | Pending | Not started. |

## Models & Datasets

Upstream model revisions are pinned in [configs/models.json](configs/models.json) and [configs/releases/release_lock.json](configs/releases/release_lock.json).

- **Retrieval:** `google/siglip2-so400m-patch14-384` (`e8e487298228002f3d8a82e0cd5c8ea9c567f57f`) — `padding="max_length"`, `max_length=64`, `lowercase=True`, `float16`, `batch_size=32`, `embedding_dim=1152`, video `4` uniform frames + `mean` pooling, `cosine_exact`.
- **Multimodal QA:** `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`) — HF Transformers, BitsAndBytes 4-bit NF4, double quant, `float16` compute, `sdpa`, frozen vision encoder, language-only LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `batch_size=1`, `max_new_tokens=256`, `temperature=0.0`).
- **Locked inference preprocessing:** dynamic resolution with shared `1.2M` total pixel budget (`per_image_min=200,704`, `per_image_max=1,003,520`, snapped to `28px` patch grid) and `response_strategy="option_c_direct_wrapper"`.
- **Locked LoRA adapter (E1) SHA-256:** `3543de5197f5c82b79d4e75a582340185dfe3c33061e2884894f8dbaa404064a`.
- **Datasets (3 approved):**
  1. `UIT-OpenViIC` — Vietnamese image retrieval.
  2. `MSVD-Vi` (`NTQAI/MSVD-Video-Captioning-Vi`, rev `aebe0f58168ce426ead23bb41c87dee3e6e1dd37`) — clip retrieval; clips contain no audio streams.
  3. `ViInfographicVQA` (`duytranus/ViInfographicVQA`, rev `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2`) — Vietnamese infographic QA (`17,869` eligible train, `1,600` pilot, `60` dev, `0` train/dev/test image overlap; `dataset_hash: ee39aede581dd45933cf1584ad8e3644628195261e8833572ebd1842d4baf046`).

## Measured Dev Results

### Retrieval ablation

Switching SigLIP2 text encoding from dynamic padding to its training contract (`padding="max_length", max_length=64, lowercase=True`) substantially improved Vietnamese retrieval and outperformed fusion with `siglip-so400m`.

| Dataset | Variant | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| `openviic_dev` | `pad_dynamic_orig` | `0.0472` | `0.0999` | `0.1305` | `0.0780` | `0.0842` |
| `openviic_dev` | **`pad_max64_lower`** | **`0.3790`** | **`0.6049`** | **`0.6944`** | **`0.4867`** | **`0.5289`** |
| `msvd_vi_dev` | `pad_dynamic_orig` | `0.0511` | `0.1202` | `0.1660` | `0.0987` | `0.1013` |
| `msvd_vi_dev` | **`pad_max64_lower`** | **`0.5149`** | **`0.7553`** | **`0.8330`** | **`0.6232`** | **`0.6681`** |

### QA 2×2 dynamic-resolution isolation & OCR diagnostic (`dev_60`)

Executed through the canonical production `QAConfig` + `Qwen3VLAdapter` (`Option C`, `100.0%` schema and citation-reference validity). Production parity check reproduced E2's prior run exactly (`ANLS=0.6255`, `Token-F1=0.6610`, `EM=0.4833`, `0.0000` delta).

| Config | Overall ANLS | Token-F1 | EM | Single ANLS | Multi ANLS | Avg / P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Base direct VQA | `0.3330` | `0.4645` | `0.2333` | `0.5267` | `0.1393` | `6097.0` / — / — |
| `E1_fixed_768` (train `768`, infer `768`) | `0.5971` | `0.6329` | `0.4167` | `0.6537` | `0.5405` | `3606.0` / `2795.0` / `6907.5` |
| `E2_fixed_768` (train `1.2M`, infer `768`) | `0.5833` | `0.6385` | `0.4333` | `0.6600` | `0.5066` | `2902.4` / `2574.8` / `6177.3` |
| `E2_dyn_1.2M` (train `1.2M`, infer `1.2M`) | `0.6255` | `0.6610` | `0.4833` | `0.6439` | `0.6071` | `3669.5` / `3453.5` / `5589.1` |
| **`E1_dyn_1.2M` (train `768`, infer `1.2M`)** | **`0.6595`** | **`0.6882`** | **`0.5167`** | **`0.6863`** | **`0.6327`** | **`3836.8` / `3551.2` / `6182.1`** |
| `D2_E2_ocr_only` (EasyOCR, no image) | `0.5444` | `0.5555` | `0.3833` | `0.5503` | `0.5384` | `2688.5` / `2536.1` / `5771.7` |
| `D3_E2_dyn_plus_ocr` (`1.2M` + EasyOCR) | `0.6010` | `0.6956` | `0.5000` | `0.6505` | `0.5514` | `5683.2` / `5690.3` / `9459.6` |

**Key findings (paired bootstrap, 2,000 resamples, seed `42`):**
- **Inference-time resolution dominates:** `E1_dyn_1.2M` vs `E1_fixed_768`: **`+0.0624` ANLS** (`95% CI [-0.0200, +0.1506]`, `W/L/T=14/5/41`, `numerical=+0.0825`).
- **E1 beats E2 at matched `1.2M` inference:** `E1_dyn_1.2M` vs `E2_dyn_1.2M`: **`+0.0339` ANLS** (`95% CI [-0.0039, +0.0833]`, `W/L/T=3/2/55`, `non-numerical=+0.0794`) while saving `1.32` training GPU-hours (`2.51h` vs `3.83h`).
- **E3 OCR-enhanced SFT rejected:** `D3_E2_dyn_plus_ocr` vs `E2_dyn_1.2M`: **`-0.0246` ANLS** (`95% CI [-0.1017, +0.0517]`, `W/L/T=6/7/47`, multi `0.6071 → 0.5514`), latency `+55%` (`3669.5 → 5683.2 ms`) plus `321.44s` OCR extraction on 113 images.
- **Peak GPU VRAM (`2× Tesla T4`):** `cuda:0` `8434.0 MB` alloc / `13202.0 MB` res; `cuda:1` `8927.8 MB` alloc / `13512.0 MB` res.

**Grounding note:** Option C (`wrap_direct_answer_as_grounded_response`) separates direct answer generation from structured response assembly to avoid the raw JSON regression (`21/22` plain-text answer-only outputs from answer-level SFT), preserving `60/60` schema and citation-reference validity while honestly reporting `semantic_claim_support_status="unannotated_not_evaluated"`.

### Video perception

Uses `ffprobe` and decoded `cv2.CAP_PROP_POS_MSEC` timestamps on 20 MSVD-Vi dev clips (all 20 clips reported `asr_status: "no_audio_stream"`). Functional check only; no temporal/ASR accuracy is claimed without ground-truth labels.

## Architecture

```text
src/vietmedia/          # Shared AI core
  configuration/        # Typed configs (RetrievalConfig, QAConfig, LoRAAdapterSpec, ReleaseLock)
  retrieval/            # SigLIP2 encoder, Vietnamese normalization, PTS video sampling, BM25, RRF, routing
  perception/           # ffprobe metadata/audio detection, shot boundaries, adaptive keyframes, OCR/ASR adapters
  grounding/            # EvidenceItem, QAClaim, GroundingAudit, claim/citation validation
  qa/                   # Preprocessing, QA contracts, Option C wrapper, Qwen3-VL adapter, QA-S/C0/C1 pipelines
  training/             # Multimodal SFT collation, QLoRA trainer, resumable checkpoints
  eval/                 # Retrieval metrics (R@K, MRR, mAP, nDCG@10) and QA metrics (ANLS, F1, EM)
scripts/data/           # Data audit and QLoRA corpus preparation
configs/                # stages.json, datasets.plan.json, models.json, finetune_config.json, releases/release_lock.json
tests/                  # 55 unit & regression tests
docs/                   # Technical specification and operational docs
```

## Known Limitations

- **Small dev sample (`n=60`):** paired 95% bootstrap CIs include zero; final ranking should be confirmed on frozen test (`G4`).
- **Answer-level SFT only:** `ViInfographicVQA` provides question-answer pairs without claim-level evidence spans, so `semantic_claim_support_status` is reported as `unannotated_not_evaluated`.
- **No audio in MSVD-Vi:** clips lack audio streams; Vietnamese ASR is implemented and tested structurally, not benchmarked for WER.
- **Frozen test pending:** G4 frozen evaluation and G5 Docker deployment have not started.

## Local Verification

```powershell
ruff check src scripts kaggle tests --select F401,F841,F811,F821
python -m unittest discover -s tests -v
```

Secrets, `.env`, `runs/`, `data/`, and model weights are excluded from Git.
