# VietMedia Search

Vietnamese multimodal retrieval (text-to-image, text-to-video) and grounded infographic QA built with open-weight local models.

- Technical spec: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md)
- Engineering rules: [AGENTS.md](AGENTS.md)
- Release lock: [configs/releases/release_lock.json](configs/releases/release_lock.json) (`vms-v2.0-g3-locked-exp-a-4800`)

## Status

| Stage | Scope | Status | Summary |
|---|---|---|---|
| **G0** | Data audit | **PASS** | 3 datasets audited; 0 decode errors, 0 cross-split leakage after removing 49 duplicate entries (46 exact SHA-256) from OpenViIC train/dev. Official test untouched. |
| **G1** | Model smoke | **PASS** | Verified SigLIP2 (dim `1152`) and `Qwen/Qwen3-VL-8B-Instruct` 4-bit NF4 FP16 `sdpa` on NVIDIA T4 (peak VRAM `3244.9 MB`). |
| **G2** | Retrieval baselines | **PASS** | OpenViIC dev (`2,006` images / `9,976` queries), MSVD-Vi dev (`188` clips / `940` queries). |
| **G3** | Ablations, QLoRA & diagnostics | **LOCKED** | Locked SigLIP2 preprocessing, `Qwen3-VL-8B-Instruct` QA with **Experiment A adapter (`4,800` total type-stratified exposure) + dynamic `1.2M` px inference + Option C wrapper**. Statistically significant `+0.0417` ANLS gain over E1 on independent `val_300`. |
| **G4** | Frozen test benchmark | Pending | Held until requested. |
| **G5–G6** | Docker / API / UI | Pending | Not started. |

## Models & Datasets

Upstream model revisions are pinned in [configs/models.json](configs/models.json) and [configs/releases/release_lock.json](configs/releases/release_lock.json).

- **Retrieval:** `google/siglip2-so400m-patch14-384` (`e8e487298228002f3d8a82e0cd5c8ea9c567f57f`) — `padding="max_length"`, `max_length=64`, `lowercase=True`, `float16`, `batch_size=32`, `embedding_dim=1152`, video `4` uniform frames + `mean` pooling, `cosine_exact`.
- **Multimodal QA:** `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`) — HF Transformers, BitsAndBytes 4-bit NF4, double quant, `float16` compute, `sdpa`, frozen vision encoder, language-only LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `batch_size=1`, `max_new_tokens=256`, `temperature=0.0`).
- **Locked inference preprocessing:** dynamic resolution with shared `1.2M` total pixel budget (`per_image_min=200,704`, `per_image_max=1,003,520`, snapped to `28px` patch grid) and `response_strategy="option_c_direct_wrapper"`.
- **Locked LoRA adapter (`ExpA_final`) SHA-256:** `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834` (rollback `E1`: `3543de5197f5c82b79d4e75a582340185dfe3c33061e2884894f8dbaa404064a`).
- **Datasets (3 approved):**
  1. `UIT-OpenViIC` — Vietnamese image retrieval.
  2. `MSVD-Vi` (`NTQAI/MSVD-Video-Captioning-Vi`, rev `aebe0f58168ce426ead23bb41c87dee3e6e1dd37`) — clip retrieval; clips contain no audio streams.
  3. `ViInfographicVQA` (`duytranus/ViInfographicVQA`, rev `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2`) — Vietnamese infographic QA (`18,399` official train QA, `17,869` eligible, independent `val_300` image-group isolated from E1/E2/train/`dev_60`/test).

## Measured Results

### Retrieval ablation

Switching SigLIP2 text encoding from dynamic padding to its training contract (`padding="max_length", max_length=64, lowercase=True`) substantially improved Vietnamese retrieval and outperformed fusion with `siglip-so400m`.

| Dataset | Variant | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| `openviic_dev` | `pad_dynamic_orig` | `0.0472` | `0.0999` | `0.1305` | `0.0780` | `0.0842` |
| `openviic_dev` | **`pad_max64_lower`** | **`0.3790`** | **`0.6049`** | **`0.6944`** | **`0.4867`** | **`0.5289`** |
| `msvd_vi_dev` | `pad_dynamic_orig` | `0.0511` | `0.1202` | `0.1660` | `0.0987` | `0.1013` |
| `msvd_vi_dev` | **`pad_max64_lower`** | **`0.5149`** | **`0.7553`** | **`0.8330`** | **`0.6232`** | **`0.6681`** |

### QA: Independent `val_300` learning curve (dynamic `1.2M` px + Option C)

`val_300` (`150` single + `150` multi, `476` unique images) has **zero image-group overlap** with E1/E2 training, Experiment A training, `dev_60`, and official test.

| Checkpoint | Total QA exposure | Overall ANLS | Paper ANLS | Token-F1 | EM | Single (`150`) | Multi (`150`) | Avg / P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_baseline_val300` | `1,600` | `0.6668` | `0.6614` | `0.6952` | `0.5100` | `0.7261` | `0.6075` | `4940.9` / `4336.3` / `8431.0` |
| `ExpA_step1600_val300` | `3,200` | `0.6862` | `0.6811` | `0.7066` | `0.5233` | `0.7401` | `0.6324` | `4861.6` / `4328.8` / `8194.6` |
| **`ExpA_final_val300`** | **`4,800`** | **`0.7084`** | **`0.7005`** | **`0.7163`** | **`0.5333`** | **`0.7510`** | **`0.6658`** | **`4773.0` / `4287.0` / `7685.6`** |

**Paired bootstrap (`val_300`, 2,000 resamples, seed `42`):**
- `ExpA_final` vs `E1_baseline`: **`+0.0417` ANLS**, `95% CI [+0.0168, +0.0690]`, `W/L/T = 34/11/255`.
- `ExpA_final` vs `ExpA_step1600`: **`+0.0222` ANLS**, `95% CI [+0.0051, +0.0405]`, `W/L/T = 16/5/279`.

**Per official `answer_source` (`val_300`, ANLS):**

| Split \| `answer_source` | `n` | `E1` | `step1600` | **`ExpA_final`** | Delta |
|---|---:|---:|---:|---:|---:|
| `single \| multi-span` | 38 | `0.5408` | `0.6195` | **`0.6352`** | **`+0.0944`** |
| `multi \| Multi-Image Spans` | 70 | `0.5960` | `0.6395` | **`0.6649`** | **`+0.0689`** |
| `multi \| Non-Span` | 45 | `0.6242` | `0.6297` | **`0.6750`** | **`+0.0508`** |
| `multi \| Cross-Image Synthesis` | 35 | `0.6091` | `0.6214` | **`0.6559`** | **`+0.0468`** |
| `single \| question-span` | 37 | `0.8288` | `0.8378` | **`0.8526`** | `+0.0238` |
| `single \| non-extractive` | 37 | `0.6892` | `0.6757` | `0.6892` | `+0.0000` |
| `single \| image-span` | 38 | `0.8471` | `0.8283` | `0.8283` | `-0.0188` |

### QA: Historical regression on `dev_60`

| Config | Overall ANLS | Paper ANLS | Token-F1 | EM | Single | Multi | Avg latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base direct VQA | `0.3330` | `0.3109` | `0.4645` | `0.2333` | `0.5267` | `0.1393` | `6097.0` |
| `E1_dyn_1.2M` | `0.6595` | `0.6610` | `0.6882` | `0.5167` | `0.6863` | `0.6327` | `3836.8` |
| **`ExpA_final_dev60`** | **`0.6785`** | **`0.6873`** | **`0.7224`** | `0.5167` | **`0.6939`** | **`0.6631`** | `4509.6` |

Earlier ablations confirmed:
- **Inference-time dynamic resolution (`1.2M` px)** drove the gain in the 2×2 matrix (`E1_dyn_1.2M` `0.6595` vs `E1_fixed_768` `0.5971` and `E2_dyn_1.2M` `0.6255`).
- **OCR-enhanced inference (`D3`)** dropped ANLS (`0.6255 → 0.6010`) and increased latency by `+55%` (excluding OCR extraction time), so OCR was not forced into the default QA pipeline.
- **Option C (`wrap_direct_answer_as_grounded_response`)** keeps `100.0%` schema and citation-reference validity while reporting `semantic_claim_support_status="unannotated_not_evaluated"`.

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
  eval/                 # Retrieval metrics (R@K, MRR, mAP, nDCG@10) and QA metrics (VietMedia/Paper ANLS, F1, EM)
scripts/data/           # Data audit, QLoRA corpus & metadata-complete Experiment A preparation
configs/                # stages.json, datasets.plan.json, models.json, finetune_config.json, releases/release_lock.json
tests/                  # 57 unit & regression tests
docs/                   # Technical specification and operational docs
```

## Known Limitations

- **Coverage still 26.9% of eligible train:** Experiment A reached `4,800 / 17,869` unique QA with a still-rising learning curve (`0.6668 → 0.6862 → 0.7084`); further resumable sessions can push higher if desired.
- **Answer-level SFT only:** `ViInfographicVQA` provides question-answer pairs without claim-level evidence spans, so `semantic_claim_support_status` is reported as `unannotated_not_evaluated`.
- **No audio in MSVD-Vi:** clips lack audio streams; Vietnamese ASR is implemented and tested structurally, not benchmarked for WER.
- **Frozen test pending:** G4 frozen evaluation and G5 Docker deployment have not started.

## Local Verification

```powershell
ruff check src scripts kaggle tests --select F401,F841,F811,F821
python -m unittest discover -s tests -v
```

Secrets, `.env`, `runs/`, `data/`, and model weights are excluded from Git.
