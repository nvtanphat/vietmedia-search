# VietMedia Search

Vietnamese multimodal retrieval (text-to-image, text-to-video) and grounded infographic QA built with open-weight local models.

- Technical spec: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md)
- Engineering rules: [AGENTS.md](AGENTS.md)
- Release lock: [configs/releases/release_lock.json](configs/releases/release_lock.json) (`vms-v2.0-g3-locked-exp-a-4800`)

## Status

| Stage | Scope | Status | Summary |
|---|---|---|---|
| **G0** | Data audit | **PASS** | 3 datasets audited; 0 decode errors, 0 cross-split leakage after removing 49 duplicate entries (46 exact SHA-256) from OpenViIC train/dev. Official test untouched. |
| **G1** | Model smoke | **PASS** | Verified SigLIP2 (`1.136B` total: `428M` vision / `708M` text, dim `1152`) and `Qwen/Qwen3-VL-8B-Instruct` 4-bit NF4 FP16 `sdpa` on NVIDIA T4. |
| **G2** | Retrieval baselines | **PASS** | OpenViIC dev (`2,006` images / `9,976` queries), MSVD-Vi dev (`188` clips / `940` queries). |
| **G3** | Ablations, QLoRA & Retrieval FT | **PASS / LOCKED** | Locked QA (`ExpA_final`, `val_300` ANLS `0.7084`, `+0.0417` vs E1, bit-for-bit cross-session exact resume verified on `2× Tesla T4`), retrieval `4f mean` ablation verified, and MSVD-Vi `R2_dual_lora` pilot (`+0.0709` R@1, `0.5132 → 0.5841`). |
| **G4** | Frozen test benchmark | Pending | Held until requested. |
| **G5–G6** | Docker / API / UI | Pending | Not started. |

## Models & Datasets

Upstream model revisions are pinned in [configs/models.json](configs/models.json) and [configs/releases/release_lock.json](configs/releases/release_lock.json).

- **Retrieval:** `google/siglip2-so400m-patch14-384` (`e8e487298228002f3d8a82e0cd5c8ea9c567f57f`) — `padding="max_length"`, `max_length=64`, `lowercase=True`, `float16`, `batch_size=32`, `embedding_dim=1152`, video `4` uniform frames + `mean` pooling, `cosine_exact`.
- **Multimodal QA:** `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`) — HF Transformers, BitsAndBytes 4-bit NF4, double quant, `float16` compute, `sdpa`, frozen vision encoder, language-only LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `batch_size=1`, `max_new_tokens=256`, `temperature=0.0`).
- **Locked QA inference preprocessing:** dynamic resolution with shared `1.2M` total pixel budget (`per_image_min=200,704`, `per_image_max=1,003,520`, snapped to `28px` patch grid) and `response_strategy="option_c_direct_wrapper"`.
- **Locked LoRA adapter (`ExpA_final`) SHA-256:** `a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834` (rollback `E1`: `3543de5197f5c82b79d4e75a582340185dfe3c33061e2884894f8dbaa404064a`).
- **Datasets (3 approved):**
  1. `UIT-OpenViIC` — Vietnamese image retrieval (`9,044` train / `2,006` dev / `2,001` test images).
  2. `MSVD-Vi` (`NTQAI/MSVD-Video-Captioning-Vi`, rev `aebe0f58168ce426ead23bb41c87dee3e6e1dd37`) — clip retrieval (`1,200` clips, `858` unique URLs, `39,268` captions; no audio streams).
  3. `ViInfographicVQA` (`duytranus/ViInfographicVQA`, rev `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2`) — Vietnamese infographic QA (`18,399` official train, `16,119` eligible after excluding `dev_60`/`val_300`/test image groups, `4,800` exposed so far, `11,319` unseen remaining).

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

### 3. MSVD-Vi LoRA pilot (`834` train clips, `60` steps, `189` dev clips / `945` queries)

| Config | Trainable params | Peak VRAM | **R@1** | **R@5** | **R@10** | **MRR** | **nDCG@10** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R0_pretrained` | `0` | — | `0.5132` | `0.7545` | `0.8328` | `0.6221` | `0.6672` |
| `R1_text_lora` (`lr=3e-5`) | `3.98M` | `8,305.7 MB` | `0.5661` | **`0.8127`** | `0.8751` | `0.6756` | `0.7200` |
| **`R2_dual_lora` (`lr=1.5e-5`)** | **`8.00M`** | **`8,664.3 MB`** | **`0.5841`** | `0.8095` | **`0.8815`** | **`0.6858`** | **`0.7291`** |

Retrieval training smoke verified FP32 multi-positive sigmoid loss (`4.22372`), SIGROT unbalanced OT (`0.40245`, `transport_mass=0.43738`), `TemporalAttentionPool` (`grad_norm=1.973327`), `nonfinite_grads=0`, peak VRAM `8,760.5 MB`.

### 4. QA: Independent `val_300` learning curve (`1.2M` dynamic res + Option C)

`val_300` (`150` single + `150` multi, `476` unique images) has **zero image-group overlap** with E1/E2 training, Experiment A training, `dev_60`, and official test.

| Checkpoint | Total QA exposure | Overall ANLS | Paper ANLS | Token-F1 | EM | Single (`150`) | Multi (`150`) | Avg / P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E1_baseline_val300` | `1,600` | `0.6668` | `0.6614` | `0.6952` | `0.5100` | `0.7261` | `0.6075` | `4940.9` / `4336.3` / `8431.0` |
| `ExpA_step1600_val300` | `3,200` | `0.6862` | `0.6811` | `0.7066` | `0.5233` | `0.7401` | `0.6324` | `4861.6` / `4328.8` / `8194.6` |
| **`ExpA_final_val300`** | **`4,800`** | **`0.7084`** | **`0.7005`** | **`0.7163`** | **`0.5333`** | **`0.7510`** | **`0.6658`** | **`4773.0` / `4287.0` / `7685.6`** |

**Paired bootstrap (`val_300`, 2,000 resamples, seed `42`):**
- `ExpA_final` vs `E1_baseline`: **`+0.0417` ANLS**, `95% CI [+0.0168, +0.0690]`, `W/L/T = 34/11/255`.
- `ExpA_final` vs `ExpA_step1600`: **`+0.0222` ANLS**, `95% CI [+0.0051, +0.0405]`, `W/L/T = 16/5/279`.

**Cross-session exact resume parity (`2× Tesla T4`, v2 atomic checkpoints):**
- Verified identical `dataset_hash`, `config_hash`, `ordered_qid_sha256`, `opt_steps=6`, `data_cursor=12`, `exposure_count=12`, and **`max_abs_loss_diff = 0.000000`** across all 8 resumed samples (`cuda:0 = 5,438.5 MB`, `cuda:1 = 7,312.6 MB`).

### 5. Historical QA regression (`dev_60`)

| Config | Overall ANLS | Paper ANLS | Token-F1 | EM | Single | Multi | Avg latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base direct VQA | `0.3330` | `0.3109` | `0.4645` | `0.2333` | `0.5267` | `0.1393` | `6097.0` |
| `E1_dyn_1.2M` | `0.6595` | `0.6610` | `0.6882` | `0.5167` | `0.6863` | `0.6327` | `3836.8` |
| **`ExpA_final_dev60`** | **`0.6785`** | **`0.6873`** | **`0.7224`** | `0.5167` | **`0.6939`** | **`0.6631`** | `4509.6` |

## Architecture

```text
src/vietmedia/          # Shared AI core
  configuration/        # Typed configs (RetrievalConfig, QAConfig, LoRAAdapterSpec, ReleaseLock)
  retrieval/            # SigLIP2 encoder, Vietnamese normalization, PTS video sampling, BM25, RRF, losses, temporal pool
  perception/           # ffprobe metadata/audio detection, shot boundaries, adaptive keyframes, OCR/ASR adapters
  grounding/            # EvidenceItem, QAClaim, GroundingAudit, claim/citation validation
  qa/                   # Preprocessing, QA contracts, Option C wrapper, Qwen3-VL adapter, QA-S/C0/C1 pipelines
  training/             # Unified training engine, atomic v2 checkpoint transactions, multimodal SFT collation
  eval/                 # Retrieval metrics (R@K, MRR, mAP, nDCG@10) and QA metrics (VietMedia/Paper ANLS, F1, EM)
scripts/data/           # Data audit and canonical ordered corpus manifest builder
configs/                # stages.json, datasets.plan.json, models.json, finetune_config.json, releases/release_lock.json
tests/                  # 71 unit & real PyTorch integration tests
docs/                   # Technical specification and operational docs
```

## Known Limitations

- **QA corpus coverage:** `ExpA_final` trained on `4,800 / 16,119` eligible QA (`11,319` unseen remaining in `unseen_remaining.jsonl`); exact resume infrastructure is verified on T4 for future continuation.
- **Answer-level SFT only:** `ViInfographicVQA` provides question-answer pairs without claim-level evidence spans, so `semantic_claim_support_status` is reported as `unannotated_not_evaluated`.
- **No audio in MSVD-Vi:** clips lack audio streams; Vietnamese ASR is implemented and tested structurally, not benchmarked for WER.
- **Frozen test pending:** G4 frozen evaluation and G5 Docker deployment have not started.

## Local Verification

```powershell
ruff check src scripts kaggle tests --select F401,F841,F811,F821
python -m unittest discover -s tests -v
```

Secrets, `.env`, `runs/`, `data/`, and model weights are excluded from Git.
