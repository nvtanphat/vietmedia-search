# VietMedia Search

Vietnamese multimodal retrieval (text-to-image, text-to-video) and grounded infographic QA built with open-weight local models.

- Technical spec: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md)
- Engineering rules: [AGENTS.md](AGENTS.md)
- Release lock: [configs/releases/release_lock.json](configs/releases/release_lock.json) (`vms-v1.6-g3-locked-qlora-e2-dynres`)

## Status

| Stage | Scope | Status | Summary |
|---|---|---|---|
| **G0** | Data audit | **PASS** | 3 datasets audited; 0 decode errors, 0 cross-split leakage after removing 49 duplicate entries (46 exact SHA-256) from OpenViIC train/dev. Official test untouched. |
| **G1** | Model smoke | **PASS** | Verified SigLIP2 (dim `1152`) and `Qwen/Qwen3-VL-8B-Instruct` 4-bit NF4 FP16 `sdpa` on NVIDIA T4 (peak VRAM `3244.9 MB`). |
| **G2** | Retrieval baselines | **PASS** | OpenViIC dev (`2,006` images / `9,976` queries), MSVD-Vi dev (`188` clips / `940` queries). |
| **G3** | Ablations & QLoRA | **LOCKED** | Locked SigLIP2 preprocessing, `Qwen3-VL-8B-Instruct` QA (selected over `Qwen3.5-4B` in E0), Dynamic Resolution QLoRA E2 (`1,600` samples, `1.2M` pixel budget), Option C grounding wrapper, and `ffprobe`-based video metadata/timestamp extraction. |
| **G4** | Frozen test benchmark | Pending | Held until G3 promotion is reviewed. |
| **G5–G6** | Docker / API / UI | Pending | Not started. |

## Models & Datasets

Upstream model revisions are pinned in [configs/models.json](configs/models.json) and [configs/releases/release_lock.json](configs/releases/release_lock.json).

- **Retrieval:** `google/siglip2-so400m-patch14-384` (`e8e487298228002f3d8a82e0cd5c8ea9c567f57f`) — `padding="max_length"`, `max_length=64`, `lowercase=True`, `float16`, `batch_size=32`, `embedding_dim=1152`, video `4` uniform frames + `mean` pooling, `cosine_exact`.
- **Multimodal QA:** `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`) — HF Transformers, BitsAndBytes 4-bit NF4, double quant, `float16` compute, `sdpa`, frozen vision encoder, language-only LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `batch_size=1`, `max_new_tokens=256`, `temperature=0.0`).
- **Dynamic resolution policy:** shared `1.2M` total pixel budget (`per_image_min=200,704`, `per_image_max=1,003,520`, snapped to `28px` patch grid).
- **Locked LoRA adapter (E2) SHA-256:** `3211f2ffe8c4bc081662f7fd241ad93ae6811ded724c887c05518d482bb23d0e`.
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

### QA: Base vs E1 (fixed 768) vs E2 (dynamic 1.2M) on `dev_60`

Both E1 and E2 trained on the identical `1,600` balanced `answer_level_vi_qa` samples (`800` single, `800` multi), `100` optimizer steps (`grad_accum=16`), `2× Tesla T4`, `vision_trainable_params=0`, seed `42`.

| Config | Overall ANLS | Token-F1 | EM | Single ANLS | Multi ANLS | Schema valid | Avg latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base direct VQA (`E1`) | `0.3330` | `0.4645` | `0.2333` | `0.5267` | `0.1393` | `100.0%` | `6097.0` |
| Base grounded JSON (`E1`) | `0.1589` | `0.2708` | `0.1333` | `0.3178` | `0.0000` | `88.33%` | `19192.3` |
| E1 QLoRA direct (fixed `768px`) | `0.5774` | `0.6292` | `0.4000` | **`0.6537`** | `0.5011` | `100.0%` | **`3242.7`** |
| E1 QLoRA grounded JSON (raw) | `0.3819` | `0.4325` | `0.3000` | `0.5852` | `0.1786` | `63.33%` | `10295.3` |
| E2 QLoRA grounded JSON (raw) | `0.4209` | `0.4732` | `0.3167` | `0.5035` | `0.3384` | `65.00%` | `12284.9` |
| **E2 QLoRA direct + Option C (`1.2M` dyn)** | **`0.6255`** | **`0.6610`** | **`0.4833`** | `0.6439` | **`0.6071`** | **`100.0%`** | `4352.9` |

**E2 vs E1 efficiency & memory:**

| Metric | E1 (fixed `768px`) | E2 (dynamic `1.2M` px) |
|---|---:|---:|
| `avg_seq_len` / `max_seq_len` | `728.0` / `2189` | **`1122.3` / `1407`** |
| Peak allocated VRAM (`cuda:0` / `cuda:1`) | `8723.2` / `9277.9 MB` | **`6555.8` / `7649.5 MB`** |
| Training time (`1,600` samples) | `9052.1s` (2.51h) | `13797.3s` (3.83h) |

**Root cause of raw JSON regression:** 21/22 invalid outputs in E1 raw grounded JSON were plain short answers caused by the mismatch between answer-level SFT and JSON-wrapped prompts (1/22 truncated JSON). **Option C (`wrap_direct_answer_as_grounded_response`)** separates direct answer generation from structured response assembly, achieving `60/60` schema and citation-reference validity while keeping `semantic_claim_support_status="unannotated_not_evaluated"`.

### Video perception

Uses `ffprobe` for real `fps`, `duration_ms`, and `has_audio_stream` detection on 20 MSVD-Vi dev clips (all 20 clips reported `asr_status: "no_audio_stream"`). Functional check only; no temporal/ASR accuracy is claimed without ground-truth labels.

## Architecture

```text
src/vietmedia/          # Shared AI core
  configuration/        # Typed configs (RetrievalConfig, QAConfig, LoRAAdapterSpec, ReleaseLock)
  retrieval/            # SigLIP2 encoder, Vietnamese normalization, BM25, RRF, query routing
  perception/           # ffprobe metadata/audio detection, shot boundaries, adaptive keyframes, OCR/ASR adapters
  grounding/            # EvidenceItem, QAClaim, GroundingAudit, claim/citation validation
  qa/                   # QA contracts, Option C wrapper, Qwen3-VL adapter, QA-S/C0/C1 pipelines
  training/             # Dynamic pixel budgeting, multimodal SFT collation, QLoRA trainer, resumable checkpoints
  eval/                 # Retrieval metrics (R@K, MRR, mAP, nDCG@10) and QA metrics (ANLS, F1, EM)
scripts/data/           # Data audit and QLoRA corpus preparation
configs/                # stages.json, datasets.plan.json, models.json, finetune_config.json, releases/release_lock.json
tests/                  # 54 unit & regression tests
docs/                   # Technical specification and operational docs
```

## Known Limitations

- **Answer-level SFT only:** `ViInfographicVQA` provides question-answer pairs without claim-level evidence spans, so `semantic_claim_support_status` is reported as `unannotated_not_evaluated`.
- **No audio in MSVD-Vi:** clips lack audio streams; Vietnamese ASR is implemented and tested structurally, not benchmarked for WER.
- **OCR-enhanced SFT (E3):** OCR reading-order context builder is implemented and unit-tested, with no measured GPU training run claimed yet.
- **Frozen test pending:** G4 frozen evaluation and G5 Docker deployment have not started.

## Local Verification

```powershell
ruff check src scripts kaggle tests --select F401,F841,F811,F821
python -m unittest discover -s tests -v
```

Secrets, `.env`, `runs/`, `data/`, and model weights are excluded from Git.
