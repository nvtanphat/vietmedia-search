# Release Decision (`2.1.0` Baseline & Multimodal Extensions)

**Overall Decision:** **`PARTIAL_PASS / HOLD_DEFAULT_2.1.0`**

Production default remains **locked release `2.1.0` (`vms-v2.1-g4-locked-fullcorpus-16119`)**:
- Retrieval: `SigLIP-2 R2_dual_lora (E0)` (`ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`) + `r1_ocr_bm25` (`fixed_k3`).
- Visual QA: `Qwen3-VL-8B-Instruct FullCorpus_final` (`7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8`), rollback `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`).
- Immutable baseline configs untouched: `configs/releases/release_lock.json`, `configs/releases/runtime_policy.json`, `configs/evaluation_protocol.json`.

---

## 1. Per-Capability Promotion Table (Colab Tesla T4 Evidence)

All four multimodal suites were executed on Google Colab Tesla T4 (`14,912.69 MB`, PyTorch `2.14.1+cu130`, SHA-256 verified in [MULTIMODAL_BENCHMARKS.md](MULTIMODAL_BENCHMARKS.md)):

| Capability / Gate | Empirical Result | Gate Status | Decision |
|---|---|---|---|
| **V3-2 Image Region (`I2`) & I2I** | Frozen test `R@5: 0.8017 -> 0.8164` (`+1.47 pp`, `CI95=[+0.33, +2.54] pp`), `R@1: 0.5461 -> 0.5648`, Crop I2I `R@1=0.9633` | **`PASS`** | **Approved as opt-in candidate (`region_tiling_enabled`)** |
| **V3-3 Video Shot Hierarchy & Moments** | MSVD-Vi `zero_dropped_shots=true` (`R@1=0.8005`); TACoS `V3` `mIoU=0.0238` vs `V0=0.0759` (`Δ=-0.0521`, `CI95=[-0.0835, -0.0121]`) | **`FAIL`** (moment mIoU) | **HOLD — reject default promotion** |
| **V3-4 Vietnamese ASR (`Whisper Large V3 Turbo` FP16)** | `WER: 0.2740 -> 0.1534` (`-12.06 pp`, `CI95=[-14.45, -9.78] pp`), `RTF=0.0903`, VRAM `1,966 MB` *(PyTorch FP16 CUDA 13.0)* | **`PASS`** | **Approved as opt-in candidate (`transformers` FP16)** |
| **V3-4 Acoustic Retrieval (`LAION-CLAP`)** | English `MRR=0.8912`; Raw VI `MRR=0.0916`; Offline VI→EN map `MRR=0.4295`; VRAM `1,192 MB` | **`PASS`** *(with VI→EN mapping)* | **Approved opt-in only when VI→EN mapping/NMT enabled** |
| **V3-5 QA Rank-Decay Pixel Weights + Selective Citations** | `dev_60 ANLS: 0.6920 -> 0.6418` (`multi: 0.6597 -> 0.5594`, `Δ=-0.0502`, `CI95=[-0.1057, -0.0092]`) | **`FAIL`** | **REJECT — keep V2.1 uniform pixel budget** |
| **V3-7 Single-T4 Serving & Residency** | Encode `P95=60.96 ms`, VRAM `15.48%`, `oom_recovered=true`, `freed=1.0`, LRU eviction OK | **`PASS`** | **Verified** |
| **V2.1 Immutable RAG Ceiling (`frozen_50`)** | `Evidence R@5=0.8767 < 0.90`, `RAG ANLS=0.5704 < 0.68` | **`FAIL`** | **Unchanged — requires new training** |
| **Live Docker Compose GPU E2E** | No `>= 16 GB` local Docker GPU host | **`NOT_EVALUATED`** | **Pending target host** |

---

## 2. Key Technical Findings Guiding the Hold Decision

1. **Multi-image QA pixel weighting regression:** Applying `compute_question_aware_allocation_weights()` without OCR text starved secondary evidence images and significantly hurt multi-image QA (`-10.03 pp` on `dev_60`). Uniform V2.1 dynamic pixel budgeting remains strictly superior.
2. **Static-camera video moments:** Frozen clip-level `SigLIP-2` beats full-clip `V0` on `R@5@IoU=0.5` (`0.10` vs `0.00`) on `TACoS`, but loses significantly on mean IoU (`0.0238` vs `0.0759`). Dynamic multi-shot benchmark evaluation (e.g., `QVHighlights`) or temporal adaptation is needed before making hierarchical moments the default.
3. **CUDA 13.0 compatibility:** `faster_whisper` (`ctranslate2`) requires `libcublas.so.12` and crashes under CUDA 13.0 (`torch 2.11+`/`2.14+cu130`). Native PyTorch `transformers` FP16 (`openai/whisper-large-v3-turbo`) works cleanly at `RTF=0.0903` and `1.97 GB` VRAM.
4. **CLAP language gap:** `laion/clap-htsat-unfused` cannot reliably match raw Vietnamese acoustic queries (`Hit@1=0.0541`); offline VI→EN mapping raises `MRR` `4.7×` (`0.0916 → 0.4295`). Production acoustic search must never expose raw Vietnamese directly to CLAP.
5. **Re-calibration prerequisite:** `runtime_policy_candidate.json` keeps `selective.enabled=false` because any retrieval distribution change requires fresh dev-split calibration before enabling selective abstention.

---

## 3. Rollback & Next Steps

- Keep `configs/releases/runtime_policy.json` (`vms-runtime-v1-dev60-locked`) as the production default.
- Rollback QA for multi-image-heavy deployments to preserved `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`) via policy override without mutating historical `release_lock.json`.
- Before promoting the full V3 policy, run full-scale `I0–I4` OCR+region fusion, calibrate `A2_full` on dev with opt-in `I2` + `Whisper Large V3 Turbo` enabled, and execute live Docker Compose GPU E2E + `900 s` sustained stress on a `>= 16 GB` NVIDIA deployment host.
