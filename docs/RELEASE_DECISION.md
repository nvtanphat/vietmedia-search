# Release Decision (`2.1.0`)

**Decision:** **`PARTIAL_PASS / HOLD_DEFAULT_2.1.0`**

The production default remains locked release **`2.1.0`** (`configs/releases/release_lock.json`, `configs/releases/runtime_policy.json`):
- **Retrieval:** `SigLIP-2 R2_dual_lora` (`ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`) + clean OCR BM25 (`fixed_k3`).
- **Visual QA:** `Qwen3-VL-8B-Instruct FullCorpus_final` (`7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8`), with `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`) retained as rollback artifact.
- **Candidate manifests:** Kept isolated in [multimodal_candidate_lock.json](../configs/releases/multimodal_candidate_lock.json) and [runtime_policy_candidate.json](../configs/releases/runtime_policy_candidate.json).

## Promotion Matrix

Full benchmark details and SHA-256 checksums are recorded in [MULTIMODAL_BENCHMARKS.md](MULTIMODAL_BENCHMARKS.md) and [EVALUATION.md](EVALUATION.md). V3.1 Video Retrieval and Grounded Multimodal QA results are recorded in [V3.1_OPTIMIZATION_REPORT.md](V3.1_OPTIMIZATION_REPORT.md). V3.2 `Qwen3-VL-Reranker-2B` RAG results and architecture freeze are recorded in [RETRIEVAL_ARCHITECTURE_LOCK.md](RETRIEVAL_ARCHITECTURE_LOCK.md) and [V3.2_RAG_OPTIMIZATION_REPORT.md](V3.2_RAG_OPTIMIZATION_REPORT.md).

| Capability | Empirical Result | Status | Decision |
|---|---|---|---|
| **Image region (`I2`) & crop I2I** | Frozen test `R@5: 0.8017 → 0.8164` (`+1.47 pp`, `CI95=[+0.33, +2.54] pp`), `R@1: 0.5461 → 0.5648`, I2I `R@1=0.9633` | **`PASS`** | Opt-in candidate (`region_tiling_enabled`) |
| **Video shot hierarchy & moments** | MSVD-Vi `zero_dropped_shots=true` (`R@1=0.8005`); TACoS `mIoU=0.0238` vs `0.0759` (`Δ=-0.0521`) | **`FAIL`** | Hold — not enabled by default |
| **Vietnamese ASR (`Whisper Large V3 Turbo` FP16)** | `WER: 0.2740 → 0.1534` (`-12.06 pp`, `CI95=[-14.45, -9.78] pp`), `RTF=0.0903`, VRAM `1,966 MB` | **`PASS`** | Opt-in candidate (native PyTorch FP16) |
| **Acoustic retrieval (`LAION-CLAP`)** | English `MRR=0.8912`; raw VI `MRR=0.0916`; offline VI → EN map `MRR=0.4295`; VRAM `1,192 MB` | **`PASS`** | Opt-in only with VI → EN query mapping |
| **QA rank-decay weights & selective cites** | `dev_60 ANLS: 0.6920 → 0.6418` (`multi: 0.6597 → 0.5594`, `Δ=-0.0502`, `CI95=[-0.1057, -0.0092]`) | **`FAIL`** | Rejected — keep uniform pixel budget |
| **Single-T4 serving & residency** | Encode `P95=60.96 ms`, VRAM `15.48%`, OOM recovery OK, `freed=1.0`, LRU eviction OK | **`PASS`** | Verified |
| **Infographic RAG (`frozen_50`, V2.1/V3.1 default)** | `Evidence R@5=0.8767 < 0.90`, `RAG ANLS=0.5704 < 0.68` | **`FAIL`** | Known frozen-checkpoint ceiling |
| **V3.2 `Qwen3-VL-Reranker-2B` *(opt-in candidate)*** | `frozen_50`: `R@5=0.9300` (**PASS**), `RAG ANLS=0.6295` / `0.6684` (**FAIL `< 0.68`**), `multi=0.5387 / 0.5153` (**FAIL `< 0.60`**); `val300_hold`: `+6.46 / +6.50 pp`; real-logprob `refusal=1.00` (**PASS**), `coverage=0.7333` (**FAIL `< 0.85`**); sequential T4 swap (`99.84%` freed) | **`PARTIAL_PASS`** | Opt-in ([runtime_policy_v32_candidate.json](../configs/releases/runtime_policy_v32_candidate.json), `enabled=false`); `0.6B` deleted |
| **Live Docker Compose GPU E2E** | Requires `>= 16 GB` NVIDIA deployment host | **`NOT_EVALUATED`** | Pending target host |

## Key Findings

1. **Multi-image pixel starvation:** Rank-decay weights without OCR text overlap degraded multi-image QA by `-10.03 pp`; the locked uniform dynamic pixel budget remains default.
2. **Static-camera temporal localization:** On `TACoS`, localized proposals improve `R@5@IoU=0.5` (`0.10` vs `0.00`) but lose mean IoU (`0.0238` vs `0.0759`). Evaluate on dynamic multi-shot datasets before promoting.
3. **CUDA 13.0 runtime constraint:** `faster_whisper` (`ctranslate2`) depends on `libcublas.so.12` and cannot load on CUDA `13.0`; native PyTorch `transformers` FP16 runs cleanly.
4. **CLAP Vietnamese gap:** Raw Vietnamese queries perform poorly against English-trained CLAP (`Hit@1=0.0541`); offline VI → EN mapping increases `MRR` `4.7×` (`0.0916 → 0.4295`).
5. **Selective answering recalibration:** `runtime_policy_candidate.json` keeps `selective.enabled=false` until fresh dev-split calibration is run under any opt-in retrieval distribution.

## Rollback

- Keep `configs/releases/runtime_policy.json` as the active production policy.
- For multi-image-heavy QA workloads, switch the QA adapter via policy override to `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`) without modifying historical `release_lock.json`.
