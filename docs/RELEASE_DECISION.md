# Release Decision

**Decision:** **`PROMOTE_CANDIDATE_WITH_EXPLICIT_GAPS`** *(historical default `configs/releases/release_lock.json` and `configs/releases/runtime_policy.json` remain locked and immutable; unified winner published as [release_lock_unified_candidate.json](../configs/releases/release_lock_unified_candidate.json) and [runtime_policy_unified_candidate.json](../configs/releases/runtime_policy_unified_candidate.json), with `FullCorpus_final` and `ExpA_final` preserved for rollback).*

## Unified Winning Configuration

All final benchmark, candidate lock, and live single-T4 E2E runs share the exact same stack:

| Component | Locked V2.1 Baseline | Unified Final Candidate | SHA-256 |
|---|---|---|---|
| **Retrieval Encoder** | `SigLIP-2` + `R2_dual_lora` (`4f`) | `SigLIP-2` + **`FULL_J2_warm_dual_cont_150`** (`8f` clip / `4f` compat) | `f376a3bc01cd14704a50e7c1083d3dc0652da536554d62e03ad2a08b81c71e3d` |
| **Multimodal Reranker** | None | **`Qwen/Qwen3-VL-Reranker-2B`** (`4bd860ac...`, fail-closed `HTTP 503`) | Pretrained Apache-2.0 |
| **QA Reader** | `Qwen3-VL-8B` NF4 + `FullCorpus_final` | `Qwen3-VL-8B` NF4 + **`Balanced_warm_pilot` (`800` rows `50/50`)** | `652d6d5ba469f67301b03c4894639310bf20a189058a9993a25738bface9cc4b` |
| **RAG Pool & Selector** | `OCR-BM25 k=3` | `BM25(15) ∪ SigLIP-2(5)` + `2B` rerank + `strict_m3_s_prune` | Policy-enforced |
| **Selective Gate** | `frozen_a2` (`mean_logprob` synth neg) | Logistic `rerank_top1 + mean_logprob + ocr_overlap` (`val_300_cal`) | Real inference logprobs |

## Target Gate Matrix (PASS / FAIL / NOT_EVALUATED)

| Metric / Gate | V2.1 / V3.1 Base | Target | Unified Candidate | Paired 95% Bootstrap CI / Note | Status |
|---|---:|---:|---:|---|---|
| `UIT-OpenViIC` Image R@1 (`2,001/10,000`) | `39.44%` | `≥ 45%` | **`54.50%`** | **`+15.06 pp`** (`[+14.19, +15.96] pp`) | **`PASS`** |
| `UIT-OpenViIC` Image R@5 | `62.70%` | `≥ 70%` | **`77.49%`** | **`+14.79 pp`** (`[+14.00, +15.56] pp`) | **`PASS`** |
| `UIT-OpenViIC` Image R@10 | `71.41%` | `≥ 80%` | **`84.32%`** | **`+12.91 pp`** (`[+12.16, +13.65] pp`) | **`PASS`** |
| `MSVD-Vi` Video R@1 (`175/875`, `4f`) | `67.20%` | `≥ 66.2%` | **`67.89%`** | `+0.69 pp` (`[-0.92, +2.29] pp`) | **`PASS`** |
| `MSVD-Vi` Video R@1 (`175/875`, `8f`) | `67.20%` | `≥ 66.2%` | **`69.49%`** | `+2.29 pp` vs `4f` base (`16f`: `68.57%`) | **`PASS`** |
| `TACoS` Moment `R@5@IoU=0.5` (`n=150`) | `22.00%` | `≥ 30%` | **`30.00%`** | `+8.00 pp` vs shots base; `+1.33 pp` vs shot-free | **`PASS`** |
| `TACoS` Moment `mIoU` (`n=150`) | `14.89%` / `16.45%` | `≥ 20%` | **`16.57%`** | `+3.87 pp` vs shot-free (`[+1.29, +6.68] pp`); `-3.43 pp` vs `0.20` | **`FAIL`** |
| Vietnamese ASR WER (`FLEURS vi_vn`) | `15.34%` | No regress | **`15.34%`** | Unchanged (`Whisper Turbo` FP16) | **`PASS`** |
| Oracle VQA ANLS (`frozen_50`, `32px`) | `75.37%` | `≥ 75.37%` | **`79.32%`** | Multi `60.55% → 70.18%` (`+9.63 pp`, CI `[-0.16, +20.62]`) | **`PASS`** |
| RAG Evidence `R@5` (`frozen_50`) | `87.67%` | `≥ 93%` | **`94.00%`** | `+6.33 pp` (`BM25(15)+SigLIP(5)+2B`) | **`PASS`** |
| `frozen_50` E2E RAG ANLS | `57.04%` | `≥ 68%` | **`67.69%`** | **`+10.65 pp`** vs V3.1 (`[+1.41, +19.54] pp`); `-0.31 pp` vs `0.68` | **`FAIL`** *(near)* |
| `frozen_50` Multi-image RAG ANLS | `44.58%` | `≥ 60%` | **`60.93%`** | **`+16.35 pp`** vs V3.1; **`+11.31 pp` vs FC** (`[+2.36, +21.72]`, `n=5,000, seed=42`) | **`PASS`** |
| `val300_hold` (`n=120`) E2E RAG ANLS | `45.61%` | — | **`54.67%`** | **`+9.06 pp`** vs V3.1 (`[+3.77, +14.54] pp`); `+2.56 pp` vs V3.2 | **`IMPROVED`** |
| Selective (`val300_hold`, `thr=0.35`, real LP) | `cov=73.3%` *(V3.2)* | `cov≥85%, ref≥90%` | **`cov=85.8%, ref=100%`** | `f50`: `cov=94.0%, ref=80.0%` (`selA=68.6%`) | **`PARTIAL_PASS`** |
| Warm `/internal/embed/text` P95 (T4) | `24.74 ms` | `≤ 500 ms` | **`5.15 ms`** | Cold load `40.7 s` | **`PASS`** |
| Warm `/internal/qa` `c=1` P95 (T4) | `9,341 ms` | `≤ 15 s` | **`1,227 ms`** *(synthetic)* / **`7,300 ms`** *(`f50` RAG)* | Cold swap `80.8 s` on `16 GB` T4 | **`PASS`** *(warm)* |
| Peak Reserved VRAM / Shutdown Freed | `69.7%` / `100%` | `≤ 90%` / `≥ 95%` | **`59.73%` / `99.75%`** | `8,908 / 14,912.7 MB` (`2B ↔ 8B` swap verified) | **`PASS`** |
| Live Docker CPU Stack + Auth/Isolation | — | Healthy + `401/404` | **Verified** | Migration `0003` legacy dedupe fixed & verified live; `/health/ready` fail-closed `503` | **`PASS`** *(CPU)* |
| Claim-level `semantic_claim_support` | — | Annotated corpus | — | No human span annotations in `ViInfographicVQA` | **`NOT_EVALUATED`** |
| Dynamic Multi-Shot Video-RAG / Full Audio-RAG | — | Annotated corpus | — | `MSVD-Vi` silent; `TACoS` static-camera | **`NOT_EVALUATED`** |
| Live Docker Compose GPU E2E (`ai-service`) | — | Host `≥ 16 GB` GPU | — | Executed on Colab T4 Python runtime, not Docker GPU | **`NOT_EVALUATED`** |
| Interactive Chrome DevTools E2E (post-refactor) | Prior UI verified | Running Chrome CDP | — | `DevToolsActivePort` absent overnight; SSR `200` passed | **`NOT_EVALUATED`** |

## Open Gaps & Operational Guidance

1. **`TACoS mIoU` (`0.1657` vs `0.20`):** `Oracle@16` ceiling is `0.4434`, and `Qwen3-VL-Reranker-2B` only saw `3` frames at `98k` px (`rerank_score` spread `0.5544` vs `0.3999`). Higher resolution (`196k` px, `4–6` frames) or hand/object crops are the next lever.
2. **`frozen_50` E2E RAG (`0.6769` vs `0.68`):** Only `-0.31 pp` below `0.68` (`paper_ANLS = 0.6818`), while the larger `val300_hold` (`n=120`) jumped **`+9.06 pp`** (`0.4561 → 0.5467`). Scaling `Balanced_warm_pilot` from `800` rows to all `2,400` rows in `balanced_2400.jsonl` is the highest-value next training run.
3. **Selective refusal on small topic-clustered sets (`f50` `80%` vs `hold` `100%`):** `f50` contains only `86` infographics heavily clustered around COVID/weather news, raising distractor `rerank_top1` (`0.230` vs `0.039` on `hold`).
4. **Cold-swap latency on single `16 GB` T4:** Sequential `2B ↔ 8B` swap takes `20.4 s` (`2B`) and `80.8 s` (`8B` NF4 reload) on Colab disk; production deployments running `reranker.enabled=true` on live interactive traffic should use `>= 24 GB` VRAM (L4/A10G) to keep both resident, or raise `inference_timeout_s` and isolate reranking workers.
5. **Compute Cost & Provenance:** Total Colab Pro T4 usage for the entire optimization suite (`TACoS` caching + `VLM` rerank + `Joint SigLIP-2` pilots/cont/frozen test + `Balanced Qwen3-VL` pilot + Unified RAG + `stage3c` + `T4 E2E`) was **`11.17 CU`** (`194.10 → 182.93 CU`, `Active assignments: 0`). SHA-256 manifest: `runs/final_opt/sha256_manifest.json` (`30` artifacts).
