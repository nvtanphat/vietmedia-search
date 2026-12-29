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
| Warm `/internal/embed/text` P95 (T4) | `24.74 ms` | `≤ 500 ms` | **`5.15 ms`** *(unit)* / **`40.97 ms`** *(API E2E)* | Cold load `32.1–40.7 s` | **`PASS`** |
| Warm `/internal/qa` `c=1` P95 (T4) | `9,341 ms` | `≤ 15 s` | **`1,227 ms`** *(unit)* / **`1,514 ms`** *(API E2E)* / **`7,300 ms`** *(`f50` RAG)* | Cold swap `81.5 s` (`model_load_timeout_s=180`) | **`PASS`** *(warm)* |
| Peak Reserved VRAM / Shutdown Freed | `69.7%` / `100%` | `≤ 90%` / `≥ 95%` | **`61.73%` / `99.76%`** | `9,206 / 14,912.7 MB`; 10-cycle drift **`0.0%`** VRAM, **`+0.17%`** `VmRSS` | **`PASS`** |
| Single-T4 10-cycle stress (`audit_stress_900s.json`, cache-before-load + `malloc_trim(0)`) | `OOM` @ cycle 3 *(pre-fix)* | `≥ 900 s`, `≥ 10` cyc, `429` burst | **`10/10` (`110/110` OK)** | **`1,563.07 s`**: `VmRSS` `3,103.2 → 3,108.5 MB` (`+0.17%`), VRAM **`61.73%` (`0.0%` drift, `99.76%` freed)**, overload `7/12` `429`; cache hit w/ `8B` resident **`35.17 ms`**; warm QA `2.31–7.80 s`; `10/10` cold `8B` swaps `> 60 s` (`95.55 s` P95) | **`PASS`** *(warm/residency)* |
| Full Native Stack E2E w/ `EasyOCR=true` (`native_e2e_and_recordings.json`) | — | Curated UI + real GPU flows | **`PASS`** | PG16 + Redis + Qdrant `v1.12.4` + `moto` S3 + Celery `EasyOCR=true` + FastAPI + `ai-service` + Next.js (`12/12` assets, `[15500, 28500] ms` `reranked=true`, multi-seg, cancel, degraded, `/upload`) | **`PASS`** *(native T4)* |
| Full API→`RemoteAIRuntime`→T4 GPU E2E (**S01–S19**, `g_df68af39992aaa4d`) | — | 19 scenarios | **`19/19 PASS`** | `ESC-50`/`FLEURS vi_vn` top-1, multi-shot video+audio (`4` shots/`11` kfs/`4` thumbs), multi-image `'66,5 triệu đồng/lượng; 128,43 tỷ kWh'`, 4-shot video QA, audio-only & cross-modal QA, `QA-C0`/`QA-S` refusal, `404`/`422`/`503` fail-closed | **`PASS`** |
| **S20** In-VM Live GPU Browser E2E (`127.0.0.1`, SQLite + local-path Qdrant, `enable_ocr=false`) | — | Interactive UI + GPU | **`PASS`** | Login, search `39.jpg` top-1, `QA-C0` **`"68,6 triệu đồng/lượng"`** (`108,567 ms` cold swap, `bbox=[0.15,0.15,0.85,0.85]`), `/qa` history, `/upload` & `/library` `200`, `console_errors=[]`; zero public tunnel | **`PASS`** *(in-VM T4)* |
| Live Docker CPU Stack + Edge Browser E2E | — | Healthy + UI flows | **Verified** | `0003` FK fixed (SQLite + PG16); `/`, `/library`, `/upload`, `/qa` `200`, auth/upload/mobile ok, AI `503` fail-closed, `icon.svg` favicon added | **`PASS`** *(CPU)* |
| Claim-level `semantic_claim_support` | — | Annotated corpus | — | No human span annotations in `ViInfographicVQA` | **`NOT_EVALUATED`** |
| Dynamic Multi-Shot Video-RAG / Full Audio-RAG | — | Annotated corpus | — | `MSVD-Vi` silent; `TACoS` static-camera | **`NOT_EVALUATED`** |
| Post-refactor Live Native T4 E2E (`2633224`, `g_df68af39992aaa4d`) | — | PG16 + Redis + Qdrant `v1.12.4` + `moto` S3 + Celery `EasyOCR=true` + FastAPI + `ai-service` + Next.js | **`PASS`** *(w/ noted limits)* | `12/12` assets (`0` Qdrant point collisions, `0` client-ver warnings), `VID_MOMENTS` `[15500, 28500] ms` `multiscale` `reranked=true`, `Kỳ nghỉ` ASR top-1 (`pcm_f32le` fix), `QA_MULTI_CMP` `"12,6; 17,6"` `consistent`, `QA_C0_INFO` `"110"` `consistent`, `QA_C0_SUM` `"30,2"` `answered`/`unverified` (`2` cites), `QA_REFUSAL` refused, `404` tenant iso, `422` invalid seg, `reindex` `READY`, shutdown VRAM `3/15360 MB` (`99.98%` freed); `AB_CTX` `5/5` exact both `Q0` & `ctx=True`; UI smoke `0` console/API errors (`1.41 CU`). |
| Post-refactor E0–E7 Full Ablation Re-run | — | Frozen splits | — | Not re-run in this live E2E pass (only curated 12-asset stack + `AB_CTX` 5q spot check executed) | **`NOT_EVALUATED`** |
| Multi-service PG + Qdrant + MinIO + Redis + Celery Integration | — | Live backing stack | **`PARTIAL_PASS`** | PG16 + Redis + Qdrant `v1.12.4` + Celery `EasyOCR=true` verified live; `moto` S3 substituted for MinIO binary (`404`) | **`PARTIAL_PASS`** |
| Live Docker Compose GPU E2E (`ai-service`) | — | Host `≥ 16 GB` GPU | — | Executed on Colab T4 Python runtime, not Docker GPU | **`NOT_EVALUATED`** |

## Open Gaps & Operational Guidance

1. **`TACoS mIoU` (`0.1657` vs `0.20`):** `Oracle@16` ceiling is `0.4434`, and `Qwen3-VL-Reranker-2B` only saw `3` frames at `98k` px (`rerank_score` spread `0.5544` vs `0.3999`). Higher resolution (`196k` px, `4–6` frames) or hand/object crops are the next lever.
2. **`frozen_50` E2E RAG (`0.6769` vs `0.68`):** Only `-0.31 pp` below `0.68` (`paper_ANLS = 0.6818`), while the larger `val300_hold` (`n=120`) jumped **`+9.06 pp`** (`0.4561 → 0.5467`). Scaling `Balanced_warm_pilot` from `800` rows to all `2,400` rows in `balanced_2400.jsonl` is the highest-value next training run.
3. **Selective refusal on small topic-clustered sets (`f50` `80%` vs `hold` `100%`):** `f50` contains only `86` infographics heavily clustered around COVID/weather news, raising distractor `rerank_top1` (`0.230` vs `0.039` on `hold`).
4. **Cold-swap latency on single `16 GB` T4:** Sequential `2B ↔ 8B` swap takes `20.4 s` (`2B`) and `80.8 s` (`8B` NF4 reload) on Colab disk; production deployments running `reranker.enabled=true` on live interactive traffic should use `>= 24 GB` VRAM (L4/A10G) to keep both resident, or raise `inference_timeout_s` and isolate reranking workers.
5. **Compute Cost & Provenance:** Cumulative Colab Pro T4 usage across optimization (`11.17 CU`), earlier API→GPU E2E (`1.39 CU`), **S01–S19** canonical multimodal E2E (`1.22 CU`), pre-completion audit (`1.63 CU`), and final post-fix verification (`selective_regression_t4`, `EasyOCR=true` native stack E2E + GIF recordings, `1,563.07 s` stress test: `2.46 CU`) was **`17.87 CU`** (`194.10 → 176.23 CU`, `Active assignments: 0`). SHA-256 manifests: `runs/final_opt/sha256_manifest.json` (`30/30 OK`) plus final audit artifacts in [EVALUATION.md](EVALUATION.md#5-final-audit-t4-stress--in-vm-browser-e2e-s20).
6. **Production Audit Fixes Applied:** Named FK `fk_segments_parent_segment_id` in Alembic `0003` (SQLite + PG16 round-trips), pinned `requirements-gpu.txt`, explicit `VMS_AI_ALLOW_CANDIDATE_RELEASE` opt-in, fail-closed `VMS_AI_SERVICE_TOKEN` (`HTTP 503` outside dev/test; Compose `:?`), immutable MinIO digest (`@sha256:c9932482...`), `VMS_ENABLE_OCR=true` default, `X-Request-ID` tracing + `/metrics` counters (`rate_limited_total`, `timeouts_total`, `search_degraded_total`, `qa_answered_total`, `qa_refusals_total`), canonical `CANONICAL_MOMENT_CONFIG` coarse-to-fine Qdrant moments (`segment_id` = global `clip` + `anchor_segment_id` + opt-in `rerank_moments`), bounded-RAM streaming `plan_video_hierarchy()`/`iter_selected_keyframes(batch_size=12)`, pre-GPU `validate_entry_bounds_before_gpu()`, multimodal union pool (`include_multimodal=not lex_ocr_only`), full RGB `blake2b` reranker cache key + `do_sample_frames=False`, diacritic-normalized VI→EN CLAP mapping, pinned HF revisions (`Whisper 41f01f3f...`, `CLAP 8fa0f1c6...`), `<MomentStrip>` clickable chips + `AbortController` guards, and `device_map={"": target_dev}` + Linux `malloc_trim(0)`.
7. **Resolved Host RAM Retention Root Cause:** Earlier Colab `12 GiB` restarts after 3+ consecutive `2B↔8B` swaps were proven to come from `Qwen3VLRerankerAdapter.load()` staging 4.2 GB on CPU heap without `device_map`, leaving `+3,114.1 MB` trapped in glibc arenas after `gc.collect()`. Adding `device_map={"": target_dev}` and `malloc_trim(0)` stabilized 10 consecutive cycles at `VmRSS` `3,053.6 → 3,119.4 MB` (`+2.15%`, peak HWM `8,490.6 MB`, `9,146 MB` host RAM free).
