---
name: production-ai-engineering
description: >-
  Use when designing, modifying, auditing, optimizing, or evaluating VietMedia Search's AI Core,
  multimodal retrieval (SigLIP 2, OCR-BM25, RRF), grounded visual QA (Qwen3-VL QLoRA),
  selective answering, evaluation pipelines, single-T4 inference serving, or production-offline
  parity. Do not load for pure UI styling or unrelated scripts.
---

# Production AI Engineering (VietMedia Search)

Actionable engineering runbook tailored to VietMedia Search's locked stack (`google/siglip2-so400m-patch14-384` + `Qwen/Qwen3-VL-8B-Instruct`), Tesla T4 serving constraints, and production/offline isolation.

## Non-Overlap Scope

Do **not** duplicate procedures owned by the sibling skills; activate them only when needed:
- Bug reproduction / root-cause isolation → `systematic-debugging`
- Paper search & prior-art synthesis → `literature-review`
- Bias, leakage, statistical & validity critique → `scientific-critical-thinking`
- Kaggle CLI job execution & downloads → `kaggle-cli`
- Final test/lint/evidence sign-off → `verification-before-completion`

## Technical Decision Workflow

Follow this exact sequence for any non-trivial AI Core, evaluation, or serving change:

1. **Understand requirements & inspect code** — Read `docs/IMPLEMENTATION_SPEC.md`, `configs/releases/release_lock.json`, active runtime policy (if present), and the actual execution path from caller to model output.
2. **Reproduce the issue** — Capture exact input, revision, config hash, seed, split, and actual vs. expected output.
3. **Identify root causes with measurable evidence** — Decompose by layer (data, preprocessing, embedding/retrieval, evidence selection, prompt/decoding, scheduler, storage, evaluator). Never guess.
4. **Research papers & maintained implementations** — Verify exact formulas, assumptions, grid factors, and framework APIs before designing a fix.
5. **Compare feasible alternatives against constraints** — Evaluate against locked open-weight models, single Tesla T4 (16 GB, FP16, no BF16/FA2), no paid APIs, and no new datasets.
6. **Establish a corrected baseline & acceptance criteria** — Fix leakage/alignment/accounting bugs *first*, record immutable thresholds, and re-run the baseline under identical protocol.
7. **Implement the smallest complete architectural solution** — One canonical implementation shared by production and offline evaluation; fix at the owning layer.
8. **Benchmark each meaningful technique independently** — Isolate one variable per ablation; measure quality, latency, VRAM, and paired bootstrap CIs.
9. **Promote only empirically justified improvements** — Select strictly on dev/calibration splits using quality-latency-memory trade-offs; freeze before held-out regression.
10. **Remove obsolete code & verify production parity** — Delete superseded implementations, dead flags, and rejected production branches; verify training/eval/serving parity end-to-end.

## Evidence Classification Discipline

In every design note, benchmark summary, or PR report, explicitly label statements as:
- **Proven:** Verified directly from executed logs, raw artifacts, SHA-256 manifests, or unit/GPU tests in this repo.
- **Hypothesis:** Mechanistic explanation consistent with evidence but not yet isolated by controlled ablation.
- **Unverified assumption:** External claim, unexecuted code path (e.g., G6 live Docker E2E), or missing annotation (e.g., claim-level semantic grounding).

## Modular References (Load On Demand Only)

Read **only** the reference document(s) matching your current task:

| Domain | Reference | Load when touching |
|---|---|---|
| **Multimodal AI** | [references/multimodal-ai.md](./references/multimodal-ai.md) | SigLIP 2, video sampling, OCR/BM25/RRF, Qwen3-VL, QLoRA integrity, visual tokens, grounding, selective answering, RAG error decomposition |
| **Evaluation** | [references/evaluation-engineering.md](./references/evaluation-engineering.md) | Splits, manifests, metrics (ANLS/R@K/MRR/AURC/ECE), bootstrap CIs, ablations, frozen test isolation, paper comparison |
| **GPU & Inference** | [references/gpu-and-inference.md](./references/gpu-and-inference.md) | Tesla T4 tuning, NF4/FP16 VRAM, token budgeting, `DeadlineScheduler`, cancellation, OOM recovery, Kaggle artifacts |
| **Production Architecture** | [references/production-architecture.md](./references/production-architecture.md) | Runtime parity, `src/vietmedia/` vs `offline/` boundaries, `ai-service`, PostgreSQL/Qdrant/MinIO/Redis, API contracts |

## Core Failure Conditions (Hard Stops)

Stop and report **FAIL / BLOCKED** (never patch around) if any of the following occur:
- A required LoRA adapter is missing, fails SHA-256 / `adapter_config.json` check, or silently falls back to base weights.
- Evaluation tunes prompts, thresholds, `top_k`, OCR engine, or strategy on frozen test data.
- Production API fabricates `annotated_relevant_sources` or citations not referenced by the model output.
- Production code (`apps/`, `src/vietmedia/`) imports `offline/`, or `src/vietmedia/` imports `apps/`.
- Overload/SLO metrics hide rejected requests from the offered denominator or zero out loss for abstentions.
- Any benchmark/report claims `PASS` when a mandatory acceptance gate failed or was `NOT_EVALUATED`.

## Pre-Declared Acceptance Gates (Immutable Reference)

| Domain | Gate | Threshold |
|---|---|---|
| Retrieval | R@1 drop vs G4 / Warm query P95 / ANN R@10 vs exact | `<= 1.0 pp` / `<= 500 ms` / `>= 98%` (G6) |
| RAG & QA | Evidence R@5 / RAG ANLS / Oracle drop vs G4 | `>= 90%` / `>= 0.68` / `<= 1.0 pp` |
| Grounding | Refusal (verified neg) / Answerable cov / Schema+Ref valid | `>= 90%` / `>= 85%` / `>= 99%` |
| Single-T4 | Operating load (`c <= 4`) / QA `c=1` P95 / Peak VRAM res | `>= 99%` / `<= 15 s` / `<= 90%` |
| Reliability | Mem growth / Shutdown freed / Stress dur / Overload rej | `<= 5%` / `>= 95%` / `>= 900 s` / `100%` |
