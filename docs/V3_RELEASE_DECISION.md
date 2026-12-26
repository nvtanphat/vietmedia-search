# VietMedia Search V3 Release Decision

**Decision:** **`HOLD / NOT_PROMOTED`**

Production default remains **V2.1 (`vms-v2.1-g4-locked-fullcorpus-16119`)**:
- Retrieval: `SigLIP-2 R2_dual_lora (E0)` (`ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`) + `r1_ocr_bm25` (`fixed_k3`).
- Visual QA: `Qwen3-VL-8B-Instruct FullCorpus_final` (`7a76c467108ee69ab344c1930a6444323f669aacb981ebdf0ff13d7dc83698e8`), rollback `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`).
- Immutable baseline configs untouched: `configs/releases/release_lock.json`, `configs/releases/runtime_policy.json`, `configs/evaluation_protocol.json`.

---

## 1. Rationale

1. **V3 Kaggle T4 ablations are queued behind an external account slot limit (`NOT_EVALUATED`).** Both batch GPU slots on `qucthai` are occupied by `vietadaband-matched-baselines` (`RUNNING`) and `vietadaband-p8-sfm-flowhigh` (`QUEUED`). Promoting V3 runtime flags before empirical T4 ablation, latency, VRAM, and stress evidence violates the project's evidence-before-promotion contract.
2. **V3 candidate manifests are cleanly isolated.** Experimental V3 pretrained model metadata (`openai/whisper-large-v3-turbo`, `vinai/PhoWhisper-small`, `laion/clap-htsat-unfused`) and feature flags live strictly in:
   - [configs/releases/v3_candidate_lock.json](../configs/releases/v3_candidate_lock.json)
   - [configs/releases/runtime_policy_v3_candidate.json](../configs/releases/runtime_policy_v3_candidate.json) (with `selective.enabled=false` until V3 feature distributions are re-calibrated on dev).
3. **Immutable V2.1 absolute infographic RAG gates remain unmet.** Under frozen checkpoints (`E0` + `FullCorpus_final`), `Evidence R@5=0.8767 < 0.90` and `RAG ANLS=0.5704 < 0.68` (`multi=0.4458 < 0.60`). Because zero fine-tuning is permitted in V3, this ceiling is reported honestly without weakening thresholds.
4. **Live Docker Compose GPU E2E** remains `NOT_EVALUATED` pending a >= 16 GB NVIDIA deployment host.

---

## 2. Backward Compatibility & Zero Regression Guarantee

- With default `configs/releases/runtime_policy.json`, all V3 feature flags (`region_tiling_enabled`, `video_hierarchical_enabled`, `asr_enabled`, `audio_clap_enabled`) default to `false`.
- `compute_active_generation()` produces the **exact same V2.1 generation hash** when V3 flags are disabled, and deterministically switches generation when any V3 flag is enabled (preventing silent vector/cache mixing).
- Database migration `0003_v3_multimodal_foundation.py` is additive and backward-compatible.

---

## 3. Promotion Checklist (Once Kaggle GPU Slots Open)

1. Push and collect all 4 prepared bundles via `offline/kaggle/cli.py`:
   - `runs/v3_ablations/720baa7b9582482e` (`v3-image-ablation`)
   - `runs/v3_ablations/df5ce4a32db94e6b` (`v3-video-ablation`)
   - `runs/v3_ablations/1c6f82284f54466e` (`v3-audio-ablation`)
   - `runs/v3_ablations/4e512b6ecab44b61` (`v3-qa-rag-ablation`)
2. Verify every SHA-256 `manifest.json` and paired bootstrap 95% CIs against predeclared V3 modality gates in [docs/V3_UPGRADE_SPEC.md](V3_UPGRADE_SPEC.md).
3. Promote **only** the individual strategies that strictly beat their baselines without violating latency, VRAM, or regression tolerances.
4. Re-calibrate selective answering (`A2_full`) on dev before re-enabling `selective.enabled` in any V3 policy.
5. Re-run single-T4 multi-modality E2E, `900 s` sustained stress, and OOM recovery verification, then update [docs/V3_BENCHMARK_REPORT.md](V3_BENCHMARK_REPORT.md).

## 4. Rollback Plan

- Revert `VMS_RUNTIME_POLICY_PATH` to `configs/releases/runtime_policy.json` (immutable V2.1 default) and re-point traffic to the V2.1 index generation (`siglip2_r2_e0_ba3d0cee`).
- For multi-image-heavy QA regressions, switch QA adapter in policy to preserved `ExpA_final` (`a47564ae1f3814f2b18e3a7b9e919fc194a7b81d6f6fc0de8df6a3e915b43834`).
