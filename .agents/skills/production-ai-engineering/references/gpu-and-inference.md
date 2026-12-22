# GPU & Inference Engineering Reference

Tailored to **single NVIDIA Tesla T4 (16 GB VRAM, Turing SM 7.5)** serving and reproducible Kaggle T4 execution.

## 1. Tesla T4 Hardware Constraints

- **Precision & quantization:** Use `float16` for SigLIP 2 and BitsAndBytes 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=float16`) for Qwen3-VL-8B. **Do not** use `bf16` (no native Tensor Core acceleration on T4) or `flash_attention_2` (use `sdpa`).
- **Single-GPU placement:** Set `CUDA_VISIBLE_DEVICES=0` when validating single-T4 deployment. Use `device_map={"": 0}` on 1x T4 to prevent accidental CPU offloading by `accelerate`.
- **Dual-loaded memory budget:** On `1x T4` (`~14.9 GiB` usable), `SigLIP 2 FP16 + Qwen3-VL-8B NF4` occupies `~8.5 GB` allocated / `~69.5%` reserved peak under workload (`<= 90%` gate). Keep `batch_size=1` for QA.
- **No silent OOM or leak:** Distinguish synthetic/injected `OutOfMemoryError` from **real CUDA allocation OOM** tests. Verify post-OOM recovery on the next real inference call, `inflight == 0` and `queued == 0`, and shutdown freed ratio `>= 95%` (`gc.collect()` + `torch.cuda.empty_cache()`).

## 2. Visual Token Accounting & Cost Modeling

- **Exact token estimation:** Compute `input_tokens` and `visual_tokens` directly from `Qwen3VLAdapter.estimate_request_tokens()` (calling the loaded processor/tokenizer + `compute_visual_tokens_from_grid`), not rough `len(prompt)//3` or raw pixel-area heuristics. Pre-load estimates must be flagged `exact=False`.
- **Verify estimator parity:** Check `delta_input == 0` and `delta_visual == 0` against real `generate_text()` `token_stats` during profiling.
- **Independent capacity derivation:** Compute `sustainable_rps` outside the stress loop from `S1` measured per-operation execution latencies (e.g., `0.95 / mean_service_time_s` for the declared traffic mix). Never guess capacity inside a stress gate.

## 3. Deadline-Aware Scheduling (`DeadlineScheduler`)

- **Exact-once slot ownership:** Dedicated GPU worker threads pull from the condition queue and check deadline / `cancel_event` *before* promoting a task to `inflight`. Never rely on `ThreadPoolExecutor.future.cancel()` for GPU slot accounting; caller timeouts must **never** decrement `inflight` while CUDA kernels still execute.
- **Scheduler policies (`VMS_AI_SCHEDULER_POLICY`):**
  - `bounded_fifo` (`S0`): baseline only.
  - `edf_dual_lane` (`S1`): separate `retrieval` vs `qa` queues with EDF + anti-starvation cap (`anti_starvation_max_retrieval=4`).
  - `deadline_admission` (`S2`): rejects immediately when `est_wait_ms + est_exec_ms > remaining_budget_ms`.
  - `cost_aware_deadline` (`S3`, default): adds conservative quantile latency estimator (`RequestCostModel`), memory-aware QA admission (`reserved_ratio >= 0.90`), and dual-lane EDF.
- **Cooperative cancellation:** Pass `threading.Event` into `StoppingCriteria` so timed-out Qwen3-VL decoding halts cleanly on the next token boundary while holding the slot until exit.
- **Honest load-test accounting:**
  - Replay **identical seeded arrival traces** (`build_seeded_arrival_trace`) across `S0`/`S1`/`S2`/`S3`.
  - Pass the true scheduled arrival time (`offered_at`) so queue wait captures dispatch lag.
  - Keep the **offered observation window** fixed (`duration_s`) separately from `drain_s`.
  - Count rejected requests inside `offered` (`offered_load_success_rate = completed / offered`); report `slo_goodput_rps = slo_met / duration_s`.
  - Use bounded exponential client backoff (`Retry-After`) in closed-loop `c=16` tests to avoid unrealistic busy-loop flooding.

## 4. Reproducible Kaggle Experiments & Artifact Integrity

- **Thin orchestration:** Kaggle entrypoints (`offline/kaggle/kernels/`) only install environment packages, invoke `src/vietmedia/` + `offline/evaluation/`, and write artifacts. Business logic never lives inside kernel scripts.
- **Deterministic core packaging:** `offline/kaggle/package_core.py` zips `src/vietmedia/`, `offline/{training,evaluation}/`, and `configs/releases/runtime_policy.json` with a recorded SHA-256 (`VMS_CORE_SHA256` / `VMS_CORE_DIR`).
- **Checkpoint & resume integrity:** Distinguish exact resume (matching `dataset_hash`, `config_hash`, `ordered_qid_sha256`, optimizer, scheduler, RNG, data cursor, `max_abs_loss_diff == 0.0`) from warm start (adapter weights only).
- **Multi-account safety:** Never commit tokens or print keys. When switching Kaggle credential profiles, pass explicit `KAGGLE_USERNAME`, `KAGGLE_KEY`, and `KAGGLE_CONFIG_DIR` in subprocess env.
- **Package conflict guard:** Never run `pip install --force-reinstall` with `paddlepaddle-gpu` alongside Kaggle PyTorch CUDA builds; use CPU `paddlepaddle` separately when benchmarking OCR side-by-side.
- **Diagnostic Checklist:**
  - [ ] Dual-loaded VRAM peak reserved `<= 90%`, memory growth post-warmup `<= 5%`.
  - [ ] `token_estimate_parity`: `delta_input == 0`, `delta_visual == 0` on sampled requests.
  - [ ] Sustained stress duration `>= 900 s`, `0` unhandled OOM, `0` slot leaks, `c <= 4` completion `>= 99%`.
  - [ ] Every collected run has `manifest_ok=True` (SHA-256 verified) before citing any metric.
