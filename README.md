# VietMedia Search

Nền tảng tìm kiếm đa phương tiện tiếng Việt (Vietnamese Text-to-Image / Text-to-Video Retrieval) và hỏi đáp trực quan có dẫn chứng (Grounded Multimodal QA) sử dụng hoàn toàn mô hình mã nguồn mở cục bộ, phát triển và kiểm chứng theo từng gate trên **Kaggle** trước khi đóng gói Docker.

- Đặc tả kỹ thuật: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md)
- Quy chuẩn kỹ thuật & gate: [AGENTS.md](AGENTS.md)
- Khóa phát hành G3 (đã khóa): [configs/releases/release_lock.json](configs/releases/release_lock.json) (`vms-v1.5-g3-locked-qlora-pilot`)

## Trạng thái hiện tại

| Gate | Stage | Trạng thái | Ghi chú |
|---|---|---|---|
| **G0** | `nb00` (`scripts/data/audit.py`) | **PASS** | Đã tải, giải mã và audit 3 bộ dữ liệu; 0 lỗi decode, 0 leakage chéo split (sau khi loại 49 bản ghi trùng lặp / 46 exact SHA-256 ở OpenViIC train/dev; `test=2001` giữ nguyên). |
| **G1** | `nb01`, `nb01-qa` | **PASS** | Smoke retrieval (`siglip2`, `siglip`, dim 1152) và `Qwen/Qwen3-VL-8B-Instruct` 4-bit NF4 FP16 `sdpa` trên Tesla T4 (peak VRAM 3244.9 MB). |
| **G2** | `nb02`, `nb03` | **PASS** | Baseline retrieval trên dev: OpenViIC (2,006 ảnh / 9,976 queries), MSVD-Vi (188 clips / 940 queries). |
| **G3** | `nb04`, `nb05`, `nb05-qa`, `nb05-qa-qlora` | **LOCKED** | Đã chốt cấu hình retrieval, model QA (`Qwen3-VL-8B-Instruct` thắng E0 trước `Qwen3.5-4B`), chạy `nb04` derived features và QLoRA pilot (`1,600` mẫu, `dev_60`). |
| **G4** | `nb06`, `nb06-qa` | Chưa chạy | Frozen test benchmark — chỉ chạy sau khi có chỉ thị tiếp theo từ G3 locked. |
| **G5–G6** | Docker / API / UI | Chưa bắt đầu | Không bắt đầu trước khi G4 PASS. |

## Cấu hình mô hình đã khóa

- **Retrieval (ảnh & video):** `google/siglip2-so400m-patch14-384` — `padding="max_length"`, `max_length=64`, `lowercase=True`, `float16`, `batch_size=32`, `embedding_dim=1152`, video `4` uniform frames + `mean` pooling, `cosine_exact`.
- **Multimodal QA:** `Qwen/Qwen3-VL-8B-Instruct` — HF Transformers, BitsAndBytes 4-bit NF4, double quant, `float16` compute, `sdpa`, vision encoder frozen, language-only LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `batch_size=1`, `max_image_side=768`, `max_new_tokens=256`, `temperature=0.0`).
- **Adapter QLoRA đã khóa:** `runs/7a02f0a0e9b04cf4/output/vms-output/lora_adapter/adapter_model.safetensors` (`sha256: 3543de5197f5c82b79d4e75a582340185dfe3c33061e2884894f8dbaa404064a`).
- **Bộ dữ liệu (3 bộ đã duyệt):**
  1. `UIT-OpenViIC` (image retrieval)
  2. `MSVD-Vi` (`NTQAI/MSVD-Video-Captioning-Vi`, rev `aebe0f58168ce426ead23bb41c87dee3e6e1dd37`, clip retrieval; không có luồng audio)
  3. `ViInfographicVQA` (`duytranus/ViInfographicVQA`, rev `db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2`, QA)

## Kết quả chính trên dev (Kaggle)

### 1. Retrieval ablation (`nb05`, run `10c4e9c7bb4f490e`)

Sửa `padding="max_length", max_length=64` + `.lower()` theo đúng training contract của SigLIP-2 giúp tăng mạnh điểm so với G2 (`padding=True`) và vượt trội các phương án fusion:

| Dataset | Variant | Model | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---|---:|---:|---:|---:|---:|
| `openviic_dev` | `pad_dynamic_orig` (G2) | `siglip2-so400m` | `0.0472` | `0.0999` | `0.1305` | `0.0780` | `0.0842` |
| `openviic_dev` | **`pad_max64_lower`** | **`siglip2-so400m`** | **`0.3790`** | **`0.6049`** | **`0.6944`** | **`0.4867`** | **`0.5289`** |
| `msvd_vi_dev` | `pad_dynamic_orig` (G2) | `siglip2-so400m` | `0.0511` | `0.1202` | `0.1660` | `0.0987` | `0.1013` |
| `msvd_vi_dev` | **`pad_max64_lower`** | **`siglip2-so400m`** | **`0.5149`** | **`0.7553`** | **`0.8330`** | **`0.6232`** | **`0.6681`** |

### 2. QLoRA Pilot vs Base (`nb05-qa-qlora`, run `7a02f0a0e9b04cf4`, `dev_60`)

Huấn luyện trên `1,600` mẫu `answer_level_vi_qa` (`100` opt steps, `grad_accum=16`, `9052.1s`, `2× Tesla T4`, `vision_trainable_params=0`, `loss: 3.07195 → 0.73318`):

| Chế độ | Subset | Config | ANLS | Token-F1 | EM | JSON valid | Citation ref valid | Invalid | Avg latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Direct VQA | **Overall (60)** | `A_base_direct_vqa` | `0.3330` | `0.4645` | `0.2333` | `100%` | — | `0/60` | `6097.0` |
| Direct VQA | **Overall (60)** | **`C_qlora_direct_vqa`** | **`0.5774`** | **`0.6292`** | **`0.4000`** | `100%` | — | `0/60` | **`3242.7`** |
| Direct VQA | Multi (30) | `A_base` → **`C_qlora`** | `0.1393` → **`0.5011`** | `0.2577` → **`0.5436`** | `0.0000` → **`0.2667`** | `100%` | — | `0` | `9555.2` → **`4296.2`** |
| Grounded JSON | **Overall (60)** | `B_base_grounded_json` | `0.1589` | `0.2708` | `0.1333` | `88.3%` | `88.3%` | `7/60` | `19192.3` |
| Grounded JSON | **Overall (60)** | **`D_qlora_grounded_json`** | **`0.3819`** | **`0.4325`** | **`0.3000`** | `63.3%` | `63.3%` | `22/60` | **`10295.3`** |

> **Đánh đổi đã ghi nhận:** QLoRA pilot tăng mạnh chất lượng trả lời và giảm ~46–47% latency ở cả hai chế độ; tuy nhiên vì dữ liệu SFT chỉ gồm nhãn `answer_level_vi_qa` (không bịa nhãn JSON/citation), `json_valid_rate` ở chế độ `grounded_json` giảm từ `88.3%` xuống `63.3%` (multi-image: `80.0% → 43.3%`).

### 3. Derived features (`nb04` CPU, run `30ad16c1e2eb470a`)

- Kiểm tra chức năng trên `20` clip MSVD-Vi dev: tạo `30` segments (`{1: 13, 2: 5, 3: 1, 4: 1}`), xác nhận `asr_status: "no_audio_stream"` cho `20/20` clip. Không công bố điểm accuracy vì MSVD-Vi không có ground truth temporal/ASR.

## Cấu trúc repository

```text
src/vietmedia/          # Shared AI core dùng chung cho local, Kaggle và Docker sau này
  configuration/        # Schema & ReleaseLock validation
  retrieval/            # SigLIP2 encoder, Vietnamese normalization, BM25, RRF & query routing
  perception/           # Shot detection, adaptive keyframes, OCR/ASR adapters
  grounding/            # Evidence item, claim & citation validation
  qa/                   # Contracts, prompt/parser, Qwen3-VL adapter, QA-S/C0/C1 pipelines
  training/             # QLoRA trainer, multimodal collation, resumable checkpoints
  eval/                 # Retrieval metrics (R@K/MRR/mAP/nDCG) & QA metrics (ANLS/F1/EM)
kaggle/kernels/         # Thin orchestrators (smoke, nb01..nb06-qa) nhúng src/vietmedia qua bundle
scripts/
  kaggle_cli.py         # Điều phối prepare/push/status/logs/collect/verify trên Kaggle
  package_core.py       # Đóng gói deterministic src/vietmedia + SHA-256
  data/                 # audit.py (G0) và prepare_qlora_corpus.py (DATA_GATE)
configs/                # stages.json, datasets.plan.json, models.json, finetune_config.json, releases/release_lock.json
tests/                  # Unit & regression tests (48/48 PASS)
docs/                   # IMPLEMENTATION_SPEC.md, KAGGLE_CLI_RUNBOOK.md
```

## Chạy kiểm thử cục bộ

```powershell
python -m pip install -r requirements-kaggle-cli.txt
python scripts/kaggle_cli.py doctor
python -m unittest discover -s tests -v
ruff check src scripts kaggle tests --select F401,F841,F811,F821
```

## Quy trình Kaggle CLI

```powershell
# Tạo run, kiểm tra dry-run rồi mới push
python scripts/kaggle_cli.py prepare --stage STAGE --owner YOUR_USERNAME --device t4
python scripts/kaggle_cli.py push runs/RUN_ID --dry-run
python scripts/kaggle_cli.py push runs/RUN_ID

# Theo dõi, tải và kiểm tra integrity artifact
python scripts/kaggle_cli.py status runs/RUN_ID --version 1
python scripts/kaggle_cli.py logs runs/RUN_ID --version 1
python scripts/kaggle_cli.py collect runs/RUN_ID --version 1
python scripts/kaggle_cli.py verify runs/RUN_ID --output runs/RUN_ID/output
```

Chi tiết auth, dataset mount và khôi phục lỗi xem tại [docs/KAGGLE_CLI_RUNBOOK.md](docs/KAGGLE_CLI_RUNBOOK.md). Không commit `.env`, API key, `runs/`, `data/` hoặc trọng số model vào Git.
