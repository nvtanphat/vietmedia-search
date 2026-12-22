# Kaggle CLI Runbook

Điều khiển chạy thực nghiệm từ xa qua [offline/kaggle/cli.py](../offline/kaggle/cli.py) (ghim `kaggle==2.2.5` trong `offline/kaggle/requirements.txt`).

## 1. Auth và bảo mật
- Đăng nhập bằng `kaggle auth login` hoặc biến môi trường `KAGGLE_API_TOKEN`.
- Không truyền token qua CLI arguments; không commit `.env`, `kaggle.json`, `/runs/`, `/data/`, `/releases/`, hay `*.safetensors`.
- Mọi kernel được tạo với `is_private=true`, unique slug `vms-<stage>-<run_id>`, và không bao giờ tự bật public dữ liệu private để vượt lỗi permission.

## 2. Stage Registry
Danh sách stage chính thức nằm tại [configs/stages.json](../configs/stages.json) (`schema_version: 2`). Ví dụ:
- `infra-smoke`: kiểm tra kết nối runtime CPU (không mạng, không dữ liệu).
- `serving-smoke`: kiểm tra end-to-end hai model đã khóa (`SigLIP-2` + `Qwen3-VL-8B`) trên T4.
- `qa-qlora` / `retrieval-ft`: training entrypoints (`offline/kaggle/kernels/training/`).
- `frozen-retrieval-eval` / `frozen-qa-eval`: đánh giá frozen test G4 (`offline/kaggle/kernels/evaluation/`).

## 3. Vòng đời lệnh
```powershell
python offline/kaggle/cli.py plan
python offline/kaggle/cli.py doctor
python offline/kaggle/cli.py prepare --stage <stage> --owner <username> --device t4 --internet --dataset-source <owner/slug>
python offline/kaggle/cli.py push runs\<run_id> --timeout 21600
python offline/kaggle/cli.py status runs\<run_id> --version 1
python offline/kaggle/cli.py logs runs\<run_id> --version 1
python offline/kaggle/cli.py collect runs\<run_id> --version 1
python offline/kaggle/cli.py resume runs\<prev_run_id> --checkpoint <ckpt_dir> --push
```

- `collect` tải vào thư mục tạm, kiểm tra `manifest.json` (`schema_version` 1/2), `run_id`, `stage`, `source_sha256`, `SUCCESS` marker và SHA-256 từng file trước khi promote.
- `resume` tự động ép `VMS_TRAIN_MODE=exact_resume` và kế thừa entrypoint/dataset/env từ run trước (có alias đọc-only cho đường dẫn lịch sử).
- Kết quả `collect` PASS chỉ xác nhận toàn vẹn artifact, không thay thế benchmark gate.
