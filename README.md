# VietMedia Search — Kaggle-first bootstrap

Vietnamese Multimodal Media Retrieval & Intelligence Platform.

Repository khởi tạo cho một AI Application portfolio. **Chưa triển khai AI application.** Đặc tả v1.4 là nguồn yêu cầu duy nhất: [docs/IMPLEMENTATION_SPEC.md](docs/IMPLEMENTATION_SPEC.md).

## Phạm vi

- Retrieval tiếng Việt: ảnh UIT-OpenViIC, video MSVD-Vi.
- QA tiếng Việt: `Qwen/Qwen3-VL-8B-Instruct` (HF Transformers, BitsAndBytes 4-bit NF4, FP16 trên Kaggle T4), ViInfographicVQA, grounding và citation.
- G0–G4: Kaggle trước; G5–G6: local Docker sau khi đạt gate.
- Hiện tại chỉ có Kaggle CLI controller, metadata, smoke kiểm tra hạ tầng, cấu hình stage và test tooling. Không chứa dataset, model, API key, benchmark result, backend hay frontend.

## Bắt đầu (Windows PowerShell)

Giải nén ZIP, mở terminal trong thư mục vietmedia-search. Dùng Python 3.11 trở lên.

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-kaggle-cli.txt
    python scripts/kaggle_cli.py doctor
    python -m unittest discover -s tests -v

Linux/macOS: dùng python3 -m venv .venv, sau đó source .venv/bin/activate. Các lệnh Python còn lại giống nhau.

Đăng nhập Kaggle theo hướng dẫn chính thức:

    kaggle auth login

Hoặc dùng KAGGLE_API_TOKEN trong biến môi trường phiên terminal. Không lưu token trong repo. Thay YOUR_USERNAME bằng username Kaggle chữ thường.

    python scripts/kaggle_cli.py prepare --stage smoke --owner YOUR_USERNAME
    python scripts/kaggle_cli.py push runs/RUN_ID --dry-run

RUN_ID là thư mục mà lệnh prepare in ra. Kiểm tra dry-run trước khi gửi job thật:

    python scripts/kaggle_cli.py push runs/RUN_ID

Đọc version trả về hoặc xác nhận version trên Kaggle (ví dụ 1). Thay 1 nếu version thực tế khác:

    python scripts/kaggle_cli.py status runs/RUN_ID --version 1
    python scripts/kaggle_cli.py logs runs/RUN_ID --version 1
    python scripts/kaggle_cli.py collect runs/RUN_ID --version 1
    python scripts/kaggle_cli.py verify runs/RUN_ID --output runs/RUN_ID/output

Chỉ collect sau khi Kaggle báo hoàn tất. Smoke GPU T4: tạo một run mới với --device t4. Tuỳ quota/tài khoản, accelerator có thể không khả dụng. Smoke CPU không cần GPU, mạng hay API Gemini.

## Tài liệu và thứ tự phát triển

- [Kế hoạch triển khai v1.4](docs/IMPLEMENTATION_SPEC.md) — đầy đủ kỹ thuật, benchmark và gate.
- [Kaggle CLI runbook](docs/KAGGLE_CLI_RUNBOOK.md) — auth, push, monitor, tải artifact, khôi phục lỗi, dữ liệu/secret.
- [AGENTS.md](AGENTS.md) — quy ước cho coding agent triển khai sau.
- [configs/stages.json](configs/stages.json) — trạng thái thật của từng stage.
- [configs/datasets.plan.json](configs/datasets.plan.json) — dữ liệu dự kiến; chưa cấp quyền phân phối/chưa tải toàn bộ.

Không đánh dấu PASS G0/G1 dựa vào smoke hạ tầng. Không chạy stage benchmark trước khi code stage đó được triển khai và review.
