# COLAB_SETUP_REPORT

Báo cáo kiểm tra cài đặt, xác thực và kiểm thử thực tế Google Colab CLI (`google-colab-cli`), Skill `colab-operator` và Colab MCP Server làm backend GPU bổ sung trên máy local (Windows 11).

- **Ngày kiểm thử:** 2026-12-26 (GMT+7)
- **Môi trường:** Windows 11 Home Single Language (`10.0.26300`, 64-bit), Python `3.12.3`, Git `2.51.2.windows.1`, `uv` / `uvx` `0.12.10`, `agy` (`C:\Users\PC\AppData\Local\agy\bin\agy.exe`).
- **WSL2:** Có sẵn (`docker-desktop`, WSL2), nhưng **không cần dùng** vì `google-colab-cli` chạy native trên Windows.
- **Tương thích Kaggle CLI:** `~/.kaggle/kaggle.json` còn nguyên vẹn, không bị chỉnh sửa hay ảnh hưởng.

## 1. Bảng tổng hợp kết quả

| Thành phần | Trạng thái | Ghi chú kiểm chứng |
|---|---|---|
| **Colab CLI (`google-colab-cli`)** | **PASS** | `v0.8.1` (bản mới nhất), chạy native tại `C:\Users\PC\.local\bin\colab.exe`. |
| **Skill (`colab-operator`)** | **PASS** | Plugin `google-colab` (`v1.0`, `enabled`); Antigravity tự nhận diện `SKILL.md` trong phiên làm việc. |
| **Colab MCP Server (`colab-mcp`)** | **PARTIAL** | Cấu hình `mcp_config.json`, `uvx git+https://github.com/googlecolab/colab-mcp --help` chạy OK, schema `open_colab_browser_connection.json` tồn tại trong `~/.gemini/antigravity/mcp/google-colab_colab-mcp/`. **Chưa kiểm thử live** vì MCP server chưa nạp vào phiên chat hiện tại (cần reload/khởi động lại Antigravity). |
| **Xác thực Google OAuth2** | **PASS** | Đã hoàn tất luồng OAuth2 copy-paste chính thức; token lưu trong Windows Credential Manager (`WinVaultKeyring`), không lưu plaintext. |
| **GPU T4 qua Colab CLI** | **PASS** | Cấp phát thành công `Tesla T4`, chạy PyTorch CUDA, train nhỏ, lưu & tải checkpoint về local và giải phóng GPU sạch. |
| **GPU Free (tài khoản 0 Compute Units)** | **NOT_EVALUATED** | Tài khoản đã xác thực **đã có sẵn `198.86 compute units`** trước khi kiểm thử (không phát sinh mua mới). Runtime T4 tính tốc độ `1.32/hr`. Không thể kết luận từ phiên này về khả năng cấp phát GPU T4 trên tài khoản 0 CU thuần túy. |

## 2. Chi tiết môi trường GPU thực tế & Smoke Test

- **Session test:** `t4-smoke` (`gpu-t4-s-usc1f0-2rd1rbpxja9np | Hardware: T4 | Shape: Standard | Variant: GPU`)
- **Quota trước test:** `Current balance: 198.86 compute units`, `Usage rate: 0.00/hr`, `Active assignments: 0`
- **Quota khi T4 đang chạy:** `Current balance: 198.86 compute units`, `Usage rate: 1.32/hr`, `Active assignments: 1`
- **GPU thực tế (`nvidia-smi`):** `Tesla T4`, `15360 MiB` total (`14913 MiB` free), driver `580.82.07`
- **PyTorch / CUDA:** `torch 2.14.1+cu130`, `cuda_available: True`, `cuda_version: 13.0`, `vram_total_mib: 14912.7`
- **Training thử (MLP 20 epochs trên CUDA, seed=42):**
  - `loss_start`: `2.3339`
  - `loss_end`: `2.0782`
  - `train_time_s`: `0.4539` s
  - `peak_vram_mib`: `17.27 MiB`
- **Checkpoint round-trip:**
  - Remote: `/content/smoke_checkpoint.pt` (`41,207` bytes), xác minh qua `colab ls -s t4-smoke /content`.
  - Local: `smoke_checkpoint.pt` (`41,207` bytes, khớp đúng kích thước) tải qua `colab download`.
- **Log & giải phóng GPU:**
  - `colab log -s t4-smoke -n 10` ghi đầy đủ `session_created`, `EXEC`, `FILE: ls /content`, `FILE: download /content/smoke_checkpoint.pt`.
  - `colab stop -s t4-smoke` -> `Session terminated.`
  - `colab sessions` -> `No active sessions found on server.`
  - `colab usage` sau khi dừng -> `Current balance: 198.86 compute units`, `Usage rate: 0.00/hr`, `Active assignments: 0` (phiên test chạy ~40 giây).

## 3. Đánh giá khả năng tự động hóa training end-to-end

- **Khả thi hoàn toàn qua `colab-cli`** với luồng: `colab new -s <name> --gpu T4` → `colab exec -s <name> -f <script.py>` (hoặc `colab run --gpu T4 <script.py>` tự tạo và tự dọn VM) → `colab download` checkpoint/artifact → `colab log` → `colab stop -s <name>`.
- Trạng thái kernel được giữ xuyên suốt các lệnh `colab exec` cùng session; exit code được truyền đúng theo ngữ nghĩa CPython.
- Phù hợp để làm backend GPU bổ sung song song với `offline/kaggle/cli.py` cho các tác vụ huấn luyện/đánh giá nhanh.

## 4. Giới hạn và hướng xử lý

1. **Xác minh Colab Free (0 CU):** Vì tài khoản vừa đăng nhập có sẵn `198.86 compute units`, nếu cần xác nhận chính sách Colab Free 0 CU, cần thử với một tài khoản 0 CU riêng biệt. Với tài khoản hiện tại, **luôn luôn** chạy `colab stop -s <name>` hoặc dùng `colab run` (tự giải phóng) để tránh tiêu hao Compute Units (`1.32/hr` cho T4).
2. **Colab MCP live test:** Reload hoặc khởi động lại Antigravity để nạp server `google-colab_colab-mcp` vào phiên chat, sau đó gọi thử `open_colab_browser_connection` nếu cần tương tác notebook trực tiếp trên trình duyệt.
3. **OAuth token & bảo mật:** Token OAuth2 được lưu trong Windows Credential Manager (`google-colab-cli` / `oauth_token`), không lưu file plaintext. Không dùng `colab auth` hay `colab drivemount` ở chế độ tự động vì các lệnh đó yêu cầu TTY tương tác.
4. **Ranh giới dự án:** Nếu tích hợp `colab-cli` vào pipeline của VietMedia Search, giữ đúng quy ước tách biệt `apps/` & `src/vietmedia/` khỏi `offline/` và chỉ dùng các model/dataset đã khóa trong `configs/releases/release_lock.json`.
