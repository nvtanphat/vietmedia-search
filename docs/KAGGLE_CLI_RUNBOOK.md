# Kaggle CLI runbook — bootstrap

## 1. Tài liệu chính thức

Tham chiếu tài liệu Kaggle CLI khi thiết kế controller (19/12/2026):

- https://github.com/Kaggle/kaggle-cli/tree/main/docs
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md
- https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md
- https://pypi.org/project/kaggle/2.2.5/

CLI pin 2.2.5; requirements-kaggle-cli.txt chỉ dành cho máy điều khiển cục bộ. Chưa lock runtime ML trên Kaggle. Python 3.11+ cho controller. Chạy doctor trước để kiểm tra CLI thực có hỗ trợ các subcommand/flags. Không tự nâng version nếu chưa kiểm tra lại.

## 2. Auth và secret

Tạo/đăng nhập tài khoản Kaggle, hoàn tất xác minh nếu Kaggle yêu cầu, kiểm tra quota và điều khoản Internet/GPU. Chạy kaggle auth login hoặc dùng KAGGLE_API_TOKEN theo tài liệu auth. Không truyền token qua command arguments, không đưa credentials vào metadata, source hoặc ZIP. Controller đọc KAGGLE_USERNAME hoặc --owner, không tự load .env.

QA không dùng Gemini API trả phí. Stage `nb01-qa` chạy `Qwen/Qwen3-VL-8B-Instruct` cục bộ trên GPU NVIDIA T4 (Hugging Face Transformers + BitsAndBytes 4-bit NF4, compute dtype `float16`, `sdpa`, batch size 1). Không giả định BF16 hay FlashAttention-2 trên T4.

## 3. Command lifecycle

Controller triển khai tương ứng với lệnh chính thức (ví dụ kernel riêng, version xác nhận là 1):

    kaggle kernels push -p runs/RUN_ID --timeout 600
    kaggle kernels status OWNER/SLUG/1
    kaggle kernels logs OWNER/SLUG/1
    kaggle kernels output OWNER/SLUG/1 -p OUTPUT_DIR

Trong bootstrap, dùng controller scripts/kaggle_cli.py thay cho các ví dụ script dự kiến scripts/kaggle/prepare.py trong đặc tả. Các đường dẫn module, kernel và script triển khai trong đặc tả là kế hoạch tương lai, không phải file đã tồn tại.

--timeout 600 là giới hạn thời lượng thực thi kernel từ xa (10 phút), không phải HTTP upload timeout. Khi triển khai benchmark, chọn timeout phù hợp với shard, quota và giới hạn Kaggle; smoke mặc định 600 giây.

Metadata có kernel_type=script, code_file=entrypoint.py, language=python, is_private=true, enable_gpu bật theo device; enable_internet=false mặc định. GPU T4 thêm --accelerator NvidiaTeslaT4 khi push. Accelerator phụ thuộc quota và cấu hình Kaggle; smoke kiểm tra nvidia-smi thực tế, không chỉ flag.

prepare sinh thư mục runs/RUN_ID với kernel-metadata.json, entrypoint.py và run.json. Slug duy nhất mỗi run, tránh nhầm output từ version khác. Chỉ entrypoint.py là code payload; không giả định push đồng bộ các module tùy ý. Source được đóng vào wrapper single-file và kiểm tra SHA-256. Giữ nguyên các file đã prepare. Mỗi run mới có slug mới; không tái dùng slug khi chưa xác định trạng thái job cũ.

push --dry-run in argv cục bộ; không gửi network request. push thật tạo submission.json trước khi gọi CLI. Nếu timeout/transport failure, kiểm tra kernel trên Kaggle, không tự push lại. status và logs yêu cầu version xác nhận. Khi chưa có version, kiểm tra trang Kaggle hoặc CLI trực tiếp với OWNER/SLUG để đối chiếu; không đoán version.

collect tải vào staging directory mới, xác nhận run_id, stage, source SHA, từng hash file trong manifest và SUCCESS marker. Chỉ promote output khi kiểm tra thành công. Không overwrite kết quả. Lỗi tải/xác minh vẫn giữ thư mục partial để debug. verify kiểm tra lại output offline. Đây là integrity gate, không xác nhận benchmark đúng.

## 4. Contract cho stage tương lai

Stage trong configs/stages.json có state planned; controller từ chối prepare mặc định, trừ khi developer chỉ định --entrypoint cho code đã thực sự viết/review. Không cung cấp placeholder giả tạo metric. Khi cần internet, dùng --internet một cách rõ ràng; nếu cần private Kaggle dataset đã được duyệt thì dùng --dataset-source OWNER/SLUG (lặp lại nếu nhiều nguồn).

Một stage script đọc VMS_RUN_ID, VMS_STAGE, VMS_DEVICE, VMS_SOURCE_SHA256, VMS_OUTPUT_DIR. Ghi artifact thực vào /kaggle/working/vms-output; manifest.json gồm schema_version=1, run_id, stage, source_sha256, files (map đường dẫn tương đối → SHA-256). Viết SUCCESS chứa run_id ở cuối, sau khi toàn bộ file cần thiết đã hoàn tất. Không ghi SUCCESS nếu gate script lỗi. Test độc lập metric/gate theo implementation spec, không đồng nhất SUCCESS với việc benchmark đạt ngưỡng.

Lưu ý: wrapper chỉ hỗ trợ entrypoint Python đơn file tối đa 512 KiB. Khi thư viện chung lớn hơn, thiết kế code package versioned trong private dataset được phép, có hash/pin và entrypoint import package. Đây là việc implementation về sau, chưa được code. Không coi local pip dependency là Kaggle runtime dependency.

## 5. Dataset và release dự kiến

G0 tải/audit đúng ba nguồn trong spec, kiểm tra split, media IDs, missing/corrupt media, quyền sử dụng/chia sẻ và external processing, checksum, phiên bản source. Chỉ attach dữ liệu Kaggle đã được cấp quyền. Không đưa raw dataset vào ZIP/Git. Nếu phải tạo private dataset hợp pháp, xem kaggle datasets init/create/version trong tài liệu chính thức; review metadata trước khi upload, không dùng flag public. Mount path thực phải kiểm tra trên Kaggle; không hardcode tên chưa xác minh.

G1 model/API smoke, G2 baseline, G3 ablation trên dev, G4 đánh giá frozen test và release. Không thực hiện các bước này ở repository bootstrap. G5–G6 Docker local sẽ được phát triển sau release G4. Danh sách gate và acceptance criteria chi tiết giữ nguyên trong IMPLEMENTATION_SPEC.md.

## 6. Xử lý lỗi

| Tình huống | Xử lý |
|---|---|
| CLI không chạy | Cài requirements vào venv sạch, chạy doctor; xem version và import error |
| Auth 401/403 | Kiểm tra auth, quyền, xác minh tài khoản, không ghi token vào log |
| Không có GPU / quota | Chạy CPU smoke để kiểm tra hạ tầng; T4 smoke chờ quota, không giả PASS |
| Timeout khi push | Kiểm tra unique slug đã được tạo chưa; không tự gửi lặp |
| Kernel lỗi | Xem logs đúng version; sửa nguồn và prepare run ID mới |
| Output chưa có | Chờ hoàn tất; không tải kết quả phiên bản khác |
| Manifest/hash mismatch | Giữ partial, điều tra run/version/download; không công bố artifact |
| Secret không được cấp | Kiểm tra UI Kaggle và quyền riêng tư; không chèn token vào script |

## 7. Nghiệm thu bootstrap

Local: unit tests pass; script và metadata generate thành công; dry-run không tạo submission marker; artifact integrity test dùng fixture hạ tầng, không dùng dataset AI. Remote: người dùng tự xác thực và chạy CPU smoke; sau đó có thể chạy T4 smoke. Chỉ khi remote run hoàn thành và collect/verify PASS mới xác nhận hạ tầng Kaggle hoạt động trên tài khoản đó.
