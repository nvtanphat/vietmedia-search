# Hướng dẫn triển khai repository

## 1. Quy tắc triển khai VietMedia Search

1. Đọc `docs/IMPLEMENTATION_SPEC.md` (v2.2 + release lock `configs/releases/release_lock.json`) trước khi thay đổi kiến trúc hoặc contract. Nó là source of truth; không mở rộng dataset/task nếu chưa có quyết định mới.
2. Trạng thái hiện tại: AI core G0–G4 đã khóa (`vms-v2.1-g4-locked-fullcorpus-16119`); G5 (`apps/`, `src/vietmedia/`, `deployment/`, `.github/workflows/ci.yml`) đã `READY FOR DEPLOYMENT` với `DeadlineScheduler` (`cost_aware_deadline`), `patch_multiple=32` cho Qwen3-VL, `EvidenceCandidate` bất biến, và `annotated_relevant_sources=None` trong production API; **G6 (live Docker deployment & E2E) chưa chạy/chưa PASS**.
3. Chỉ triển khai theo thứ tự gate G0 → G1 → G2 → G3 → G4 → G5 → G6. Dừng khi fail và báo evidence; không đánh dấu G6 PASS trước khi triển khai thực tế.
4. G0 xác nhận download/decode, split, hash, provenance, quyền sử dụng. Không tự upload dữ liệu chưa được phép hoặc bật public dữ liệu/kernel private.
5. Giữ test frozen; không dựa vào test để chọn prompt, threshold, model, rerank. Metric, protocol, split, seed, model revision, logs, latency, chi phí phải lưu đúng đặc tả. Không gọi kết quả synthetic là benchmark.
6. Hai model duy nhất được khóa trong `configs/releases/release_lock.json`: `google/siglip2-so400m-patch14-384` (Dual LoRA `R2`, `4f mean`) và `Qwen/Qwen3-VL-8B-Instruct` (4-bit NF4, FP16, `FullCorpus_final`, fallback `ExpA_final`). Không dùng API LLM trả phí hay VLM ngoài phạm vi; tuyệt đối không bịa citation khi model thiếu evidence; không ghi API key/secret vào artifact hoặc log.
7. Tách tuyệt đối production (`apps/{api,worker,web}`, `src/vietmedia/`) khỏi offline (`offline/{datasets,training,evaluation,release,kaggle}/`). Production (`apps/` và `src/vietmedia/`) **tuyệt đối không** import `offline/`; `src/vietmedia/` **tuyệt đối không** import ngược `apps/`. Production Docker images (`deployment/Dockerfile.{api,worker}`) không chứa `offline/`. `src/vietmedia/serving/app.py` (`ai-service`) là process duy nhất sở hữu GPU; `api` và `worker-cpu` gọi qua `RemoteAIRuntime`. Qdrant point ID phải scope theo `owner_token = "{job_id}:{attempt}"` (không dùng riêng `attempt`), với PostgreSQL `EmbeddingRef.point_id` là con trỏ authoritative duy nhất. Evaluation dev/frozen phải đi qua `assert_eval_isolation()` fail-closed.
8. Khi hoàn thành implementation từng stage, thêm code và test đúng domain (`tests/unit/{ai,data,infra}/`, `tests/integration/`), cập nhật `configs/stages.json` cùng entrypoint chính xác; không sửa trạng thái chỉ để controller cho chạy. Local run manifest PASS chỉ xác nhận integrity, không thay thế gate chất lượng.
9. Không tự đẩy job training, upload dataset công khai hay phát sinh chi phí ngoài chỉ định người dùng. Không commit credentials, `.env`, `/runs/`, `/data/`, `/releases/`, `node_modules/`, hay `*.safetensors`.

## 2. Quy chuẩn engineering bắt buộc

### 2.1. Naming và clean code

- Tên file/thư mục phải ngắn gọn, chính xác, phản ánh responsibility; Python dùng snake_case, class dùng PascalCase, constant dùng UPPER_SNAKE_CASE. Không dùng tên mơ hồ như final_v2, fix_new, test123, utils2, misc hoặc đặt tên theo lịch sử sửa lỗi.
- Mỗi module có một trách nhiệm rõ ràng. Function ngắn, dễ đọc, có type hints ở interface quan trọng, input/output rõ ràng; tránh nesting sâu, logic trùng lặp, dependency thừa, biến chết, comment kể lại code. Comment giải thích WHY, invariant hoặc trade-off.
- Ưu tiên code đơn giản, dễ test và maintain; không over-engineer bằng abstraction, design pattern, class hoặc dependency chưa cần thiết. Không đánh đổi correctness lấy số dòng ít.
- Khi file dài hoặc có nhiều nhóm trách nhiệm, tách thành module cohesive. Ngưỡng tham khảo: review khi file vượt 300 dòng, function vượt 50 dòng, folder có hơn khoảng 15 file cùng cấp. Đây là tín hiệu review, không phải giới hạn cứng; không chia vụn chỉ để đạt số dòng.
- Dùng formatter/linter và unit test nhất quán khi triển khai code thực; không bỏ qua lỗi chỉ để CI xanh.

### 2.2. Kiến trúc và cây thư mục

- Tổ chức theo domain/responsibility; các phần liên quan nằm cùng package. Tách domain logic, adapter/provider, configuration, evaluation, tests và entrypoint khi cần; giữ dependency direction rõ ràng, tránh circular imports.
- Khi folder phát triển quá nhiều file, gom theo chức năng thành subpackage có tên rõ ràng. Tránh cả folder phẳng khổng lồ lẫn cây thư mục lồng quá sâu, hoặc tạo hàng loạt folder rỗng.
- Giữ source, config, test, docs, scripts và artifact tách biệt; code Kaggle chỉ là orchestration, business logic dùng chung với local/Docker. Không copy cả pipeline giữa các stage.
- Mỗi lần tách/đổi tên module, cập nhật đồng bộ imports, config, entrypoints, tests, README và cây thư mục được mô tả. Không để đường dẫn cũ hỏng hoặc file trùng trách nhiệm.
- Cây thư mục phải dễ duyệt, nhất quán, thể hiện ranh giới kiến trúc; chỉ tạo module/folder khi có nhu cầu thực tế.

### 2.3. Debug bằng root-cause analysis (RCA)

- Không sửa triệu chứng ngay khi thấy một lỗi. Reproduce bằng input, version, config, seed và log thực tế; tạo minimal failing case và xác định expected vs actual.
- Phân tích từ contract và data flow: lineage/input, preprocessing, shape/dtype, ID mapping, split, model/provider, batching, device/resource, concurrency, metric/evaluator và output. Khoanh vùng từng tầng bằng evidence, so sánh baseline đã biết đúng.
- Lập giả thuyết nguyên nhân, thiết kế kiểm tra để loại trừ từng giả thuyết, tìm invariant bị vi phạm. Chỉ kết luận root cause khi dữ liệu kiểm tra đủ hỗ trợ; nếu chưa tái hiện được hoặc chưa xác định chắc, báo rõ.
- Sửa tại tầng sở hữu nguyên nhân, không vá ở tầng downstream để che lỗi. Thêm regression test tái hiện lỗi cũ, test edge cases và chạy lại các test/benchmark bị ảnh hưởng; ghi before/after, root cause, fix và phạm vi ảnh hưởng.
- Không silent fallback, nuốt exception, retry vô hạn, đổi metric/threshold hoặc bỏ sample lỗi để làm kết quả đẹp. Phân biệt lỗi dữ liệu, implementation, môi trường, provider và hạn chế của model.

### 2.4. Research-first, không hardcode theo case

- Trước quyết định kiến trúc, thuật toán, cải thiện chất lượng hoặc debug phức tạp: đọc đặc tả, paper phù hợp, official documentation và implementation/repository tương tự có uy tín. Kiểm tra version, assumption, license, dataset/protocol và khả năng áp dụng cho tiếng Việt/Kaggle.
- Ưu tiên kỹ thuật đã có bằng chứng; ghi nguồn, lý do chọn, baseline, trade-off và kế hoạch đo. Không copy nguyên code trái license, không tuyên bố SOTA/novelty nếu không có benchmark tương đương.
- Không hardcode theo một hoặc hai mẫu sai: không special-case query, media ID, label, answer, keyword, dataset example hoặc điều chỉnh threshold chỉ để pass một lỗi cụ thể. Không nhìn frozen test để tối ưu.
- Tham số thực sự phụ thuộc môi trường, dataset, model, budget hoặc policy phải có config/default hợp lý, validation và provenance; không biến mọi hằng số nội tại thành config. Fixture cố định trong test được phép nếu có mục đích kiểm chứng rõ.
- Giải pháp phải xử lý lớp vấn đề tổng quát; xác nhận bằng nhiều case độc lập, negative/edge cases và dev ablation, rồi đánh giá frozen test theo gate. Không mở rộng scope chỉ vì có paper mới.

### 2.5. Thay thế thay vì chắp vá

- Khi implementation mới tốt hơn và đã đạt tiêu chí correctness, benchmark/gate liên quan, regression, chi phí/tài nguyên và yêu cầu tương thích, chuyển tất cả caller sang bản mới rồi **xóa bản cũ** không còn dùng.
- Xóa dead code, import, config, dependency, wrapper, script, test obsolete và tài liệu lỗi thời đi kèm; giữ regression tests cho behavior còn được yêu cầu. Không giữ legacy_v2, old_backup hoặc hai pipeline đồng chức năng chỉ để phòng hờ.
- Git history/tag và artifact versioned là nơi lưu lịch sử và rollback; không lưu code backup lẫn trong source. Không xóa baseline/reference evaluator bắt buộc theo đặc tả benchmark, migration đang cần hoặc artifact phải lưu để tái lập; các trường hợp đó phải có vai trò rõ ràng và lý do giữ.
- Không thay thế chỉ vì code mới hơn. Nếu chưa chứng minh tốt hơn, giữ baseline ổn định, đánh dấu candidate trong thí nghiệm và chưa promote.

#### 2.6. Definition of done cho mọi thay đổi

- Contract rõ, code sạch, naming và folder structure nhất quán.
- Tests/linters liên quan đã chạy; lỗi được xử lý tại nguyên nhân gốc; không có hack theo sample, leakage hoặc regression chưa giải thích.
- Nếu đổi model/thuật toán: có evidence so sánh theo đúng split, metric, cost/latency và gate; không công bố số liệu chưa chạy.
- Xóa implementation và dependency thừa sau khi migrate; cập nhật docs/config/entrypoint; báo rõ giả định, test chưa chạy và blocker.
- Review diff cuối: không mở rộng scope, không tạo file thừa hoặc duplicate logic, không làm hỏng Kaggle workflow và reproducibility.

## 3. Chính sách kích hoạt Agent Skills (`.agents/skills/`)

Chỉ kích hoạt skill **thực sự liên quan** đến tác vụ hiện tại; không load toàn bộ 6 skills cho mọi task (progressive disclosure). Mỗi skill có file `PROVENANCE.txt` và license gốc:

| Tác vụ | Skill kích hoạt | Ranh giới / Lưu ý |
|---|---|---|
| Bug phức tạp, test fail, behavior bất thường | `systematic-debugging` | Tái hiện và xác định root cause trước khi sửa |
| Nghiên cứu paper, so sánh kỹ thuật / tài liệu | `literature-review` | Không chạy `scripts/generate_schematic*.py` (dùng OpenRouter API trả phí) |
| Kiểm định thiết kế thí nghiệm, leakage, thống kê | `scientific-critical-thinking` | Rà soát bias, confounder, sai lầm thống kê |
| Thiết kế/sửa AI Core, RAG, eval, serving, parity | `production-ai-engineering` | Chỉ đọc `references/*.md` đúng domain đang làm |
| Lệnh Kaggle CLI, dataset, kernel, quota, logs | `kaggle-cli` | GPU workload chạy qua `offline/kaggle/cli.py`; không log API key |
| Trước khi báo hoàn tất / PASS / commit / PR | `verification-before-completion` | Luôn có output kiểm chứng thực tế trước mọi khẳng định |

