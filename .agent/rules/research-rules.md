---
trigger: always_on
description: "Các luật bắt buộc về nghiên cứu khoa học và quy trình thực thi cho dự án QA-AVIS."
---

# Luật Bắt Buộc Trong Quá Trình Nghiên Cứu & Thực Thi (QA-AVIS)

> Nguồn gốc: Trích xuất từ Phần 5 của [research_proposal_and_methodology.md](../../research_proposal_and_methodology.md) và bổ sung các luật thực thi bắt buộc.

---

## Phần A: Những Luật Bắt Buộc Trong Quá Trình Nghiên Cứu (Non-Negotiable Rules)

Đây là các nguyên tắc kỷ luật thép **tuyệt đối không được phá vỡ** để đảm bảo kết quả nghiên cứu có tính khoa học, trung thực, tái lập được (reproducible) và không bị phản biện (reviewer) bác bỏ:

### Luật 1: Chống rò rỉ dữ liệu tuyệt đối (Zero Data Leakage)
- **Cấm** dùng bất kỳ mẫu nào từ tập Test (`V*Bench`, `HRBench`, `MathVista`, `POPE`, `GQA`) để huấn luyện Router hoặc tinh chỉnh siêu tham số (hyperparameters như ngưỡng $\tau$, biên $b_j$).
- **Bắt buộc** chạy kiểm tra trùng lặp ảnh (De-duplication) bằng CLIP cosine similarity (ngưỡng $> 0.95$) giữa tập hiệu chuẩn (Calibration set) và tất cả các tập đánh giá.

### Luật 2: So sánh công bằng tuyệt đối (Strict Apples-to-Apples Comparison)
- Mọi phương pháp (Vanilla, AVIS, FOCUS, QA-AVIS) **bắt buộc** phải chạy trên:
  - Cùng một checkpoint mô hình gốc (ví dụ: cùng `Qwen2.5-VL-3B-Instruct`).
  - Cùng một định dạng Prompt, cùng một bộ trích xuất đáp án (Answer Extractor) và cùng một hàm tính điểm (Metric).
  - Cùng một phần cứng (ví dụ: tất cả đo Latency trên cùng 1 GPU Colab L4, không lấy số Latency từ paper gốc chạy trên A100/L40 để so sánh với số tự chạy trên L4).
- **Cấm** dùng "Logits Matching" cho phương pháp của mình nhưng lại dùng "Open-ended Generation" cho Baseline (như bài báo FOCUS đã chỉ ra lỗi này ở ZoomEye).

### Luật 3: Kiểm soát tính ngẫu nhiên & Khả năng tái lập (Reproducibility)
- **Bắt buộc** cố định `random_seed` (ví dụ: `seed = 42`) cho Python, NumPy, PyTorch (`torch.manual_seed`, `torch.cuda.manual_seed_all`).
- Với chế độ $K=1$, **bắt buộc** dùng Greedy Decoding (`do_sample=False`, `temperature=0`). Với $K>1$, cố định `temperature=0.7, top_p=0.9` trên mọi thí nghiệm.
- Lưu toàn bộ log dự đoán thô (raw outputs, selected $m$, selected $K$, visual tokens used, latency) ra file `.jsonl` cho từng mẫu để có thể kiểm chứng lại bất cứ lúc nào.

### Luật 4: Trung thực về Chi phí Thực tế (No Hidden Compute Overhead)
- Khi báo cáo hiệu năng (FLOPs và Wall-clock Latency), **bắt buộc phải tính gộp toàn bộ chi phí phụ trợ**, bao gồm:
  - Thời gian chạy Vision Encoder.
  - Thời gian chạy Router.
  - Thời gian tính toán KDV pruning hoặc V-V Heatmap + thao tác Crop ảnh trên CPU.
  - Thời gian Prefill (cả lượt 1 và lượt 2 nếu có Zoom) và thời gian Decoding của cả $K$ rollouts.
- Không được chỉ báo cáo "giảm % số token ảnh" mà lờ đi việc tăng độ trễ do phải chạy thêm lượt suy diễn (nhiều paper bị reject vì giảm FLOPs lý thuyết nhưng thời gian chạy thực tế lại chậm hơn Vanilla).

### Luật 5: Định luật "Chứng minh từng mảnh ghép" (Mandatory Ablation)
- Mọi thành phần mới đưa vào kiến trúc (ví dụ: thêm Text vào Router, thêm nhánh Zoom) **phải được chứng minh là có ích bằng thực nghiệm cắt bỏ (Ablation Study)**.
- Nếu một thành phần làm tăng độ phức tạp nhưng chỉ cải thiện Accuracy $< 0.2\%$ hoặc làm tệ đi đường cong Pareto, **phải mạnh dạn loại bỏ**, không cố giữ lại cho "đẹp sơ đồ".

### Luật 6: Quản lý VRAM và Rủi ro Hạ tầng (Colab/Kaggle Survival Rule)
- Luôn gọi `torch.cuda.empty_cache()` và `del past_key_values` sau mỗi mẫu suy diễn để tránh rò rỉ bộ nhớ (VRAM leak) gây crash session sau vài trăm mẫu.
- **Bắt buộc** viết cơ chế **Auto-Resume (Checkpoint theo từng 50 mẫu)**: Lưu kết quả từng batch nhỏ ra Google Drive / Kaggle Output để nếu Colab/Kaggle bị ngắt kết nối (timeout), có thể chạy tiếp ngay từ mẫu bị dừng mà không mất dữ liệu.

---

## Phần B: Luật Thực Thi Bắt Buộc (Mandatory Execution Rules)

### Luật Thực Thi (a): Phase-Gated
- Chỉ làm **từng Gate một** theo đúng thứ tự trong `PROGRESS.md` (Gate 0 → Gate 1 → Gate 2 → Gate 3 → Gate 4).
- Xong Gate nào bắt buộc phải:
  1. Chạy kiểm thử theo tiêu chí nghiệm thu của Gate đó.
  2. Cập nhật trạng thái và điền số liệu thực tế vào `PROGRESS.md`.
  3. **DỪNG lại và chờ người dùng xác nhận** rồi mới được sang Gate tiếp theo.

### Luật Thực Thi (b): Dry-Run First
- Mọi script huấn luyện (`train`) và đánh giá (`eval`) **bắt buộc** phải hỗ trợ cờ `--max_samples 5`.
- **Bắt buộc** chạy qua được bước dry-run với `--max_samples 5` (kiểm tra logic, VRAM, định dạng file log `.jsonl`, không crash/NaN) **trước khi** được phép chạy full.

### Luật Thực Thi (c): No Mocking
- Khi gặp lỗi OOM, thiếu thư viện, lỗi phần cứng/môi trường, hay giá trị `NaN`/`Inf`, **phải báo nguyên văn traceback** cho người dùng.
- **Tuyệt đối không** tự bịa số liệu, không mock kết quả benchmark/thực nghiệm, không dùng kết quả giả để lấp vào `PROGRESS.md` hoặc báo cáo.
