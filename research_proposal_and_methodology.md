# Phân Tích Chuyên Sâu, Khoảng Trống Nghiên Cứu & Thiết Kế Phương Án: Adaptive Visual Reasoning cho MLLM trên Phần Cứng Giới Hạn

---

## Phần 1: Phân Tích Kỹ Thuật 6 Bài Báo Nền Tảng

Các bài báo được cung cấp đại diện cho bức tranh toàn cảnh về tiến hóa của **Compositional Visual Reasoning (CVR)** và **Efficient Test-Time Scaling** trong các mô hình ngôn ngữ thị giác (VLM/MLLM) từ năm 2023 đến 2026.

### 1.1. Tổng quan so sánh 6 bài báo

| Bài báo | Hội nghị / Năm | Trục tối ưu chính | Phương pháp cốt lõi | Yêu cầu huấn luyện (Training) | Chi phí phần cứng gốc |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V\* (SEAL)** | CVPR 2024 | Active Visual Search | Meta-architecture 2 MLLM (VQA + Search) + Visual Working Memory (VWM) + thuật toán tìm kiếm $V^*$ (kiểu $A^*$). | **Rất nặng**: SFT 387K mẫu (VQA) + 100K steps (Search model). | Multi-GPU A100 |
| **FOCUS** | NeurIPS 2025 | Fine-grained Visual Cropping | **Training-free**. Dùng Cosine Similarity trên **Value-cache** (V-V pseudo-attention) ở các tầng sâu để tạo Object Relevance Map, đề xuất ROI và xếp hạng bằng existence confidence. | **Không cần (Training-free)** | 1x A100 80GB (~132 GPU hours tổng cho mọi benchmark) |
| **VTS-V** | arXiv 2025 | Multi-step Visual Token Scaling & Verification | Mô hình hóa dưới dạng MDP: Reasoner (SFT 315K) gọi 10 công cụ thị giác + Verifier (Multi-step DPO 301K) quyết định dừng sớm (stopping time). | **Rất nặng**: SFT (315K) + Multi-step DPO (301K) + 10 external tools. | 8x NVIDIA A800 |
| **AdaptVision** | arXiv 2026 | Adaptive Visual Acquisition (Coarse-to-Fine) | Bắt đầu với ảnh độ phân giải $1/4$ (25% token). Tự quyết định trả lời ngay hoặc gọi tool crop vùng độ phân giải cao. Huấn luyện bằng RL với thuật toán **DTPO** (Decoupled Turn Policy Optimization). | **Cực nặng**: RL (DTPO) trên framework veRL, $G=16$, batch 512 + GPT-4o làm Judge. | 32x NVIDIA H20 (4 nodes x 8 GPUs) |
| **AVIS** | NeurIPS 2026 | Joint Test-Time Compute Allocation (VCS + VRS) | Kết hợp **VCS** (Key Diversity Visual - KDV pruning $O(N)$, training-free) và **VRS** (Self-Consistency $K$ rollouts với shared-prefill + Difficulty Predictor nhẹ 1D-Conv). | **Siêu nhẹ**: Chỉ train Difficulty Predictor (6 GFLOPs) trên 5,000 mẫu hiệu chuẩn. | 1x NVIDIA L40 48GB |
| **Survey CVR** | arXiv 2026 | Hệ thống hóa & Định hướng | Phân loại 5 giai đoạn CVR (từ Prompt-based đến Unified Agentic VLM). Chỉ ra các lỗ hổng về World Model, Hallucination, Tool Bottleneck và Đánh giá bước trung gian. | N/A (Khảo sát) | N/A |

---

### 1.2. Phân tích sâu: Phương pháp & Lý do áp dụng

1. **V\* (SEAL) — Khởi nguồn của "Tìm kiếm thị giác chủ động"**:
   - **Vấn đề**: Vision Encoder (như CLIP) nén ảnh về $224 \times 224$ hoặc $336 \times 336$, làm mất hoàn toàn chi tiết vật thể nhỏ trong ảnh độ phân giải cao (2K-8K).
   - **Lý do triển khai**: Bắt chước cơ chế nhận thức con người (top-down feature guidance + contextual scene guidance). Nếu không thấy vật thể, LLM dùng kiến thức nền để đoán vị trí (ví dụ: "cốc nước thường ở trên bàn ăn") và chia nhỏ ảnh đệ quy.
2. **FOCUS — Đột phá về tính thực dụng (Training-free & FlashAttention-friendly)**:
   - **Vấn đề**: Các phương pháp cropping trước đó hoặc phải fine-tune (SEAL), hoặc tìm kiếm vét cạn theo cây rất chậm ($DC^2$, ZoomEye), hoặc cần trích xuất ma trận Q-K Attention vốn **không tương thích với FlashAttention** (ViCrop).
   - **Lý do triển khai**: Khai thác **Value features** có sẵn trong KV-cache. Khác với Key features bị nhiễu bởi phép xoay vị trí RoPE (Rotary Positional Embedding), Value features bảo toàn thông tin ngữ nghĩa và tương ứng không gian tốt hơn, cho phép tính bản đồ liên quan $A_i^l = \cos(\hat{x}_i^l, x_j^l)$ chỉ trong 1 Forward Pass mà không phá vỡ FlashAttention.
3. **VTS-V — Chuẩn hóa lý thuyết cho suy luận đa bước**:
   - **Vấn đề**: MLLM tĩnh chỉ mã hóa ảnh 1 lần. Các hệ thống tool-use trước đây thường bị lặp vô hạn hoặc thiếu cơ chế đánh giá chất lượng từng bước.
   - **Lý do triển khai**: Định nghĩa bài toán bằng Markov Decision Process (MDP) và chứng minh bằng lý thuyết Martingale rằng Verifier huấn luyện qua Multi-step DPO đảm bảo thời gian dừng hữu hạn (stopping time) khi độ tăng reward $\Delta r < \epsilon$.
4. **AdaptVision — Chuyển đổi "Thinking with Images" thành "Tối ưu chi phí"**:
   - **Vấn đề**: Các phương pháp nén token tĩnh (FastV, SparseVLM, VisionZip) nén theo tỷ lệ cố định (50%), thiếu linh hoạt. Dùng GRPO chuẩn cho bài toán 2 lượt (Direct Answer vs. Tool Call) bị lỗi gán công trạng mơ hồ (ambiguous credit assignment) và mất cân bằng gradient giữa Tool Tokens và Answer Tokens.
   - **Lý do triển khai**: Đề xuất **DTPO** tách biệt loss và advantage giữa lượt gọi tool ($A_{tool}$) và lượt trả lời ($A_{oc}$), kết hợp Balance Reward và Area Penalty để ép mô hình chỉ crop vùng nhỏ nhất khi thực sự cần.
5. **AVIS — Thống nhất 2 trục tính toán: Nhìn (VCS) và Nghĩ (VRS)**:
   - **Vấn đề**: Các nghiên cứu trước chỉ tối ưu độc lập: hoặc cắt giảm token ảnh (VCS), hoặc tăng số lượng chuỗi suy luận CoT/Self-Consistency (VRS).
   - **Lý do triển khai**: Chứng minh tuyến tính hóa FLOPs dưới cơ chế **Shared-Prefill**:
     $$F(x_i; \theta_i) \approx F_v(I_i) + C_{\mathcal{M}}(\rho_i n_{v,i} + n_{q,i} + K_i T_i)$$
     Nhờ dùng chung KV-cache sau khi cắt tỉa ảnh bằng **KDV** (tốc độ $O(N)$), chi phí chạy thêm $K$ luồng suy luận (rollouts) rất rẻ. Đặc biệt, AVIS khai thác quy luật đường cong chữ U ngược của Self-Consistency: chỉ cấp $K$ lớn cho câu hỏi **khó nhưng có thể giải được** (intermediate solvability), còn quá dễ hoặc quá khó thì chỉ dùng $K=1$.

---

## Phần 2: Các Khoảng Trống Nghiên Cứu (Research Gaps)

Từ việc đối chiếu chéo 6 bài báo (đặc biệt là phần Limitations của từng bài), chúng ta xác định được **4 Research Gaps cốt lõi** có giá trị học thuật cao:

### Gap 1: Sự "mù câu hỏi" (Query-Blindness) trong cả VCS và VRS của AVIS
- **Vấn đề ở VCS (KDV Pruning)**: KDV tính điểm giữ lại token dựa trên độ đa dạng của các Visual Keys ($r_i = -\frac{1}{H}\sum \text{CosSim}(\mu(\hat{K}_h), \hat{k}_{h,i})$). Nó hoàn toàn **không biết câu hỏi $Q$ đang hỏi gì**. Trong ảnh độ phân giải cao (như V\*Bench, HRBench), vật thể nhỏ cần tìm có thể bị KDV cắt bỏ nếu nền ảnh có nhiều chi tiết đa dạng hơn.
- **Vấn đề ở VRS (Difficulty Predictor)**: Bộ dự đoán độ khó của AVIS **chỉ nhận Visual Embeddings** (bỏ qua text câu hỏi $Q$) để tránh phải chạy LLM prefill trước khi chọn $K$. Hệ quả: Cùng một bức ảnh, câu hỏi dễ (*"Ảnh chụp ban ngày hay ban đêm?"*) và câu hỏi khó (*"Con số trên biển báo nhỏ góc trên bên phải là gì?"*) lại bị gán cùng một mức độ khó $\hat{p}(x)$ và cùng ngân sách $K$.

### Gap 2: Thiếu tính thích ứng (Non-Adaptive) và lãng phí trên câu hỏi dễ của FOCUS
- FOCUS luôn mặc định thực hiện quy trình trích xuất mục tiêu $\rightarrow$ tạo relevance map $\rightarrow$ chạy $n_{steps}$ Forward Passes để kiểm tra sự tồn tại của ROI $\rightarrow$ crop.
- Với các câu hỏi tổng quan hoặc vật thể lớn (ví dụ: GQA, POPE, A-OKVQA), việc ép buộc crop không chỉ tốn thêm 5–13 FPs mà còn **làm giảm độ chính xác** (trên GQA với LLaVA-OV, FOCUS làm giảm tới **-10.99%** accuracy do mất ngữ cảnh toàn cục).

### Gap 3: Sự đứt gãy giữa "Nén ngữ cảnh" (Pruning) và "Thu thập chi tiết" (Active Acquisition)
- **AVIS** chỉ biết *cắt bớt* token (down-scaling VCS), không có khả năng *phóng to* (zoom-in) khi ảnh gốc thiếu độ phân giải cho vật thể nhỏ.
- **AdaptVision** có khả năng *phóng to* thích ứng, nhưng lại đòi hỏi huấn luyện RL (DTPO) cực kỳ đắt đỏ (32x H20 GPUs + gọi API GPT-4o liên tục để chấm điểm $R_{crop}$ và $R_{acc}$), hoàn toàn không thể tái lập hoặc mở rộng trong môi trường học thuật ít tài nguyên.

### Gap 4: Thiếu cơ chế đánh giá bước trung gian & chi phí thực tế (Từ Survey CVR)
- Các phương pháp như VTS-V hay AdaptVision phụ thuộc nặng vào huấn luyện phức tạp hoặc nhiều công cụ bên ngoài (10 tools trong VTS-V gây nghẽn VRAM và độ trễ cực lớn). Cần một kiến trúc **Training-free hoặc Lightweight-Routing** tích hợp được cả 3 khả năng: **Nén (Prune) – Phóng to (Zoom) – Suy luận (Scale $K$)** trong một khung thống nhất.

---

## Phần 3: Thiết Kế Phương Án Nghiên Cứu Đề Xuất

### 3.1. Tên đề tài đề xuất
> **QA-AVIS: Query-Aware Adaptive Visual Acquisition and Test-Time Reasoning Scaling for Efficient MLLMs**
*(Tối ưu hóa thích ứng có nhận thức câu hỏi giữa thu thập thị giác và mở rộng suy luận tại thời điểm suy diễn)*

### 3.2. Ý tưởng cốt lõi (Core Idea)
Xây dựng một khung suy diễn (Inference Framework) **nhẹ, không cần fine-tune lại VLM gốc (frozen VLM)**, kết hợp điểm mạnh của **AVIS**, **FOCUS**, và triết lý Coarse-to-Fine của **AdaptVision** để lấp đầy đồng thời Gap 1, 2 và 3:

1. **Multimodal Pre-Prefill Router (Khắc phục Gap 1 - Mù câu hỏi của AVIS)**:
   - Thay vì chỉ dùng Visual Embeddings như AVIS, ta kết hợp **Global Pooled Visual Embeddings** (từ Vision Encoder) và **Text Query Embeddings** (từ lớp Embedding layer của LLM — chỉ là phép tra cứu bảng `nn.Embedding`, tốn $0$ FLOPs của Transformer!).
   - Đưa cặp $(E_v^{pool}, E_q^{pool})$ qua một mạng **Cross-Attention / MLP Router siêu nhẹ** (< 2M tham số, tốn < 0.05% FLOPs) để dự đoán đồng thời 2 quyết định:
     - **Chế độ thị giác (Visual Mode $m \in \{\text{Prune}, \text{Zoom}\}$)**: Câu hỏi này có cần phóng to chi tiết nhỏ hay chỉ cần ngữ cảnh nén?
     - **Ngân sách suy luận (Reasoning Budget $K \in \{1, 3, 5\}$)**: Dựa trên xác suất giải được $\hat{p}(I, Q)$ theo quy luật đường cong chữ U ngược của AVIS.

2. **Nhánh 1 — Query-Aware Prune (Khi $m = \text{Prune}$, câu hỏi tổng quan/vật thể lớn)**:
   - Áp dụng **KDV Pruning** của AVIS ($O(N)$) để cắt bỏ ~70-75% token nền thừa.
   - Chạy **Shared-Prefill** với $K$ rollouts (Majority Voting) để tiết kiệm tối đa FLOPs và giữ ngữ cảnh toàn cục (tránh lỗi giảm -10.99% trên GQA của FOCUS).

3. **Nhánh 2 — Training-Free Active Zoom (Khi $m = \text{Zoom}$, câu hỏi chi tiết nhỏ/OCR/V\*Bench)**:
   - Thay vì phải train RL (DTPO) như AdaptVision hay chạy $n_{steps}$ FPs đắt đỏ như FOCUS:
   - Thực hiện 1 lần Prefill trên ảnh độ phân giải thấp (hoặc ảnh đã nén).
   - Trích xuất trực tiếp **Value-cache (V-V Pseudo-Attention)** từ các tầng sâu (như FOCUS, tương thích 100% FlashAttention) giữa các token danh từ/mục tiêu trong câu hỏi $Q$ và các token ảnh để tạo bản đồ liên quan $A$.
   - Tự động cắt Top-1 (hoặc Top-2) vùng ROI có điểm cao nhất từ ảnh gốc độ phân giải cao, ghép vào ngữ cảnh (Visual Working Memory) và chạy suy luận với ngân sách $K$ (Shared-Prefill).

### 3.3. Thiết kế thực nghiệm tối ưu cho Google Colab L4 (24GB) / Kaggle 2x T4 (32GB)

Để đảm bảo nghiên cứu chạy mượt mà, không bị OOM (Out-of-Memory) và hoàn thành nhanh trong giới hạn thời gian của Colab/Kaggle:

| Thành phần | Lựa chọn tối ưu cho L4 (24GB) / 2x T4 (32GB) | Lý do & Ước lượng tài nguyên |
| :--- | :--- | :--- |
| **Backbone MLLM** | **Chính**: `Qwen2.5-VL-3B-Instruct` (BF16/FP16 ~ 7GB VRAM)<br>**Mở rộng**: `Qwen2.5-VL-7B-Instruct` (4-bit AWQ/NF4 ~ 6.5GB VRAM hoặc FP16 trên 2x T4 với `device_map="auto"`) | Qwen2.5-VL hỗ trợ native dynamic resolution (giống AdaptVision, AVIS, FOCUS). Bản 3B chạy cực nhanh trên L4, để dư VRAM cho KV-cache của $K=5$ rollouts. |
| **Inference Engine** | HuggingFace `transformers` + FlashAttention-2 (trên L4) hoặc PyTorch SDPA (trên T4) + `past_key_values` (Shared-Prefill tự cài đặt bằng `DynamicCache`). | T4 (kiến trúc Turing) không hỗ trợ FlashAttention-2, nhưng **hỗ trợ tốt SDPA**. Việc dùng Value-cache của FOCUS tương thích hoàn toàn với cả SDPA và FA-2. |
| **Huấn luyện Router** | Calibration set: **1,500 – 2,000 mẫu** (trích từ GQA, TextVQA, ChartQA, A-OKVQA, ScienceQA). Train MLP/1D-Conv Router trên CPU/GPU. | Chỉ trích xuất features 1 lần và lưu ra ổ cứng (`.pt`). Train Router chỉ mất **~5–10 phút** trên 1 GPU T4/L4. |
| **Benchmarks đánh giá** | 1. **Fine-grained (Cần Zoom)**: `V*Bench` (191 mẫu), `HRBench-4K` (subset 200-400 mẫu).<br>2. **General / Large Object (Cần Prune)**: `POPE` (500 mẫu), `GQA` (500 mẫu).<br>3. **Reasoning (Cần VRS $K>1$)**: `MathVista` (testmini, 500-1000 mẫu). | Tổng ~2,000 mẫu đánh giá. Với tốc độ ~1-2 giây/mẫu trên L4, toàn bộ bộ đánh giá chạy xong trong **~45–90 phút** cho mỗi cấu hình. |
| **Baselines so sánh** | 1. Vanilla Qwen2.5-VL ($100\%$ token, $K=1$)<br>2. Down-sample ($25\%$ token, $K=1$)<br>3. AVIS-repro (KDV + Visual-only Predictor)<br>4. FOCUS-repro (Luôn Zoom, $K=1$)<br>5. **QA-AVIS (Ours)** | Đảm bảo so sánh công bằng (Apples-to-Apples) trên cùng 1 backbone, cùng 1 môi trường phần cứng và cùng 1 thước đo FLOPs/Latency. |

---

## Phần 4: Quy Trình Nghiên Cứu Chi Tiết (Research Workflow)

Quá trình thực hiện được chia thành **5 Giai đoạn (Milestones)** rõ ràng:

### Giai đoạn 1: Xây dựng Môi trường & Baseline Reproduction (Tuần 1)
1. Thiết lập codebase chuẩn trên GitHub (kết nối với Colab/Kaggle qua git clone + Google Drive / Kaggle Datasets để lưu checkpoint và kết quả).
2. Cài đặt pipeline đánh giá thống nhất cho `Qwen2.5-VL-3B-Instruct` trên 4 benchmark: `V*Bench`, `POPE`, `GQA`, `MathVista`.
3. Chạy và ghi nhận bảng kết quả chuẩn của **Vanilla Baseline** ($\text{Accuracy}$, $\text{Avg. Visual Tokens}$, $\text{Latency (s/sample)}$, $\text{Estimated FLOPs}$).

### Giai đoạn 2: Cài đặt độc lập 2 Module cốt lõi (Tuần 2)
1. **Module VCS-Prune (KDV)**: Cài đặt thuật toán KDV Pruning $O(N)$ trước khi vào LLM prefill. Kiểm chứng độ sụt giảm Accuracy khi cắt 50%, 75% token trên `POPE` và `V*Bench` (chứng minh bằng số liệu rằng KDV làm giảm mạnh Accuracy trên `V*Bench` -> chứng minh **Gap 1**).
2. **Module VCS-Zoom (Lightweight FOCUS)**: Viết hook trích xuất `past_key_values` (Value tensor ở 50% tầng cuối của Qwen2.5-VL), tính cosine similarity với token câu hỏi để tạo heatmap $A$ và crop Top-1 ROI. Kiểm chứng trên `V*Bench` (Accuracy tăng vọt) và `GQA` (Accuracy giảm/Latency tăng -> chứng minh **Gap 2**).

### Giai đoạn 3: Thu thập Dữ liệu Hiệu chuẩn & Huấn luyện Query-Aware Router (Tuần 3)
1. Chọn 1,500 mẫu đa dạng từ tập train/val (đảm bảo **không trùng lặp** với tập test bằng cách lọc CLIP embedding cosine similarity $> 0.95$ như AVIS).
2. Chạy suy diễn $K=5$ lần trên 2 chế độ (Prune vs. Zoom) để gán nhãn:
   - Nhãn $z^* \in \{0, 1\}$: Zoom có giúp trả lời đúng khi Prune sai không?
   - Nhãn $p^* \in [0, 1]$: Tỷ lệ trả lời đúng trong $K=5$ rollouts.
3. Huấn luyện **Multimodal Pre-Prefill Router** (Visual + Text Embedding). So sánh độ chính xác dự đoán (Held-out Predictor Accuracy) giữa **Visual-only (AVIS)** và **Visual+Text (Ours)**.

### Giai đoạn 4: Tích hợp Hệ thống & Chạy Thực nghiệm Chính (Tuần 4)
1. Tích hợp hoàn chỉnh pipeline **QA-AVIS** với cơ chế **Shared-Prefill** (tính KV-cache 1 lần, nhân bản cho $K$ rollouts để decode song song theo batch).
2. Chạy đánh giá toàn diện trên cả 4-5 benchmark, vẽ biểu đồ **Pareto Front** (Accuracy vs. Normalized FLOPs và Accuracy vs. Wall-clock Latency).
3. Chạy **Ablation Study** (Nghiên cứu cắt bỏ):
   - Bỏ thành phần Text trong Router (quay về AVIS).
   - Bỏ nhánh Zoom (chỉ dùng Prune + VRS).
   - Bỏ nhánh VRS ($K=1$ cố định).
   - So sánh trên mô hình lớn hơn (`Qwen2.5-VL-7B` 4-bit) để chứng minh tính tổng quát.

### Giai đoạn 5: Phân tích Lỗi (Error Analysis) & Viết Báo cáo/Paper (Tuần 5)
1. Trực quan hóa (Qualitative Visualization): Vẽ các ví dụ Heatmap của FOCUS, vùng được crop, và quyết định $(m, K)$ của Router cho câu hỏi dễ vs. khó trên cùng 1 ảnh.
2. Phân tích các trường hợp thất bại (Failure Cases) một cách trung thực.
3. Viết bài báo theo cấu trúc chuẩn (IMRaD: Introduction, Related Work, Methodology, Experiments, Ablations, Limitations).

---

## Phần 5: Những Luật Bắt Buộc Trong Quá Trình Nghiên Cứu (Non-Negotiable Rules)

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