# QA-AVIS Research Progress Tracker

> **Đề tài**: *QA-AVIS: Query-Aware Adaptive Visual Acquisition and Test-Time Reasoning Scaling for Efficient MLLMs*
> **Kế hoạch gốc**: [research_proposal_and_methodology.md](./research_proposal_and_methodology.md)
> **Luật bắt buộc**: [.agent/rules/research-rules.md](./.agent/rules/research-rules.md)
>
> **Quy tắc cập nhật**: Làm tuần tự từng Gate. Hoàn thành Gate nào phải chạy kiểm thử, cập nhật file này bằng **số liệu thật**, rồi **DỪNG chờ xác nhận** trước khi sang Gate kế tiếp.

## Tổng quan trạng thái các Gate

| Gate | Tên Giai đoạn | Trạng thái | Ngày hoàn thành | Xác nhận của người dùng |
| :--- | :--- | :---: | :---: | :---: |
| **Gate 0** | Môi trường & Data | `DONE` | 2026-12-22 | ☐ (chờ xác nhận) |
| **Gate 1** | Vanilla Baseline | `PENDING` | — | ☐ |
| **Gate 2** | Từng module độc lập | `PENDING` | — | ☐ |
| **Gate 3** | Tích hợp QA-AVIS & Dry-run | `PENDING` | — | ☐ |
| **Gate 4** | Full Benchmark & Ablation | `PENDING` | — | ☐ |

---

## Gate 0: Môi trường & Data

**Mục tiêu**: Thiết lập hạ tầng tái lập được trên môi trường mục tiêu (Google Colab L4 24GB / Kaggle 2x T4 32GB hoặc GPU cục bộ), chuẩn bị dữ liệu benchmark & tập hiệu chuẩn (Calibration Set) đảm bảo Zero Data Leakage.

### Checklist công việc
- [x] Thiết lập file cấu hình môi trường & phụ thuộc (`requirements.txt`, `configs/gate0_config.yaml`, `src/prompts.py` — CoT Option A), cố định `seed = 42`.
- [x] Tạo script kiểm tra môi trường, tải & chuẩn hóa dữ liệu, và CLIP de-duplication (`clip-vit-base-patch32`, ngưỡng `> 0.95`) hỗ trợ `--max_samples 5`.
- [x] Tạo notebook Kaggle `QA-AVIS-Gate0` (Accelerator: **GPU T4 x2**, Internet: **ON**) pull code từ GitHub và chạy.
- [x] Xác nhận thông số phần cứng (2x Tesla T4 `sm_75`, 14.562 GB/GPU, CUDA 13.0, PyTorch `2.11.0+cu130`, `transformers 5.20.2`, `float16 + sdpa`).
- [x] Cấu hình đường dẫn tạm (`/tmp/hf_cache`, `/tmp/qa_avis_data`) và output (`/kaggle/working/results/`).
- [x] Kiểm tra tải và khởi chạy thành công backbone chính `Qwen/Qwen2.5-VL-3B-Instruct` (idle VRAM: `3.98 GB` trên `cuda:0`, `3.01 GB` trên `cuda:1`; `device_map="auto"`).
- [x] Tải & chuẩn hóa format cho các tập **Benchmarks đánh giá** (chỉ đọc, cấm dùng để train/tune):
  - [x] `V*Bench` (**191** mẫu — Fine-grained, PNG lossless)
  - [x] `HRBench-4K` (**200** mẫu — Fine-grained, PNG lossless)
  - [x] `POPE` (**500** mẫu — General / Large Object)
  - [x] `GQA` (**500** mẫu — General / Large Object)
  - [x] `MathVista` (`testmini`, **500** mẫu — Reasoning)
- [x] Xây dựng tập **Calibration Set** (**2,000** mẫu thô = 400 × 5 nguồn: `GQA val`, `TextVQA`, `ChartQA`, `A-OKVQA`, `ScienceQA`).
- [x] Chạy script **De-duplication** bằng CLIP (`openai/clip-vit-base-patch32`, ngưỡng `> 0.95`) → loại **17/2,000** mẫu trùng/gần trùng (`gqa_cal: 2`, `aokvqa: 1`, `scienceqa: 14`), còn **1,983** mẫu sạch (`max_sim_before = 0.997511`, `max_sim_after = 0.942597`).
- [x] Chạy dry-run (`--max_samples 5`) pass 100% cho cả 3 script trước khi chạy full.

### Tiêu chí nghiệm thu
- **File output bắt buộc**:
  - `results/gate0_env_info.json` (GPU, VRAM, CUDA, PyTorch, transformers, attention backend, seed).
  - `results/gate0_dataset_manifest.json` (số mẫu mỗi benchmark & calibration set, đường dẫn, hash/version).
  - `results/gate0_dedup_report.json` (kết quả kiểm tra CLIP cosine similarity > 0.95, số mẫu bị loại, max similarity còn lại).
- **Metrics / kiểm chứng cần log**:
  - VRAM khi load model `Qwen2.5-VL-3B-Instruct` ở trạng thái idle.
  - Thời gian load model & forward pass thử 1 ảnh.
  - Xác nhận 0 mẫu test rò rỉ trong Calibration Set.

### Kết quả thực tế (điền sau khi chạy)
| Hạng mục | VRAM (GB) | Latency (s/sample) | Accuracy / Ghi chú |
| :--- | :---: | :---: | :--- |
| Load `Qwen2.5-VL-3B-Instruct` (idle) | `cuda:0: 3.9786` / `cuda:1: 3.0149` (tổng `6.9935`) | `5.896s` (từ cache) / `46.72s` (tải lần đầu) | Backend: `float16 + sdpa` (`flash_attn=false`) |
| Forward pass thử 5 mẫu (`--max_samples 5`) | `cuda:0: 4.2792` / `cuda:1: 3.0493` (peak) | `0.4423s` avg (`1.1395, 0.2984, 0.2651, 0.2557, 0.2528`) | `PASS`, `non_finite_logits: false` |
| Data prep (full, `seed=42`) | — | ~18.5 phút (`vstar_bench` 5m09s, `hrbench_4k` 13m06s PNG) | Test: `1,891` mẫu / Calibration thô: `2,000` mẫu |
| De-duplication CLIP (`> 0.95`, `clip-vit-base-patch32`) | `cuda:0: 0.7563` (peak) | `161.40s` | Loại: **`17 / 2,000`** (`gqa_cal: 2`, `aokvqa: 1`, `scienceqa: 14`) / Còn: **`1,983`** / Max sim: `0.997511` → **`0.942597`** |

---

## Gate 1: Vanilla Baseline

**Mục tiêu**: Xây dựng pipeline đánh giá thống nhất (dùng chung Prompt, Answer Extractor, Metric, Auto-Resume và Raw JSONL logging cho mọi phương pháp sau này) và đo chuẩn **Vanilla Qwen2.5-VL-3B-Instruct (100% token, K=1)** cùng baseline **Down-sample (25% token, K=1)**.

### Checklist công việc
- [ ] Xây dựng module đánh giá thống nhất trong `src/` (Prompt template, Answer Extractor, Metric functions cho `V*Bench`, `HRBench-4K`, `POPE`, `GQA`, `MathVista`).
- [ ] Cài đặt kiểm soát tái lập (Luật 3): `seed = 42` cho Python/NumPy/PyTorch; `do_sample=False, temperature=0` khi `K=1`.
- [ ] Cài đặt quản lý VRAM & Auto-Resume (Luật 6): `del past_key_values`, `torch.cuda.empty_cache()` sau mỗi mẫu; lưu checkpoint mỗi 50 mẫu ra file `.jsonl`.
- [ ] Cài đặt đo thời gian đầy đủ (Luật 4): Vision Encoder, Preprocess, Prefill, Decoding (Wall-clock Latency).
- [ ] Hỗ trợ ước lượng FLOPs (`Estimated FLOPs`) và ghi nhận `Avg. Visual Tokens`.
- [ ] Chạy **dry-run `--max_samples 5`** cho Vanilla Baseline trên tất cả benchmark và kiểm tra schema file `.jsonl`.
- [ ] Chạy full **Vanilla Qwen2.5-VL-3B-Instruct** (100% token, K=1) trên `V*Bench`, `POPE`, `GQA`, `MathVista` (và `HRBench-4K` subset nếu đã chốt).
- [ ] Chạy **dry-run `--max_samples 5`** và full baseline **Down-sample (25% token, K=1)** trên cùng bộ benchmark để làm mốc so sánh.

### Tiêu chí nghiệm thu
- **File output bắt buộc**:
  - `results/gate1_vanilla_<benchmark>.jsonl` (raw output, extracted answer, correctness, visual tokens, latency breakdown, peak VRAM cho từng mẫu).
  - `results/gate1_downsample25_<benchmark>.jsonl`.
  - `results/gate1_summary.json` / `results/gate1_summary.csv` (bảng tổng hợp).
- **Metrics cần log**:
  - `Accuracy (%)`, `Avg. Visual Tokens`, `Peak VRAM (GB)`, `Avg. Latency (s/sample)` (tách Vision / Prefill / Decode), `Estimated FLOPs`.
  - Kiểm tra Auto-Resume chạy lại từ checkpoint mà không chạy lại mẫu đã hoàn tất.

### Kết quả thực tế (điền sau khi chạy)
| Phương pháp | Benchmark | VRAM (GB) | Latency (s/sample) | Accuracy (%) | Avg. Visual Tokens | Est. FLOPs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Vanilla (100%, K=1) | `V*Bench` | — | — | — | — | — |
| Vanilla (100%, K=1) | `HRBench-4K` | — | — | — | — | — |
| Vanilla (100%, K=1) | `POPE` | — | — | — | — | — |
| Vanilla (100%, K=1) | `GQA` | — | — | — | — | — |
| Vanilla (100%, K=1) | `MathVista` | — | — | — | — | — |
| Down-sample (25%, K=1) | `V*Bench` | — | — | — | — | — |
| Down-sample (25%, K=1) | `HRBench-4K` | — | — | — | — | — |
| Down-sample (25%, K=1) | `POPE` | — | — | — | — | — |
| Down-sample (25%, K=1) | `GQA` | — | — | — | — | — |
| Down-sample (25%, K=1) | `MathVista` | — | — | — | — | — |

---

## Gate 2: Từng module độc lập

**Mục tiêu**: Cài đặt và kiểm chứng độc lập từng mảnh ghép cốt lõi: (1) **VCS-Prune (KDV)** chứng minh Gap 1, (2) **VCS-Zoom (Lightweight FOCUS)** chứng minh Gap 2, (3) **Shared-Prefill VRS (`DynamicCache`)**, và (4) **Thu thập dữ liệu hiệu chuẩn & huấn luyện Router** (so sánh Visual-only AVIS vs. Visual+Text QA-AVIS).

### Checklist công việc
- [ ] **Module 2A — VCS-Prune (KDV Pruning $O(N)$)**:
  - [ ] Cài đặt thuật toán KDV Pruning trước LLM prefill.
  - [ ] Chạy dry-run `--max_samples 5`.
  - [ ] Kiểm chứng tỷ lệ cắt 50% và 75% token trên `POPE` và `V*Bench` (mục tiêu: chứng minh bằng số liệu KDV làm giảm mạnh Accuracy trên `V*Bench` → **Gap 1**).
- [ ] **Module 2B — VCS-Zoom (Lightweight FOCUS, training-free)**:
  - [ ] Viết hook trích xuất **Value tensor** từ `past_key_values` ở 50% tầng cuối của `Qwen2.5-VL` (tương thích FlashAttention-2 & SDPA).
  - [ ] Tính cosine similarity giữa token danh từ/mục tiêu trong câu hỏi $Q$ và visual tokens để tạo relevance heatmap $A$, crop Top-1 (tùy chọn Top-2) ROI từ ảnh gốc độ phân giải cao và ghép vào Visual Working Memory.
  - [ ] Chạy dry-run `--max_samples 5`.
  - [ ] Kiểm chứng `FOCUS-repro` (Luôn Zoom, K=1) trên `V*Bench` và `GQA` (mục tiêu: kiểm tra Accuracy tăng trên `V*Bench` và giảm/tăng latency trên `GQA` → **Gap 2**).
- [ ] **Module 2C — Shared-Prefill VRS (`DynamicCache`)**:
  - [ ] Cài đặt cơ chế tính KV-cache 1 lần và nhân bản cho $K \in \{1, 3, 5\}$ rollouts (Majority Voting).
  - [ ] Cố định `temperature=0.7, top_p=0.9` khi `K>1`, `do_sample=False` khi `K=1` (Luật 3).
  - [ ] Chạy dry-run `--max_samples 5` xác minh không OOM và không rò rỉ VRAM khi `K=5`.
- [ ] **Module 2D — Calibration Labeling & Multimodal Pre-Prefill Router**:
  - [ ] Trích xuất đặc trưng $(E_v^{pool}, E_q^{pool})$ trên Calibration Set (1,500–2,000 mẫu đã qua de-dup) và lưu `.pt`.
  - [ ] Chạy suy diễn $K=5$ trên 2 chế độ (Prune vs. Zoom) để gán nhãn: $z^* \in \{0, 1\}$ và $p^* \in [0, 1]$.
  - [ ] Cài đặt script train có `--max_samples 5` và chạy dry-run trước khi train full.
  - [ ] Huấn luyện **Visual-only Predictor (AVIS-repro)** và **Multimodal Pre-Prefill Router (Visual + Text, QA-AVIS, < 2M params)**.
  - [ ] So sánh held-out Predictor Accuracy/AUC giữa Visual-only và Visual+Text (tuyệt đối không đụng vào tập Test — Luật 1).

### Tiêu chí nghiệm thu
- **File output bắt buộc**:
  - `results/gate2_kdv_<ratio>_<benchmark>.jsonl` (`ratio` = 50%, 75%).
  - `results/gate2_focus_<benchmark>.jsonl`.
  - `results/gate2_vrs_dryrun.jsonl` (kiểm chứng Shared-Prefill `K=1, 3, 5`).
  - `results/gate2_calibration_labels.jsonl` & file feature `.pt`.
  - `results/gate2_router_visual_only.pt` & `results/gate2_router_multimodal.pt`.
  - `results/gate2_router_eval.json` (so sánh held-out metrics Visual-only vs. Visual+Text).
- **Metrics cần log**:
  - Accuracy, Peak VRAM, Avg. Latency (bao gồm cả thời gian KDV / V-V Heatmap + CPU Crop theo Luật 4), Avg. Visual Tokens, Held-out Router Accuracy / F1 / AUROC / số tham số / FLOPs Router.

### Kết quả thực tế (điền sau khi chạy)
| Module / Thực nghiệm | Benchmark / Split | VRAM (GB) | Latency (s/sample) | Accuracy (%) | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :--- |
| KDV Prune (50% giữ lại) | `POPE` | — | — | — | — |
| KDV Prune (50% giữ lại) | `V*Bench` | — | — | — | — |
| KDV Prune (25% giữ lại) | `POPE` | — | — | — | — |
| KDV Prune (25% giữ lại) | `V*Bench` | — | — | — | — |
| FOCUS-repro (Luôn Zoom, K=1) | `V*Bench` | — | — | — | — |
| FOCUS-repro (Luôn Zoom, K=1) | `GQA` | — | — | — | — |
| Shared-Prefill VRS (K=3) | Dry-run (5 mẫu) | — | — | — | Verify cache reuse |
| Shared-Prefill VRS (K=5) | Dry-run (5 mẫu) | — | — | — | Verify peak VRAM |
| Router: Visual-only (AVIS) | Held-out Calib | — | — | — | Params: — / AUROC: — |
| Router: Visual+Text (QA-AVIS) | Held-out Calib | — | — | — | Params: — / AUROC: — |

---

## Gate 3: Tích hợp QA-AVIS & Dry-run

**Mục tiêu**: Tích hợp hoàn chỉnh pipeline **QA-AVIS** (Pre-Prefill Router → chọn nhánh `Prune` hoặc `Zoom` + chọn ngân sách `K ∈ {1, 3, 5}` → Shared-Prefill decoding) và baseline **AVIS-repro**; kiểm thử end-to-end với `--max_samples 5` trước khi chạy full benchmark.

### Checklist công việc
- [ ] Tích hợp end-to-end pipeline **QA-AVIS** vào `src/` và script chạy eval vào `scripts/`.
- [ ] Tích hợp cấu hình **AVIS-repro** (KDV + Visual-only Predictor + Shared-Prefill VRS) dùng chung hạ tầng đánh giá (Luật 2).
- [ ] Đảm bảo log chi tiết từng bước thời gian (Luật 4): Vision Encoder + Router + KDV / (V-V Heatmap + CPU Crop) + Prefill (lượt 1 & lượt 2 nếu Zoom) + Decode (`K` rollouts).
- [ ] Đảm bảo log đầy đủ từng mẫu ra `.jsonl` (Luật 3): raw outputs (mọi rollout), majority-voted answer, selected `m` (`Prune`/`Zoom`), selected `K`, visual tokens used, latency breakdown, peak VRAM.
- [ ] Xác minh cơ chế giải phóng VRAM (`del past_key_values`, `torch.cuda.empty_cache()`) và Auto-Resume mỗi 50 mẫu (Luật 6).
- [ ] Chạy **dry-run `--max_samples 5`** cho `QA-AVIS` và `AVIS-repro` trên cả 5 benchmark (`V*Bench`, `HRBench-4K`, `POPE`, `GQA`, `MathVista`).
- [ ] Kiểm tra thủ công output dry-run: không có `NaN`/`Inf`, không lỗi OOM, định tuyến `m` và `K` hoạt động hợp lệ, có đủ thông tin breakdown latency.
- [ ] Kiểm tra lại độ trễ/VRAM dự kiến để ước lượng tổng thời gian chạy Gate 4 (tránh timeout Colab/Kaggle).

### Tiêu chí nghiệm thu
- **File output bắt buộc**:
  - `results/gate3_dryrun_qa_avis_<benchmark>.jsonl` (5 mẫu/benchmark).
  - `results/gate3_dryrun_avis_repro_<benchmark>.jsonl` (5 mẫu/benchmark).
  - `results/gate3_integration_check.json` (tổng hợp trạng thái pass/fail, latency breakdown, peak VRAM, ước lượng thời gian full run Gate 4).
- **Metrics cần log**:
  - Peak VRAM (GB), Avg. Latency (s/sample) kèm breakdown chi tiết, tỉ lệ chọn `Prune`/`Zoom`, phân bố `K`, Accuracy trên 5 mẫu dry-run (chỉ để sanity check, **không** dùng kết luận khoa học).

### Kết quả thực tế (điền sau khi chạy)
| Phương pháp | Benchmark (dry-run, n=5) | Peak VRAM (GB) | Latency (s/sample) | Accuracy (x/5) | Routing (`m` / `K`) & Trạng thái |
| :--- | :--- | :---: | :---: | :---: | :--- |
| AVIS-repro | `V*Bench` | — | — | — | — |
| AVIS-repro | `POPE` | — | — | — | — |
| AVIS-repro | `GQA` | — | — | — | — |
| AVIS-repro | `MathVista` | — | — | — | — |
| QA-AVIS | `V*Bench` | — | — | — | — |
| QA-AVIS | `HRBench-4K` | — | — | — | — |
| QA-AVIS | `POPE` | — | — | — | — |
| QA-AVIS | `GQA` | — | — | — | — |
| QA-AVIS | `MathVista` | — | — | — | — |

---

## Gate 4: Full Benchmark & Ablation

**Mục tiêu**: Chạy thực nghiệm chính trên đầy đủ các benchmark theo nguyên tắc Apples-to-Apples (Luật 2), vẽ biểu đồ **Pareto Front**, thực hiện **Ablation Study** bắt buộc (Luật 5), kiểm chứng tổng quát hóa trên `Qwen2.5-VL-7B` (4-bit), phân tích lỗi và hoàn thiện báo cáo/bài báo IMRaD.

### Checklist công việc
- [ ] **Thực nghiệm chính (Main Benchmarks)** trên cùng backbone `Qwen2.5-VL-3B-Instruct`, cùng prompt/extractor/hardware:
  - [ ] Vanilla Qwen2.5-VL (100% token, K=1) — kế thừa kiểm chứng từ Gate 1.
  - [ ] Down-sample (25% token, K=1) — kế thừa kiểm chứng từ Gate 1.
  - [ ] AVIS-repro (KDV + Visual-only Predictor + VRS).
  - [ ] FOCUS-repro (Luôn Zoom, K=1).
  - [ ] **QA-AVIS (Ours)**.
- [ ] **Ablation Study (Luật 5)** — mọi cấu hình mới phải chạy dry-run `--max_samples 5` trước khi chạy full:
  - [ ] Bỏ Text trong Router (quay về Visual-only / AVIS).
  - [ ] Bỏ nhánh Zoom (chỉ dùng Prune + VRS).
  - [ ] Bỏ nhánh VRS (`K=1` cố định).
  - [ ] Kiểm tra quy tắc loại bỏ thành phần nếu cải thiện Accuracy `< 0.2%` hoặc làm tệ đi đường cong Pareto.
- [ ] **Kiểm chứng tổng quát hóa (Generalization)**:
  - [ ] Dry-run `--max_samples 5` & chạy đánh giá trên `Qwen2.5-VL-7B-Instruct` (4-bit AWQ/NF4).
- [ ] **Biểu đồ & Phân tích lỗi (Error Analysis)**:
  - [ ] Vẽ biểu đồ **Pareto Front**: `Accuracy vs. Normalized FLOPs` và `Accuracy vs. Wall-clock Latency`.
  - [ ] Trực quan hóa định tính: Heatmap V-V pseudo-attention, vùng ROI crop, quyết định `(m, K)` của Router cho câu hỏi dễ vs. khó trên cùng một ảnh.
  - [ ] Phân tích trung thực các trường hợp thất bại (Failure Cases).
- [ ] **Viết báo cáo / bản thảo bài báo (IMRaD)**:
  - [ ] Introduction, Related Work, Methodology, Experiments, Ablations, Limitations.

### Tiêu chí nghiệm thu
- **File output bắt buộc**:
  - `results/gate4_main_<method>_<benchmark>.jsonl` cho toàn bộ 5 phương pháp × 5 benchmark.
  - `results/gate4_ablation_<variant>_<benchmark>.jsonl`.
  - `results/gate4_7b_<method>_<benchmark>.jsonl`.
  - `results/gate4_summary_table.csv` / `.md` (bảng so sánh tổng hợp đầy đủ).
  - `results/figures/` (Pareto Front plots, qualitative heatmap/ROI visualizations).
  - Báo cáo phân tích lỗi & bản thảo IMRaD.
- **Metrics cần log**:
  - `Accuracy (%)`, `Peak VRAM (GB)`, `Wall-clock Latency (s/sample)` (tính đủ overhead theo Luật 4), `Avg. Visual Tokens`, `Normalized FLOPs`, phân bố quyết định `(m, K)`.

### Kết quả thực tế — Bảng chính (điền sau khi chạy)
| Phương pháp | Benchmark | VRAM (GB) | Latency (s/sample) | Accuracy (%) | Avg. Visual Tokens | Norm. FLOPs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Vanilla (100%, K=1) | `V*Bench` | — | — | — | — | — |
| Down-sample (25%, K=1) | `V*Bench` | — | — | — | — | — |
| AVIS-repro | `V*Bench` | — | — | — | — | — |
| FOCUS-repro | `V*Bench` | — | — | — | — | — |
| **QA-AVIS (Ours)** | `V*Bench` | — | — | — | — | — |
| Vanilla (100%, K=1) | `HRBench-4K` | — | — | — | — | — |
| AVIS-repro | `HRBench-4K` | — | — | — | — | — |
| FOCUS-repro | `HRBench-4K` | — | — | — | — | — |
| **QA-AVIS (Ours)** | `HRBench-4K` | — | — | — | — | — |
| Vanilla (100%, K=1) | `POPE` | — | — | — | — | — |
| AVIS-repro | `POPE` | — | — | — | — | — |
| FOCUS-repro | `POPE` | — | — | — | — | — |
| **QA-AVIS (Ours)** | `POPE` | — | — | — | — | — |
| Vanilla (100%, K=1) | `GQA` | — | — | — | — | — |
| AVIS-repro | `GQA` | — | — | — | — | — |
| FOCUS-repro | `GQA` | — | — | — | — | — |
| **QA-AVIS (Ours)** | `GQA` | — | — | — | — | — |
| Vanilla (100%, K=1) | `MathVista` | — | — | — | — | — |
| AVIS-repro | `MathVista` | — | — | — | — | — |
| FOCUS-repro | `MathVista` | — | — | — | — | — |
| **QA-AVIS (Ours)** | `MathVista` | — | — | — | — | — |

### Kết quả thực tế — Ablation & 7B Generalization (điền sau khi chạy)
| Biến thể / Model | Benchmark | VRAM (GB) | Latency (s/sample) | Accuracy (%) | Delta vs. QA-AVIS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| w/o Text in Router (AVIS) | — | — | — | — | — |
| w/o Zoom (Prune + VRS) | — | — | — | — | — |
| w/o VRS (K=1 cố định) | — | — | — | — | — |
| `Qwen2.5-VL-7B` (4-bit) — Vanilla | — | — | — | — | — |
| `Qwen2.5-VL-7B` (4-bit) — QA-AVIS | — | — | — | — | — |
