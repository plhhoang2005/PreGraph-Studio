# PreGraph Studio

**PreGraph Studio** — *Hệ thống Dự đoán Quan hệ Tiên quyết Có hướng và Kiến tạo Bản đồ Khái niệm Bán tự động bằng GNN & Sentence-Embedding Transformer*.

## Tính năng & Kiến trúc cốt lõi

1. **Đa tổ chức (Data-Driven — Không code cứng):** Tách biệt mã nguồn khỏi dữ liệu trường học qua [data/datasets.json](data/datasets.json):
   - **CNTT HUTECH** (`data/hutech_cntt/` — 125 khái niệm tiếng Việt, 250 cạnh tiên quyết chuẩn DAG theo khung CTĐT Khoa CNTT HUTECH).
   - **Yale LectureBank** (`data/benchmark_en/` — 208 khái niệm tiếng Anh, 901 cạnh DAG làm sạch từ 913 cạnh thô của benchmark ACL/AAAI 2019).
   - **Tải lên CSV của tổ chức khác:** Kiểm định cấu trúc & DAG tức thì khi upload; suy luận chuyển giao không cần huấn luyện lại.
2. **Protocol Khoa học Chống rò rỉ (Zero-Leakage, 5 Seeds):**
   - Bộ mã hóa văn bản cục bộ: **Pretrained Multilingual Sentence-Embedding Transformer** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 chiều).
   - Chia cạnh `70% Train / 15% Val / 15% Test` trên **5 hạt giống (`42–46`)**.
   - Tập mẫu âm `Train` (50% đảo chiều + 50% ngẫu nhiên) **chỉ lọc trên nhãn `Train`**, tuyệt đối không dùng nhãn `Val`/`Test`.
   - Hỗ trợ đủ 4 kiến trúc **GCN**, **GAT**, **GATv2**, **GraphSAGE** với nhánh **Skip Connection** và **Asymmetric Directed Edge Decoder** $[z_A, z_B, z_A - z_B, z_A \odot z_B]$.
3. **Giao diện Web 3 Tab (`app.py`) với Hard DAG Gate:**
   - **Tab 1:** Đối sánh 4 mô hình × 4 chỉ tiêu (`Mean ± Std`), phân tích mẫu âm đảo chiều vs ngẫu nhiên, **Ablation Study**, và **Cold-Start Node Holdout (ẩn 15% nút)**.
   - **Tab 2 (PoC):** Dự đoán hướng quan hệ 2 khái niệm (hỗ trợ khái niệm mới Cold-start qua Top-3 Cosine Bridge).
   - **Tab 3 (Bản đồ Bán tự động):** AI gợi ý nét đứt cam kèm điểm tin cậy; **Hard DAG Gate** chặn mọi thao tác duyệt/đảo chiều/thêm tay gây vòng lặp và khóa xuất file chính thức khi chưa đạt DAG.

## Kết quả Thực nghiệm (5 Seeds — `Mean ± Std`, Zero-Leakage)

### 1. Bộ dữ liệu CNTT HUTECH (125 nút, 250 cạnh — Test 38 cạnh/split)

| Mô hình | AUC | AP | F1-Score | Direction Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **GCN** | **0.7516 ± 0.0271** | **0.7274 ± 0.0462** | 0.6537 ± 0.0555 | **0.7421 ± 0.0421** |
| **GAT** | 0.7091 ± 0.0734 | 0.7000 ± 0.0779 | **0.6735 ± 0.0402** | 0.6947 ± 0.1034 |
| **GATv2** | 0.7200 ± 0.0801 | 0.7084 ± 0.0927 | 0.6019 ± 0.0600 | 0.7000 ± 0.0591 |
| **GraphSAGE** | 0.7057 ± 0.0705 | 0.6957 ± 0.0789 | 0.4643 ± 0.0581 | 0.6421 ± 0.0678 |

### 2. Bộ dữ liệu Yale LectureBank (208 nút, 901 cạnh — Test 136 cạnh/split, không dùng `chapter_order`)

| Mô hình | AUC | AP | F1-Score | Direction Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **GCN** | 0.9468 ± 0.0122 | 0.9430 ± 0.0169 | 0.8644 ± 0.0205 | 0.9471 ± 0.0215 |
| **GAT** | 0.9550 ± 0.0107 | 0.9542 ± 0.0088 | 0.8691 ± 0.0236 | **0.9559 ± 0.0267** |
| **GATv2** | 0.9482 ± 0.0141 | 0.9512 ± 0.0147 | 0.8635 ± 0.0167 | 0.9323 ± 0.0248 |
| **GraphSAGE** | **0.9728 ± 0.0041** | **0.9769 ± 0.0035** | **0.8983 ± 0.0110** | 0.9544 ± 0.0072 |

### 3. Ablation Study & Inductive Cold-Start (Ẩn hoàn toàn 15% nút, 5 Seeds)

- **Yale LectureBank (đồ thị mật độ chuẩn):** `GraphSAGE + Transformer` đạt **AUC = 0.9728 ± 0.0041** và **DirAcc = 0.9544 ± 0.0072**, vượt mô hình không dùng đồ thị `LLM-Only (MLP)` (**AUC = 0.9555 ± 0.0143**, **DirAcc = 0.9368 ± 0.0235**) đồng thời giảm độ lệch chuẩn hơn 3 lần.
- **CNTT HUTECH (phân tích shortcut):** `Chapter-Only (MLP)` đạt **AUC = 0.8424 ± 0.0543** trong khi `LLM-Only` đạt **0.7315** và `LLM + GATv2 (No Chapter)` đạt **0.7317**, cho thấy thứ tự chương là tín hiệu mạnh trên giáo trình HUTECH và cần tách bạch trong đánh giá.
- **Inductive Cold-Start (ẩn 15% nút khỏi Train, 5 seeds):** Đạt **AUC = 0.6925 ± 0.0438** / **DirAcc = 0.6909 ± 0.0257** trên HUTECH và **AUC = 0.7918 ± 0.0512** / **DirAcc = 0.7769 ± 0.0669** trên LectureBank.

## Quy trình Gán nhãn & Kiểm định Dữ liệu
Xem [docs/annotation_protocol.md](docs/annotation_protocol.md) và phiếu duyệt mẫu 30 cạnh cho giảng viên tại [docs/hutech_expert_review_sample.csv](docs/hutech_expert_review_sample.csv).

## Hướng dẫn chạy nhanh

```powershell
# 1. Mở giao diện PreGraph Studio
.\.venv\Scripts\streamlit.exe run app.py

# 2. Huấn luyện lại 5 seeds + Ablation + Cold-start & Kiểm toán
.\.venv\Scripts\python.exe src\embedder.py --dataset all
.\.venv\Scripts\python.exe src\train_eval.py --dataset all
.\.venv\Scripts\python.exe .agents\skills\training-directed-gnn\scripts\audit_metrics.py --metrics artifacts\hutech_cntt\metrics.json
.\.venv\Scripts\python.exe .agents\skills\training-directed-gnn\scripts\audit_metrics.py --metrics artifacts\benchmark_en\metrics.json

# 3. Kiểm thử tích hợp PoC, Cold-Start, DAG Gate & PyVis
.\.venv\Scripts\python.exe tests\verify_predictor.py
```
