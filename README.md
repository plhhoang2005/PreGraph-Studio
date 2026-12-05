# PreGraph Studio

**PreGraph Studio** — *Hệ thống Dự đoán Quan hệ Tiên quyết Có hướng và Kiến tạo Bản đồ Khái niệm Bán tự động bằng GNN & LLM*.

## Tính năng chính

1. **Đa tổ chức (Data-Driven — Không code cứng):** Tách biệt hoàn toàn mã nguồn khỏi dữ liệu trường học qua [data/datasets.json](data/datasets.json), hỗ trợ chuyển đổi ngay giữa:
   - **CNTT HUTECH** (`data/hutech_cntt/` — 125 khái niệm tiếng Việt, 250 cạnh tiên quyết chuẩn DAG theo khung CTĐT Khoa CNTT HUTECH).
   - **Yale LectureBank** (`data/benchmark_en/` — 208 khái niệm tiếng Anh, 901 cạnh từ benchmark quốc tế ACL 2019).
   - **Tổ chức tùy chỉnh:** Cho phép tải lên `nodes.csv` / `edges.csv` của trường hoặc trung tâm khác trực tiếp trên giao diện kèm kiểm định DAG tự động.
2. **Kiến trúc GNN + LLM Có hướng:**
   - Trích xuất đặc trưng văn bản (Tên, Mô tả, Giáo trình, Thứ tự chương) bằng LLM đa ngôn ngữ cục bộ (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`).
   - Hỗ trợ đủ 4 kiến trúc **GCN**, **GAT**, **GATv2**, **GraphSAGE** với nhánh **Skip Connection**, **Asymmetric Directed Edge Decoder** $[z_A, z_B, z_A - z_B, z_A \odot z_B]$ và **Hard Negative đảo chiều**.
3. **Giao diện Web 3 Tab (`app.py`):**
   - **Tab 1:** Đối sánh 4 mô hình × 4 chỉ tiêu (`AUC`, `AP`, `F1`, `Direction Accuracy`).
   - **Tab 2 (PoC):** Dự đoán hướng quan hệ 2 khái niệm (hỗ trợ khái niệm mới Cold-start qua Top-3 Cosine Bridge).
   - **Tab 3 (Bản đồ Bán tự động):** AI gợi ý cạnh nét đứt cam kèm `%`, giảng viên duyệt/đảo chiều/xóa/thêm tay trên PyVis, kiểm tra chu trình DAG và xuất `JSON` / `CSV` / `HTML`.

## Kết quả Thực nghiệm (Tập Test)

| Bộ dữ liệu | Mô hình | AUC | AP | F1-Score | Direction Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CNTT HUTECH (vi)** | GCN | 0.7812 | 0.8153 | 0.5714 | 0.7895 |
| **CNTT HUTECH (vi)** | GAT | 0.7950 | 0.7271 | **0.8000** | **0.8421** |
| **CNTT HUTECH (vi)** | GATv2 | **0.8109** | **0.8355** | 0.7470 | 0.8158 |
| **CNTT HUTECH (vi)** | GraphSAGE | 0.6967 | 0.7571 | 0.4400 | 0.6842 |
| **Yale LectureBank (en)** | GCN | 0.9444 | 0.9406 | 0.8605 | **0.9338** |
| **Yale LectureBank (en)** | GAT | 0.9460 | 0.9447 | 0.8494 | 0.9265 |
| **Yale LectureBank (en)** | GATv2 | 0.9493 | 0.9507 | **0.8812** | 0.9191 |
| **Yale LectureBank (en)** | GraphSAGE | **0.9576** | **0.9623** | 0.8661 | **0.9338** |

## Hướng dẫn chạy nhanh

```powershell
# 1. Mở giao diện PreGraph Studio
.\.venv\Scripts\streamlit.exe run app.py

# 2. (Tùy chọn) Huấn luyện lại từ đầu & kiểm toán 4x4
.\.venv\Scripts\python.exe src\embedder.py --dataset all
.\.venv\Scripts\python.exe src\train_eval.py --dataset all
.\.venv\Scripts\python.exe .agents\skills\training-directed-gnn\scripts\audit_metrics.py --metrics artifacts\hutech_cntt\metrics.json
```
