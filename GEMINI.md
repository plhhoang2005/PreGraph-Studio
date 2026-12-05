# PreGraph Studio — Workspace Rules

## 1. Định danh & Mục tiêu dự án
- **Tên phần mềm:** **PreGraph Studio** — *Hệ thống Dự đoán Quan hệ Tiên quyết và Kiến tạo Bản đồ Khái niệm Bán tự động bằng GNN & LLM*.
- **Bài toán cốt lõi:** Dự đoán quan hệ tiên quyết có hướng ($A \to B$, nghĩa là *A là kiến thức tiên quyết của B*) trong đồ thị tri thức giáo dục (Text-Attributed Directed Graph).
- **Tech Stack cố định (100% Python Monolith — tối ưu tiến độ 2 ngày):**
  - `PyTorch`, `PyTorch Geometric (PyG)`, `sentence-transformers`, `scikit-learn`, `NetworkX`, `Streamlit`, `PyVis`.
  - Không tách frontend/backend rời (không dùng React/FastAPI riêng) để tránh độ trễ tích hợp.

## 2. Chế độ phối hợp: No-Code Concept Mentoring
- **AI đảm nhiệm 100% kỹ thuật:** Agent tự viết toàn bộ mã nguồn, cài đặt gói, huấn luyện mô hình, kiểm thử, gỡ lỗi và dựng giao diện. Không yêu cầu người dùng đọc, viết hoặc sửa cú pháp code.
- **Đúc kết cuối mỗi chặng (bắt buộc bằng tiếng Việt, không dán khối code trừ khi người dùng hỏi):**
  1. **Nguyên lý & Kiến trúc vừa dựng:** Giải thích trực quan khối vừa làm đóng vai trò gì trong bức tranh chung bằng ví dụ môn học cụ thể.
  2. **Đọc hiểu kết quả / con số thực nghiệm:** Giải thích ý nghĩa các chỉ số hoặc đầu ra thực tế để đưa vào báo cáo.
  3. **Góc phản biện Hội đồng:** Đưa ra 1 câu hỏi giảng viên hay hỏi nhất ở phần đó kèm câu trả lời mẫu ngắn gọn, đúng thuật ngữ chuyên ngành.

## 3. Cấu trúc thư mục chuẩn
- `data/`: Bộ dữ liệu đồ thị khái niệm (`nodes.csv`, `edges.csv`, và dữ liệu benchmark nếu nạp thêm).
- `src/`: Mã nguồn lõi (trích xuất LLM embedding, định nghĩa 4 mô hình GNN, huấn luyện/đánh giá, suy luận cặp & cold-start).
- `app.py`: Giao diện Streamlit của **PreGraph Studio** (3 Tab: Thực nghiệm 4×4, PoC 2 khái niệm, Bản đồ bán tự động).
- `artifacts/`: Vector embedding cache (`*.pt`), trọng số mô hình (`*.pt`) và kết quả đánh giá (`metrics.json`).
- `workflows/`: Kịch bản `run_workflow` điều phối đa tác tử.
- `docs/`: Đặc tả kiến trúc, báo cáo kiểm toán và tài liệu chuẩn bị bảo vệ.

## 4. Chuẩn dữ liệu song ngữ Việt – Anh (`data/`)
- **`data/nodes.csv`** bắt buộc đủ 7 cột: `node_id,name,description,syllabus_text,chapter_order,domain,lang` (với `lang` nhận `vi` hoặc `en`).
- **`data/edges.csv`** bắt buộc đủ 2 cột: `source_id,target_id` — mang nghĩa duy nhất **`source` là kiến thức tiên quyết của `target`** ($A \to B$). Đồ thị chuẩn bắt buộc là **DAG** (Directed Acyclic Graph — không chu trình).

## 5. Chuẩn mô hình & Đánh giá bắt buộc
- **LLM Embedding Local mặc định:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (hỗ trợ đồng thời tiếng Việt và benchmark tiếng Anh `AL-CPL` / `LectureBank`), ghép đủ 4 thành phần đầu vào (`name`, `description`, `syllabus_text`, `chapter_order`) và cache ra `artifacts/`.
- **Kiến trúc GNN:** Hỗ trợ đủ 4 biến thể `GCN`, `GAT`, `GATv2`, `GraphSAGE` với nhánh `Skip Connection` + `Asymmetric Directed Decoder` + `Hard Negative đảo chiều`.
- **Chỉ tiêu đánh giá:** Phải đo và lưu đủ `AUC`, `AP`, `F1`, `Direction Accuracy` trên tập Test cho cả 4 mô hình.
- **Chốt chặn chi tiết:** Tuân thủ nghiêm ngặt toàn bộ 5 quy tắc kiểm toán trong [ml-experiment-guardrails.md](.agents/rules/ml-experiment-guardrails.md).
