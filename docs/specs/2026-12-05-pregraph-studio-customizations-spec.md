# Đặc tả kiến trúc bộ Rules, Skills & Workflows — PreGraph Studio

**Ngày:** 2026-12-05
**Tên phần mềm:** PreGraph Studio (*Hệ thống Dự đoán Quan hệ Tiên quyết và Kiến tạo Bản đồ Khái niệm Bán tự động bằng GNN & LLM*)
**Định hướng dữ liệu:** Song ngữ Việt – Anh (giáo trình CNTT/AI tiếng Việt tự xây dựng + hỗ trợ nạp benchmark quốc tế `AL-CPL` / `LectureBank`)
**Chế độ phối hợp:** *No-Code Concept Mentoring* (Vừa học vừa làm — Không học code)

---

## 1. Kiến trúc 3 tầng tùy chỉnh Antigravity

| Tầng | Thành phần | Đường dẫn | Vai trò |
| :--- | :--- | :--- | :--- |
| **Tầng 1: Rules** | Quy tắc gốc dự án | `GEMINI.md` | Nạp cố định toàn bộ bất biến: định danh `PreGraph Studio`, tech stack 100% Python Monolith, schema dữ liệu song ngữ, và giao thức *No-Code Concept Mentoring*. |
| **Tầng 1: Rules** | Chốt chặn thực nghiệm | `.agents/rules/ml-experiment-guardrails.md` | Khóa 5 bẫy học thuật nghiêm trọng: chống Data Leakage khi Message Passing, cấm Decoder đối xứng, bắt buộc Hard Negative đảo chiều $(B, A)$, xử lý Cold-start, và ma trận 4 mô hình × 4 chỉ tiêu. |
| **Tầng 2: Skills** | `/curating-prerequisite-graph` | `.agents/skills/curating-prerequisite-graph/` | Quy trình biên soạn/chuẩn hóa dữ liệu nút & cạnh song ngữ, kèm script `validate_dag.py` kiểm định DAG bằng thuật toán DFS 3 màu. |
| **Tầng 2: Skills** | `/training-directed-gnn` | `.agents/skills/training-directed-gnn/` | Hợp đồng kiến trúc `PrerequisiteGNN` (`GCN`, `GAT`, `GATv2`, `GraphSAGE` + Skip Connection + Directed Decoder) và script `audit_metrics.py`. |
| **Tầng 2: Skills** | `/building-pregraph-studio` | `.agents/skills/building-pregraph-studio/` | Quy chuẩn giao diện 3 Tab của `PreGraph Studio` trên Streamlit + PyVis (Dashboard 4×4, PoC dự đoán cặp khái niệm có Cold-start, Bản đồ bán tự động có kiểm tra chu trình). |
| **Tầng 2: Skills** | `/coaching-defense` | `.agents/skills/coaching-defense/` | Giao thức giải thích trực quan không code, đọc hiểu bảng kết quả thực nghiệm và luyện hỏi–đáp phản biện Hội đồng. |
| **Tầng 3: Workflows** | Sinh dữ liệu song ngữ | `workflows/generate_bilingual_graph.py` | Điều phối `run_workflow` gọi song song các subagent biên soạn cụm khái niệm CNTT/AI Việt–Anh, hợp nhất và chạy `validate_dag.py`. |
| **Tầng 3: Workflows** | Kiểm toán & tổng hợp bảo vệ | `workflows/benchmark_and_audit.py` | Điều phối `run_workflow` kiểm toán song song rò rỉ dữ liệu, tính bất đối xứng, ca biên PoC/UI và xuất `docs/audit_report.md`. |

---

## 2. Hợp đồng kỹ thuật xuyên suốt (2 ngày triển khai)

- **Stack thống nhất:** `PyTorch` + `PyTorch Geometric` + `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`) + `NetworkX` + `Streamlit` + `PyVis`.
- **Dữ liệu chuẩn:**
  - `data/nodes.csv`: `node_id,name,description,syllabus_text,chapter_order,domain,lang`
  - `data/edges.csv`: `source_id,target_id` (chiều duy nhất `source -> target`, đồ thị gốc phải là **DAG**).
- **Ma trận đánh giá:** 4 mô hình (`GCN`, `GAT`, `GATv2`, `GraphSAGE`) × 4 chỉ tiêu (`AUC`, `AP`, `F1`, `Direction Accuracy`).
