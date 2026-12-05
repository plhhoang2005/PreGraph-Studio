---
name: building-pregraph-studio
description: Use when building, modifying, or testing the PreGraph Studio Streamlit interface, pairwise concept direction PoC, cold-start concept inference, or semi-automatic PyVis concept map editor.
---

# Building PreGraph Studio

Xây dựng giao diện Streamlit + PyVis cho **PreGraph Studio** với đúng 3 phân hệ chức năng theo yêu cầu đồ án, kết nối trực tiếp với các mô hình GNN và LLM đã lưu ở `artifacts/`.

## 3-Tab Interface Contract

1. **Tab 1 — Thực nghiệm & So sánh 4 Mô hình (`GCN`, `GAT`, `GATv2`, `GraphSAGE`):**
   - Đọc `artifacts/metrics.json`, hiển thị bảng và biểu đồ cột đối chiếu đủ 4 chỉ tiêu (`AUC`, `AP`, `F1`, `Direction Accuracy`).
   - Cho phép chọn mô hình mặc định dùng cho suy luận ở Tab 2 và Tab 3 (ưu tiên đề xuất mô hình có `Direction Accuracy` và `AUC` cao nhất, thường là `GATv2`).
2. **Tab 2 — PoC Dự đoán hướng quan hệ 2 khái niệm:**
   - Cho phép **chọn khái niệm có sẵn** hoặc **nhập mới hoàn toàn** (*Cold-start*: Tên + Mô tả + Giáo trình + Chương).
   - Với khái niệm mới, nối tạm vào Top-3 nút giống nhất (Cosine Similarity trên vector LLM) rồi suy luận hai chiều $P(A \to B)$ và $P(B \to A)$.
   - Hiển thị rõ 3 kết luận theo ngưỡng $\theta$ (mặc định `0.50`):
     - *"A là kiến thức tiên quyết của B"* khi $P(A \to B) \ge \theta$ và $P(A \to B) > P(B \to A)$.
     - *"B là kiến thức tiên quyết của A"* khi ngược lại.
     - *"Không có quan hệ tiên quyết trực tiếp"* khi cả hai $< \theta$.
3. **Tab 3 — Xây dựng Bản đồ Khái niệm Bán tự động (Human-in-the-loop):**
   - **Khởi tạo tập nút:** Chọn theo môn học/miền hoặc thêm khái niệm mới (có thể dán đoạn giáo trình ngắn để tách danh sách khái niệm).
   - **AI Gợi ý tự động:** Nút *"Gợi ý cạnh tiên quyết"* chấm điểm các cặp bằng GNN+LLM, giữ các cạnh $\ge \theta_{\text{suggest}}$ (thanh trượt ngưỡng, mặc định `0.65`) và loại chiều yếu hơn nếu xung đột hai chiều.
   - **Trực quan hóa PyVis:** Cạnh `approved` vẽ **nét liền màu xanh lá**; cạnh `suggested` vẽ **nét đứt màu cam** kèm nhãn `%` độ tin cậy.
   - **Tương tác Giảng viên:** Đủ 4 thao tác trên `st.session_state`: **Duyệt (Approve)**, **Đảo chiều (Reverse)**, **Xóa/Bỏ qua (Reject)**, **Thêm cạnh thủ công**.
   - **Kiểm tra & Xuất:** Nút **Kiểm tra chu trình (DAG Check)** chỉ rõ vòng lặp nếu có; nút tải xuống bản đồ dạng `JSON`, `CSV` và `HTML`.

## Verification Checklist

- Thử đủ 4 ca trên Tab 2: cặp thuận, cặp ngược, 2 khái niệm độc lập, 1 cặp có khái niệm mới nhập tay.
- Thử đủ vòng đời trên Tab 3: Gợi ý → Duyệt → Đảo chiều → Tự thêm cạnh tạo vòng lặp kiểm tra DAG Check → Xuất file.
