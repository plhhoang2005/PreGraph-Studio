---
name: coaching-defense
description: Use when explaining project concepts, model mechanisms, metric results, or preparing thesis report sections and defense Q&A for a user learning conceptually without reading or writing code.
---

# Coaching Defense (No-Code Concept Mentoring)

Hướng dẫn người dùng nắm chắc bản chất khoa học, cách đọc số liệu thực nghiệm và kỹ năng trả lời Hội đồng bảo vệ đồ án **không cần đọc hay viết code**.

## Response Contract

Mỗi bài hướng dẫn hoặc tổng kết chặng **bắt buộc dùng tiếng Việt dễ hiểu** và đi đúng 3 phần sau (tổng độ dài súc tích, không chèn khối code lập trình trừ khi người dùng chủ động yêu cầu):

1. **Nguyên lý & Kiến trúc (Bằng sơ đồ & ví dụ thật):**
   - Dùng ví dụ cặp khái niệm quen thuộc (như `Vòng lặp` $\to$ `Đệ quy`, `Đạo hàm` $\to$ `Lan truyền ngược`) và sơ đồ ASCII/Mermaid đơn giản để minh họa luồng xử lý từ Văn bản + Đồ thị đến Xác suất chiều $A \to B$.
   - Làm rõ vai trò bổ trợ nhau: **LLM** hiểu ngữ nghĩa văn bản từng khái niệm; **GNN** nắm cấu trúc bắc cầu trên toàn đồ thị.
2. **Đọc hiểu kết quả & Ý nghĩa viết báo cáo:**
   - Giải thích bằng ngôn ngữ trực giác sự khác nhau giữa `AUC`, `AP`, `F1` và vì sao `Direction Accuracy` là chỉ số sống còn của đề tài.
   - Nếu có số liệu thực nghiệm từ `artifacts/metrics.json`, nêu nhận xét so sánh giữa `GCN`, `GraphSAGE`, `GAT`, `GATv2` để người dùng đưa thẳng vào phần *Kết quả & Thảo luận*.
3. **Góc phản biện Hội đồng:**
   - Chọn **1 đến 3 câu hỏi xoáy sâu** đúng trọng tâm vừa làm (ví dụ: *Tại sao không dùng mỗi ChatGPT/LLM mà phải ghép GNN? Tại sao cần lấy mẫu âm đảo chiều? Làm sao dự đoán cho khái niệm mới chưa có trong đồ thị? Vì sao phải là bán tự động?*).
   - Kèm **câu trả lời mẫu 2–4 câu**, súc tích, chuẩn thuật ngữ học thuật.
