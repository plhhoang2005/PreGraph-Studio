# Quy trình Gán nhãn & Kiểm định Dữ liệu — PreGraph Studio

Tài liệu này minh bạch hóa nguồn gốc dữ liệu, tiêu chuẩn xác định cạnh tiên quyết và quy trình kiểm định chất lượng nhãn (*Ground Truth Governance*) cho cả hai bộ dữ liệu trong **PreGraph Studio**.

---

## 1. Định nghĩa Quy chuẩn Cạnh Tiên quyết ($A \to B$)

Một cặp khái niệm $(A, B)$ chỉ được gán nhãn tiên quyết có hướng `A -> B` khi thỏa mãn đồng thời **3 tiêu chí sư phạm**:
1. **Điều kiện cần về nhận thức:** Người học cần nắm vững khái niệm $A$ (định nghĩa, công thức hoặc kỹ năng nền tảng) mới có thể tiếp thu hoặc cài đặt chính xác khái niệm $B$.
2. **Tính trực tiếp (Direct Prerequisite):** $A$ là tiền đề trực tiếp hoặc liên môn sát sườn của $B$; tránh nối bừa hai khái niệm chỉ vì nằm cùng một chương học nhưng độc lập nhau (ví dụ: *Ngăn xếp* và *Hàng đợi* không phải tiên quyết của nhau mà cùng phụ thuộc *Danh sách liên kết*).
3. **Tính phi chu trình (Strict DAG):** Tuyệt đối không tồn tại vòng lặp $A \to \dots \to A$.

---

## 2. Nguồn gốc & Kiểm soát Dữ liệu từng Bộ

### A. Bộ dữ liệu CNTT HUTECH (`data/hutech_cntt/`)
- **Phạm vi:** 125 khái niệm, 250 cạnh có hướng trải dài 6 nhóm học phần cốt lõi của Khoa CNTT HUTECH:
  - Toán nền tảng (`MAT104` Toán rời rạc, Đại số tuyến tính, Giải tích, Xác suất Thống kê)
  - Lập trình & Giải thuật (Cơ sở lập trình, `CMP164`, `COS120`)
  - Hướng đối tượng, CNPM & Bảo mật (`CMP167`, CNPM, Lập trình Web, Bảo mật thông tin)
  - Cơ sở dữ liệu (`COS135`, `COS136`, `COS101`)
  - Hệ thống & Mạng (`COS137`, `COS138`, `CMP172`)
  - Trí tuệ nhân tạo, Học máy, Học sâu & GNN
- **Vai trò học thuật:** Đóng vai trò bộ dữ liệu ứng dụng giáo trình tiếng Việt xây dựng theo khung CTĐT và mục lục giáo trình nội bộ Khoa CNTT HUTECH.
- **Phiếu kiểm định chuyên gia (30 cạnh phân tầng):** Để khắc phục tính chủ quan khi biên soạn, trích xuất sẵn **30 cạnh mẫu đại diện đều 6 nhóm môn** tại [hutech_expert_review_sample.csv](hutech_expert_review_sample.csv) để giảng viên chuyên môn đánh dấu đồng thuận (`Dong_Y` / `Dao_Chieu` / `Khong_Lien_Quan`), phục vụ tính chỉ số đồng thuận (*Inter-Annotator Agreement / Cohen's Kappa*) trong báo cáo.

### B. Bộ dữ liệu Chuẩn Quốc tế Yale LectureBank (`data/benchmark_en/`)
- **Nguồn gốc nguyên bản:** Kho dữ liệu công bố chính thức `Yale-LILY/LectureBank` (Li et al., AAAI 2019), gồm 208 khái niệm và 913 cạnh dương thô được gán nhãn bởi chuyên gia NLP/AI.
- **Minh bạch tiền xử lý:**
  - Bộ nhãn thô gốc chứa **12 cặp cạnh đối xứng** hai chiều (ví dụ các cặp khái niệm gần nhau về mặt ứng dụng).
  - Hệ thống áp dụng thuật toán khử đối xứng tất định dựa trên `foundation_score(u) = out_deg(u) - in_deg(u)` để loại đúng **12/913 cạnh (1.31%)**, thu về **901 cạnh DAG sạch** (0 chu trình).
  - Thông tin ngữ cảnh giáo trình (`syllabus_text`) được làm giàu tự động từ danh sách 7.500+ bài giảng đại học (`lecturebank.tsv` và `alldata.tsv`); riêng thông số `chapter_order` (suy từ topo đồ thị) **bị loại bỏ hoàn toàn** khỏi đầu vào đặc trưng của mô hình để ngăn rò rỉ cấu trúc.

---

## 3. Protocol Thực nghiệm Chống rò rỉ (Zero-Leakage & Multi-Seed)

1. **Tách tập cố định theo cạnh:** `Train 70% / Val 15% / Test 15%` trên 5 hạt giống độc lập (`seed = 42, 43, 44, 45, 46`).
2. **Tách biệt kho mẫu âm (Negative Sampling Isolation):**
   - Mẫu âm tập `Train` (50% đảo chiều + 50% ngẫu nhiên) **chỉ kiểm tra loại trừ trên `train_pos`**, tuyệt đối không dùng nhãn `Val`/`Test` trong lúc huấn luyện.
   - Tập `Val` chỉ dùng `train_pos ∪ val_pos` và quyết định ngưỡng phân loại `best_threshold`.
   - Tập `Test` hoàn toàn đứng ngoài mọi bước huấn luyện và tinh chỉnh.
3. **Báo cáo đầy đủ:** Công bố `Mean ± Std` qua 5 lần chạy, tách riêng `AUC (Reversed Negatives)` vs `AUC (Random Negatives)`, kèm bảng **Ablation Study** và **Inductive Cold-Start Holdout (ẩn hoàn toàn 15% nút khái niệm)**.
