---
name: curating-prerequisite-graph
description: Use when creating, importing, merging, or cleaning concept nodes, syllabus excerpts, or prerequisite edge CSV files for Vietnamese-English curricula or benchmark datasets like AL-CPL and LectureBank.
---

# Curating Prerequisite Graph

Chuẩn hóa dữ liệu nút khái niệm và cạnh tiên quyết cho **PreGraph Studio**, đảm bảo đồ thị đầu vào sạch và đạt chuẩn **DAG** (Directed Acyclic Graph — không chu trình).

## Data Contract

1. **`data/nodes.csv`** — đủ 7 cột bắt buộc, không để trống `node_id`, `name`, `description`, `syllabus_text`:
   - `node_id` (định danh duy nhất dạng chuỗi ngắn hoặc số nguyên, không trùng lặp)
   - `name` (tên khái niệm rõ ràng)
   - `description` (định nghĩa cô đọng 1–3 câu)
   - `syllabus_text` (trích đoạn giáo trình/đề cương nêu ngữ cảnh học tập)
   - `chapter_order` (số nguyên thứ tự chương/bài từ 1 trở lên)
   - `domain` (nhóm môn học, ví dụ: `programming`, `math`, `database`, `ml_dl`, `cs_en`)
   - `lang` (`vi` hoặc `en`)
2. **`data/edges.csv`** — đủ 2 cột `source_id,target_id`:
   - Quy ước chiều duy nhất: **`source_id` là kiến thức tiên quyết của `target_id`** ($A \to B$).
   - Chỉ nối **tiên quyết sư phạm trực tiếp** (cần học $A$ trước mới hiểu $B$), không nối bừa hai khái niệm chỉ vì "nằm cùng một chương".

## Validation Gate (Bắt buộc)

Sau mọi thao tác tạo mới hoặc chỉnh sửa CSV, chạy ngay lệnh kiểm định:

```bash
python .agents/skills/curating-prerequisite-graph/scripts/validate_dag.py --nodes data/nodes.csv --edges data/edges.csv
```

Chỉ coi là hoàn tất khi script trả về mã thoát `0` (`[PASS]`). Nếu phát hiện chu trình ($A \to \dots \to A$) hoặc cạnh đối xứng ($A \to B$ và $B \to A$), phải rà soát lại chiều sư phạm và chạy lại kiểm định.

## Common Mistakes

| Sai lầm thường gặp | Cách xử lý đúng |
| :--- | :--- |
| Nhầm chiều $B \to A$ (nối ngược từ khái niệm nâng cao về cơ bản) | Đọc lại thành câu: *"`source` phải học trước `target`"* |
| Nối hai khái niệm song song cùng chương thành vòng lặp $A \leftrightarrow B$ | Bỏ cạnh yếu hơn hoặc tách thành nút nền tảng chung $P \to A$, $P \to B$ |
| Để trống `syllabus_text` khi nhập benchmark tiếng Anh (`AL-CPL`) | Trích mô tả ngữ cảnh khóa học hoặc tóm tắt chương học tương ứng |
