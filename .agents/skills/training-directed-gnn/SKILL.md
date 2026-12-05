---
name: training-directed-gnn
description: Use when implementing, training, tuning, or evaluating LLM embeddings and GCN, GAT, GATv2, or GraphSAGE prerequisite prediction models, or when Direction Accuracy is near 0.5 or forward and reverse probabilities match.
---

# Training Directed GNN

Huấn luyện và đánh giá công bằng 4 kiến trúc GNN (`GCN`, `GAT`, `GATv2`, `GraphSAGE`) kết hợp LLM Embedding cho bài toán dự đoán chiều quan hệ tiên quyết $A \to B$.

## Architecture & Training Contract

1. **LLM Node Embedding (`src/embedder.py`):**
   - Dùng `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` chạy local trên văn bản gộp:
     `"Khái niệm: {name}. Mô tả: {description}. Giáo trình: {syllabus_text}"`.
   - Ghép thêm đặc trưng thứ tự chương `chapter_order` đã chuẩn hóa và lưu cache ra `artifacts/`.
2. **Encoder linh hoạt + Skip Connection (`src/models.py`):**
   - Một class `PrerequisiteGNN` thống nhất nhận `encoder_type` trong `{gcn, gat, gatv2, sage}` (`GCNConv`, `GATConv`, `GATv2Conv`, `SAGEConv`).
   - Bắt buộc có nhánh **Skip Connection** ($z_i = \text{GNN}(X, E_{\text{train}})_i + W_{\text{skip}} x_i$) để bảo toàn ngữ nghĩa cho nút ít cạnh hoặc khái niệm mới (Cold-start).
3. **Asymmetric Directed Decoder:**
   - Bắt buộc dùng $h_{A \to B} = [z_A \,\|\, z_B \,\|\, z_A - z_B \,\|\, z_A \odot z_B] \to \text{MLP} \to \text{logit}$.
   - Cấm `dot(z_A, z_B)` hoặc `cosine(z_A, z_B)`.
4. **Chống rò rỉ & Hard Negative Sampling (`src/train_eval.py`):**
   - Cố định `seed = 42`, chia cạnh dương `70% Train / 15% Val / 15% Test`.
   - Chỉ truyền `train_edge_index` vào Encoder; sinh 50% mẫu âm ngẫu nhiên $(A, C)$ và 50% mẫu âm đảo chiều $(B, A)$ không nằm trong $E^+$.
   - Tính đủ 4 chỉ số trên tập Test (`auc`, `ap`, `f1`, `direction_accuracy`) cho cả 4 model, lưu vào `artifacts/metrics.json` kèm cờ `asymmetry_verified: true`.

## Audit Gate (Bắt buộc)

Sau khi huấn luyện xong, chạy ngay lệnh kiểm toán:

```bash
python .agents/skills/training-directed-gnn/scripts/audit_metrics.py --metrics artifacts/metrics.json
```

## Common Mistakes

| Triệu chứng lỗi | Nguyên nhân gốc | Cách sửa |
| :--- | :--- | :--- |
| `Direction Accuracy ≈ 0.50` hoặc $P(A \to B) = P(B \to A)$ | Dùng Decoder đối xứng hoặc thiếu mẫu âm đảo chiều $(B, A)$ | Kiểm tra `cat([z_a, z_b, z_a - z_b, z_a * z_b])` và tỷ lệ 50% Hard Negative |
| `AUC` tập Test cao bất thường (~0.99) nhưng dự đoán ngoài kém | Rò rỉ cạnh Test/Val vào `edge_index` của Message Passing | Chỉ truyền `train_edge_index` khi tính `z` |
