# ML Experiment Guardrails — PreGraph Studio

Mọi mã nguồn huấn luyện, đánh giá và suy luận trong `src/` và `app.py` bắt buộc tuân thủ 5 chốt chặn học thuật sau:

## Guardrail 1: Chống rò rỉ dữ liệu (No Data Leakage)
- Chia tập cạnh dương thành `Train (70%) / Val (15%) / Test (15%)` trước khi chạy bất kỳ tầng truyền tin (Message Passing) nào.
- Khi gọi `encoder(x, edge_index)` trong lúc huấn luyện và đánh giá, **`edge_index` truyền vào các tầng GNN chỉ được phép chứa các cạnh thuộc tập `Train`**. Tuyệt đối không đưa cạnh `Val` hoặc `Test` vào cấu trúc đồ thị truyền tin.
- Ngưỡng phân loại tối ưu cho `F1` (nếu tinh chỉnh) chỉ được tìm trên tập `Val`, sau đó cố định áp dụng lên tập `Test`.

## Guardrail 2: Cấm bộ giải mã đối xứng (No Symmetric Decoder)
- Tuyệt đối **không** dùng tích vô hướng `dot(z_a, z_b)`, `cosine_similarity(z_a, z_b)` hoặc phép cộng đối xứng `z_a + z_b` làm đầu ra dự đoán cạnh có hướng, vì làm $P(A \to B) = P(B \to A)$.
- Bắt buộc dùng **Directed Edge Decoder bất đối xứng**:
  $$h_{A \to B} = \text{concat}([z_A,\, z_B,\, z_A - z_B,\, z_A \odot z_B])$$
  rồi đưa $h_{A \to B}$ qua MLP (`Linear -> ReLU -> Dropout -> Linear`) trả về logit hướng $A \to B$.

## Guardrail 3: Lấy mẫu âm cân bằng kèm đảo chiều (Hard Negative Sampling)
- Với mỗi cạnh dương thật $(A, B)$ mang nhãn `1` trong tập Train/Val/Test, bộ sinh mẫu âm bắt buộc tạo đủ 2 loại mẫu nhãn `0` theo tỷ lệ cân bằng:
  1. **50% mẫu âm ngẫu nhiên:** Cặp $(A, C)$ không tồn tại trong toàn bộ tập cạnh dương $E^+$.
  2. **50% mẫu âm đảo chiều (Hard Negative):** Cặp đảo ngược $(B, A)$ mang nhãn `0` (kiểm tra $(B, A) \notin E^+$), nhằm ép bộ giải mã phân biệt hướng tiên quyết thay vì chỉ đo độ gần chủ đề.

## Guardrail 4: Suy luận cho khái niệm mới tinh (Cold-start / Unseen Concepts)
- Với nút mới nhập tay từ giao diện PoC (chưa nằm trong đồ thị gốc):
  1. Mã hóa văn bản nút mới bằng đúng mô hình LLM Embedder đã dùng lúc huấn luyện để tạo vector $x_{\text{new}}$ (kèm đặc trưng `chapter_order` mặc định hoặc người dùng chọn).
  2. Kết hợp nhánh **Skip Connection** ($z_i = \text{GNN}(X, E)_i + W_{\text{skip}} x_i$) trong kiến trúc GNN để nút bậc 0 không bị mất tín hiệu ngữ nghĩa.
  3. Nối tạm nút mới với Top-$K$ ($K=3$) nút trong đồ thị có Cosine Similarity trên $x$ cao nhất và vượt ngưỡng tối thiểu (ví dụ $\ge 0.35$) làm cầu nối ngữ nghĩa tạm thời trước khi chạy qua GNN Encoder và Directed Decoder.

## Guardrail 5: Ma trận đánh giá 4×4 & Tính tái lập (Reproducibility)
- Cố định hạt giống ngẫu nhiên `seed = 42` cho Python, NumPy và PyTorch trước khi chia tập và khởi tạo trọng số.
- Kết quả thực nghiệm bắt buộc lưu tại `artifacts/metrics.json` với đầy đủ 4 khóa mô hình (`GCN`, `GAT`, `GATv2`, `GraphSAGE`), mỗi mô hình phải có đủ 4 chỉ số (`auc`, `ap`, `f1`, `direction_accuracy`) và trường kiểm chứng bất đối xứng `asymmetry_verified: true`.
- Định nghĩa chuẩn `Direction Accuracy` trên tập cạnh dương Test $E_{\text{test}}^+$: tỷ lệ phần trăm các cạnh $(A \to B) \in E_{\text{test}}^+$ thỏa điều kiện $P(A \to B) > P(B \to A)$.
