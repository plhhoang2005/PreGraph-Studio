"""Build the HUTECH Information Technology prerequisite graph dataset (strict DAG)."""

import csv
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data" / "hutech_cntt"

# Format: (node_id, name, description, syllabus_text, chapter_order, domain)
NODES: list[tuple[str, str, str, str, int, str]] = [
    # --- 1. MATH (20 nodes): MAT104 Toán rời rạc, Đại số tuyến tính, Xác suất Thống kê ---
    ("MTH_01", "Logic mệnh đề", "Nghiên cứu chân trị của mệnh đề và các phép toán logic như hội, tuyển, phủ định, kéo theo.", "Học phần MAT104 Toán rời rạc - Chương 1: Cơ sở logic mệnh đề và bảng chân trị.", 1, "math"),
    ("MTH_02", "Logic vị từ và Lượng từ", "Mở rộng logic mệnh đề bằng biến, vị từ và các lượng từ phổ biến, tồn tại.", "Học phần MAT104 Toán rời rạc - Chương 1: Vị từ, lượng từ và quy tắc suy diễn.", 1, "math"),
    ("MTH_03", "Tập hợp và Phép toán tập hợp", "Khái niệm tập hợp, tập con, hợp, giao, hiệu và tích Descartes.", "Học phần MAT104 Toán rời rạc - Chương 2: Lý thuyết tập hợp và biểu đồ Venn.", 1, "math"),
    ("MTH_04", "Ánh xạ và Hàm số", "Quy tắc gán mỗi phần tử tập nguồn với duy nhất một phần tử tập đích, đơn ánh và song ánh.", "Học phần MAT104 Toán rời rạc - Chương 2: Ánh xạ, hàm ngược và hàm hợp.", 2, "math"),
    ("MTH_05", "Quan hệ hai ngôi và Tương đương", "Tính chất phản xạ, đối xứng, bắc cầu và quan hệ thứ tự bộ phận trên tập hợp.", "Học phần MAT104 Toán rời rạc - Chương 2: Quan hệ hai ngôi, bao đóng và phân hoạch.", 2, "math"),
    ("MTH_06", "Đại số Boole và Hàm Boole", "Cấu trúc đại số trên tập nhị phân {0, 1} dùng để tối giản mạch logic.", "Học phần MAT104 Toán rời rạc - Chương 3: Hàm Boole, bìa Karnaugh và cổng logic.", 3, "math"),
    ("MTH_07", "Nguyên lý đếm và Tổ hợp", "Các quy tắc cộng, nhân, hoán vị, chỉnh hợp, tổ hợp và nguyên lý Dirichlet.", "Học phần MAT104 Toán rời rạc - Chương 4: Giải tích tổ hợp và đếm nâng cao.", 3, "math"),
    ("MTH_08", "Quy nạp toán học", "Phương pháp chứng minh mệnh đề đúng với mọi số tự nhiên thông qua bước cơ sở và bước quy nạp.", "Học phần MAT104 Toán rời rạc - Chương 4: Chứng minh quy nạp và định nghĩa truy hồi.", 3, "math"),
    ("MTH_09", "Hệ thức truy hồi", "Phương trình biểu diễn phần tử thứ n của dãy qua các phần tử đứng trước.", "Học phần MAT104 Toán rời rạc - Chương 4: Giải hệ thức truy hồi tuyến tính.", 4, "math"),
    ("MTH_10", "Đồ thị vô hướng và Có hướng", "Mô hình toán học gồm tập đỉnh và tập cạnh biểu diễn quan hệ giữa các đối tượng.", "Học phần MAT104 Toán rời rạc - Chương 5: Khái niệm đồ thị, bậc đỉnh và biểu diễn đồ thị.", 5, "math"),
    ("MTH_11", "Cây và Cây khung", "Đồ thị vô hướng liên thông không chu trình và bài toán tìm cây khung nhỏ nhất.", "Học phần MAT104 Toán rời rạc - Chương 6: Tính chất cây và cây khung cực tiểu.", 5, "math"),
    ("MTH_12", "Vector và Không gian vector", "Đối tượng đại số có độ lớn và hướng, tổ hợp tuyến tính và cơ sở không gian.", "Học phần Đại số tuyến tính - Chương 1: Không gian vector Rn và độc lập tuyến tính.", 2, "math"),
    ("MTH_13", "Ma trận và Phép nhân ma trận", "Bảng số hai chiều biểu diễn biến đổi tuyến tính và hệ phương trình.", "Học phần Đại số tuyến tính - Chương 2: Các phép toán ma trận, chuyển vị và nghịch đảo.", 2, "math"),
    ("MTH_14", "Hệ phương trình tuyến tính", "Giải hệ phương trình bằng phương pháp khử Gauss và ma trận bậc thang.", "Học phần Đại số tuyến tính - Chương 3: Khử Gauss-Jordan và hạng của ma trận.", 3, "math"),
    ("MTH_15", "Trị riêng và Vector riêng", "Các vector chỉ bị co giãn phương qua biến đổi tuyến tính, nền tảng cho phân tích chiều.", "Học phần Đại số tuyến tính - Chương 4: Chéo hóa ma trận và phân rã giá trị kỳ dị SVD.", 4, "math"),
    ("MTH_16", "Đạo hàm và Vi phân", "Tốc độ biến thiên tức thời của hàm một biến và xấp xỉ tuyến tính cục bộ.", "Học phần Giải tích - Chương 2: Đạo hàm, quy tắc dây chuyền và cực trị hàm số.", 2, "math"),
    ("MTH_17", "Đạo hàm riêng và Gradient", "Vector chứa các đạo hàm riêng chỉ hướng tăng nhanh nhất của hàm nhiều biến.", "Học phần Giải tích nhiều biến - Chương 3: Đạo hàm riêng, Gradient và ma trận Jacobian.", 3, "math"),
    ("MTH_18", "Xác suất cơ bản và Xác suất có điều kiện", "Đo lường khả năng xảy ra biến cố và cập nhật xác suất khi biết sự kiện liên quan.", "Học phần Xác suất Thống kê - Chương 1: Không gian mẫu, quy tắc cộng nhân và công thức Bayes.", 3, "math"),
    ("MTH_19", "Biến ngẫu nhiên và Phân phối xác suất", "Hàm gán giá trị số cho kết quả ngẫu nhiên cùng kỳ vọng, phương sai, phân phối chuẩn.", "Học phần Xác suất Thống kê - Chương 2: Phân phối nhị thức, Poisson và phân phối Gauss.", 4, "math"),
    ("MTH_20", "Ước lượng tham số và Kiểm định giả thuyết", "Suy diễn tham số tổng thể từ mẫu dữ liệu, khoảng tin cậy và trị số p-value.", "Học phần Xác suất Thống kê - Chương 4: Ước lượng hợp lý cực đại MLE và kiểm định thống kê.", 5, "math"),

    # --- 2. PROGRAMMING & ALGORITHMS (25 nodes): Cơ sở LT, CMP164, COS120 ---
    ("PRG_01", "Biến và Kiểu dữ liệu cơ bản", "Vùng nhớ đặt tên lưu trữ dữ liệu kiểu số nguyên, số thực, ký tự và luận lý.", "Học phần Cơ sở lập trình - Chương 1: Biến, hằng số, kiểu dữ liệu và phép gán.", 1, "programming"),
    ("PRG_02", "Toán tử và Biểu thức", "Các phép toán số học, so sánh, logic và thứ tự ưu tiên thực thi biểu thức.", "Học phần Cơ sở lập trình - Chương 2: Biểu thức số học, quan hệ và logic.", 1, "programming"),
    ("PRG_03", "Cấu trúc rẽ nhánh if-else và switch", "Điều khiển luồng chương trình thực thi các nhánh lệnh khác nhau theo điều kiện đúng sai.", "Học phần Cơ sở lập trình - Chương 3: Câu lệnh điều kiện và rẽ nhánh lồng nhau.", 2, "programming"),
    ("PRG_04", "Cấu trúc vòng lặp for và while", "Lặp lại khối lệnh nhiều lần cho đến khi điều kiện dừng được thỏa mãn.", "Học phần Cơ sở lập trình - Chương 4: Vòng lặp xác định, không xác định và break/continue.", 2, "programming"),
    ("PRG_05", "Hàm và Truyền tham số", "Chia nhỏ chương trình thành các module tái sử dụng qua tham trị và tham chiếu.", "Học phần CMP164 Kỹ thuật lập trình - Chương 1: Định nghĩa hàm, phạm vi biến và truyền tham số.", 3, "programming"),
    ("PRG_06", "Mảng một chiều và Nhiều chiều", "Cấu trúc lưu trữ liên tiếp các phần tử cùng kiểu trong bộ nhớ truy cập theo chỉ số.", "Học phần CMP164 Kỹ thuật lập trình - Chương 2: Mảng tĩnh, ma trận số và thao tác duyệt mảng.", 3, "programming"),
    ("PRG_07", "Chuỗi ký tự", "Dãy ký tự biểu diễn văn bản và các thao tác cắt ghép, tìm kiếm xâu con.", "Học phần CMP164 Kỹ thuật lập trình - Chương 3: Xử lý chuỗi ký tự và chuẩn hóa văn bản.", 3, "programming"),
    ("PRG_08", "Con trỏ và Quản lý bộ nhớ động", "Biến lưu địa chỉ ô nhớ cho phép cấp phát và giải phóng vùng nhớ linh hoạt khi chạy.", "Học phần CMP164 Kỹ thuật lập trình - Chương 4: Con trỏ, cấp phát động và tránh rò rỉ bộ nhớ.", 4, "programming"),
    ("PRG_09", "Kiểu dữ liệu cấu trúc Struct", "Gom nhóm nhiều trường dữ liệu khác kiểu thành một thực thể logic thống nhất.", "Học phần CMP164 Kỹ thuật lập trình - Chương 5: Struct, mảng cấu trúc và bản ghi dữ liệu.", 4, "programming"),
    ("PRG_10", "Đệ quy và Đệ quy quay lui", "Kỹ thuật hàm tự gọi lại chính nó trên bài toán con nhỏ hơn cùng điều kiện neo dừng.", "Học phần CMP164 Kỹ thuật lập trình - Chương 6: Hàm đệ quy, ngăn xếp lời gọi và quay lui.", 4, "programming"),
    ("PRG_11", "Thao tác đọc ghi tập tin", "Lưu trữ và truy xuất dữ liệu bền vững từ tệp văn bản và tệp nhị phân.", "Học phần CMP164 Kỹ thuật lập trình - Chương 7: Luồng vào ra tập tin text và binary.", 5, "programming"),
    ("PRG_12", "Đánh giá độ phức tạp thuật toán Big-O", "Ước lượng tốc độ tăng trưởng thời gian chạy và bộ nhớ theo kích thước đầu vào n.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật (TS. Nguyễn Thị Hải Bình) - Chương 1: Ký pháp tiệm cận Big-O.", 5, "programming"),
    ("PRG_13", "Thuật toán tìm kiếm tuyến tính và nhị phân", "Tìm vị trí phần tử trên mảng thường O(n) và mảng đã sắp xếp O(log n).", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 2: Tìm kiếm tuần tự và tìm kiếm nhị phân.", 5, "programming"),
    ("PRG_14", "Thuật toán sắp xếp cơ bản", "Các giải thuật sắp xếp đổi chỗ trực tiếp, chọn trực tiếp và chèn trực tiếp O(n^2).", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 2: Bubble Sort, Selection Sort, Insertion Sort.", 5, "programming"),
    ("PRG_15", "Thuật toán sắp xếp nhanh và trộn", "Sắp xếp dựa trên chiến lược chia để trị đạt độ phức tạp trung bình O(n log n).", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 2: Quick Sort và Merge Sort.", 6, "programming"),
    ("PRG_16", "Danh sách liên kết đơn và đôi", "Cấu trúc tuyến tính gồm các nút nối với nhau qua con trỏ thay vì nằm liền kề.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 3: Danh sách liên kết đơn, đôi và vòng.", 6, "programming"),
    ("PRG_17", "Ngăn xếp Stack", "Cấu trúc dữ liệu hoạt động theo nguyên tắc vào sau ra trước LIFO.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 4: Cài đặt Stack bằng mảng và danh sách liên kết.", 6, "programming"),
    ("PRG_18", "Hàng đợi Queue và Hàng đợi ưu tiên", "Cấu trúc dữ liệu vào trước ra trước FIFO và biến thể lấy phần tử ưu tiên cao nhất.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 4: Queue, Deque và Priority Queue.", 6, "programming"),
    ("PRG_19", "Bảng băm Hash Table", "Ánh xạ khóa thành chỉ số mảng qua hàm băm giúp tra cứu trung bình O(1).", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 5: Hàm băm và xử lý đụng độ.", 7, "programming"),
    ("PRG_20", "Cây nhị phân và Phép duyệt cây", "Cấu trúc phân cấp mỗi nút có tối đa hai con cùng các phép duyệt NLR, LNR, LRN.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 6: Khái niệm cây nhị phân và duyệt đệ quy.", 7, "programming"),
    ("PRG_21", "Cây nhị phân tìm kiếm BST", "Cây nhị phân có khóa nút trái nhỏ hơn gốc và khóa nút phải lớn hơn gốc.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 6: Thêm, xóa và tìm kiếm trên BST.", 7, "programming"),
    ("PRG_22", "Cây cân bằng AVL", "Cây BST tự động xoay đơn và xoay kép để giữ chênh lệch chiều cao hai nhánh không quá 1.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 6: Cân bằng cây AVL và độ phức tạp O(log n).", 8, "programming"),
    ("PRG_23", "Biểu diễn đồ thị bằng Ma trận kề và Danh sách kề", "Cài đặt đồ thị trong bộ nhớ máy tính phục vụ bài toán duyệt và tìm đường.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 7: Ma trận kề, danh sách kề và danh sách cạnh.", 8, "programming"),
    ("PRG_24", "Duyệt đồ thị theo chiều rộng BFS và chiều sâu DFS", "Hai chiến lược thăm toàn bộ đỉnh đồ thị sử dụng Hàng đợi hoặc Ngăn xếp/Đệ quy.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 7: Thuật toán BFS, DFS và phát hiện chu trình.", 8, "programming"),
    ("PRG_25", "Thuật toán tìm đường đi ngắn nhất Dijkstra", "Tìm đường đi tổng trọng số nhỏ nhất từ một đỉnh nguồn trên đồ thị có trọng số không âm.", "Học phần COS120 Cấu trúc dữ liệu và giải thuật - Chương 7: Giải thuật Dijkstra và Bellman-Ford.", 9, "programming"),

    # --- 3. OOP, SOFTWARE ENGINEERING & SECURITY (20 nodes): CMP167, CNPM, Web, Bảo mật ---
    ("OOP_01", "Lớp và Đối tượng", "Khuôn mẫu định nghĩa thuộc tính, phương thức và các thực thể cụ thể sinh ra từ khuôn mẫu đó.", "Học phần CMP167 Lập trình hướng đối tượng - Chương 1: Tư duy hướng đối tượng, Class và Object.", 5, "oop_se"),
    ("OOP_02", "Tính đóng gói và Phạm vi truy cập", "Ẩn giấu dữ liệu nội bộ bên trong lớp và kiểm soát truy cập qua public, private, protected.", "Học phần CMP167 Lập trình hướng đối tượng - Chương 2: Encapsulation, Getter/Setter và Constructor.", 5, "oop_se"),
    ("OOP_03", "Tính kế thừa", "Cho phép lớp con tái sử dụng và mở rộng thuộc tính, phương thức từ lớp cha.", "Học phần CMP167 Lập trình hướng đối tượng - Chương 3: Kế thừa đơn, ghi đè phương thức.", 6, "oop_se"),
    ("OOP_04", "Tính đa hình và Giao diện Interface", "Một thông điệp có thể được thực thi theo nhiều cách khác nhau ở các lớp dẫn xuất.", "Học phần CMP167 Lập trình hướng đối tượng - Chương 4: Lớp trừu tượng, Interface và Polymorphism.", 6, "oop_se"),
    ("OOP_05", "Xử lý ngoại lệ Exception Handling", "Cơ chế bắt và xử lý lỗi phát sinh lúc chạy bằng khối try-catch-finally.", "Học phần CMP167 Lập trình hướng đối tượng - Chương 5: Phân cấp ngoại lệ và lập trình an toàn.", 7, "oop_se"),
    ("OOP_06", "Lập trình Generic và Collections", "Tham số hóa kiểu dữ liệu và sử dụng các cấu trúc List, Set, Map chuẩn hóa.", "Học phần CMP167 Lập trình hướng đối tượng - Chương 6: Generic, Iterator và thư viện tập hợp.", 7, "oop_se"),
    ("OOP_07", "Mẫu thiết kế phần mềm Design Patterns", "Các giải pháp kiến trúc tái sử dụng cho bài toán thiết kế OOP như Singleton, Factory, Observer.", "Học phần Lập trình hướng đối tượng nâng cao - Chương 1: Nhóm mẫu khởi tạo, cấu trúc và hành vi.", 8, "oop_se"),
    ("OOP_08", "Nguyên lý thiết kế SOLID", "Năm nguyên tắc hướng đối tượng giúp mã nguồn dễ bảo trì và mở rộng.", "Học phần Công nghệ phần mềm - Chương 2: Thiết kế hướng đối tượng sạch theo chuẩn SOLID.", 8, "oop_se"),
    ("OOP_09", "Mô hình hóa hệ thống UML", "Ngôn ngữ trực quan chuẩn hóa để vẽ Use Case, Class Diagram và Sequence Diagram.", "Học phần Phân tích thiết kế hệ thống - Chương 2: Sơ đồ lớp, trình tự và trạng thái UML.", 8, "oop_se"),
    ("OOP_10", "Quy trình phát triển phần mềm Agile và Scrum", "Quy trình lặp tăng trưởng theo từng Sprint giúp thích ứng nhanh thay đổi yêu cầu.", "Học phần Công nghệ phần mềm - Chương 1: Vòng đời SDLC, Waterfall và khung làm việc Scrum.", 7, "oop_se"),
    ("OOP_11", "Quản lý mã nguồn với Git", "Hệ thống kiểm soát phiên bản phân tán hỗ trợ rẽ nhánh, hợp nhất và cộng tác nhóm.", "Học phần Công nghệ phần mềm - Thực hành: Git commit, branch, merge và Pull Request.", 6, "oop_se"),
    ("OOP_12", "Kiểm thử phần mềm Unit Test và Integration Test", "Kiểm tra tính đúng đắn của từng hàm riêng lẻ và sự phối hợp giữa các module.", "Học phần Đảm bảo chất lượng phần mềm - Chương 3: Kiểm thử hộp đen, hộp trắng và tự động hóa.", 8, "oop_se"),
    ("OOP_13", "Kiến trúc Web Frontend HTML CSS JavaScript", "Bộ ba công nghệ cốt lõi xây dựng giao diện và tương tác phía trình duyệt.", "Học phần Lập trình Web - Chương 1: DOM, bố cục phản hồi và xử lý sự kiện JavaScript.", 6, "oop_se"),
    ("OOP_14", "Thiết kế API RESTful và JSON", "Giao tiếp giữa máy khách và máy chủ qua giao thức HTTP với định dạng dữ liệu JSON.", "Học phần Lập trình Web - Chương 4: Tài nguyên REST, mã trạng thái HTTP và dịch vụ Backend.", 7, "oop_se"),
    ("OOP_15", "Kiến trúc MVC và Framework Web", "Tách ứng dụng thành ba tầng Model, View, Controller để dễ phát triển và kiểm thử.", "Học phần Phát triển ứng dụng Web - Chương 2: Định tuyến, ORM và mẫu kiến trúc MVC.", 8, "oop_se"),
    ("OOP_16", "Mã hóa đối xứng và Bất đối xứng", "Bảo vệ tính bí mật dữ liệu bằng khóa chung AES và cặp khóa công khai-bí mật RSA.", "Học phần Bảo mật thông tin - Chương 2: Mật mã học cổ điển, mã khối và hệ mật khóa công khai.", 8, "oop_se"),
    ("OOP_17", "Hàm băm mật mã và Chữ ký số", "Đảm bảo tính toàn vẹn dữ liệu và xác thực nguồn gốc bằng SHA-256 và chứng thư số.", "Học phần Bảo mật thông tin - Chương 3: Tính kháng va chạm của hàm băm và PKI.", 9, "oop_se"),
    ("OOP_18", "Xác thực và Phân quyền ứng dụng JWT OAuth2", "Kiểm soát danh tính người dùng và quyền truy cập tài nguyên thông qua token an toàn.", "Học phần Bảo mật ứng dụng Web - Chương 4: Cơ chế xác thực phiên, JWT và kiểm soát truy cập RBAC.", 9, "oop_se"),
    ("OOP_19", "Lỗ hổng bảo mật Web OWASP Top 10", "Nhận diện và phòng chống các tấn công phổ biến như SQL Injection, XSS và CSRF.", "Học phần Bảo mật thông tin - Chương 5: Rà soát mã nguồn an toàn theo chuẩn OWASP.", 9, "oop_se"),
    ("OOP_20", "Đóng gói và Triển khai ứng dụng Docker", "Đóng gói phần mềm cùng môi trường phụ thuộc vào container nhẹ chạy đồng nhất mọi nơi.", "Học phần Điện toán đám mây và DevOps - Chương 3: Container hóa với Docker và Docker Compose.", 9, "oop_se"),

    # --- 4. DATABASE (18 nodes): COS135, COS136, COS101 ---
    ("DBS_01", "Tổng quan Hệ cơ sở dữ liệu và DBMS", "Phân biệt dữ liệu, cơ sở dữ liệu và hệ quản trị CSDL cùng kiến trúc 3 mức.", "Học phần COS135 Nhập môn CSDL (ThS. Võ Hoàng Khang) - Chương 1: Giới thiệu hệ cơ sở dữ liệu.", 4, "database"),
    ("DBS_02", "Mô hình Thực thể kết hợp ERD", "Biểu diễn trực quan các tập thực thể, thuộc tính và mối liên kết bản số 1-1, 1-N, N-N.", "Học phần COS135 Nhập môn CSDL - Chương 2: Thiết kế lược đồ khái niệm bằng sơ đồ ERD.", 4, "database"),
    ("DBS_03", "Mô hình dữ liệu quan hệ", "Tổ chức dữ liệu dưới dạng bảng gồm bộ dữ liệu, thuộc tính và ràng buộc toàn vẹn.", "Học phần COS135 Nhập môn CSDL - Chương 3: Lược đồ quan hệ, khóa chính và khóa ngoại.", 5, "database"),
    ("DBS_04", "Đại số quan hệ", "Hệ phép toán hình thức chọn, chiếu, kết nối và chia trên các quan hệ làm nền cho SQL.", "Học phần COS135 Nhập môn CSDL - Chương 4: Các phép toán tập hợp và phép kết trong đại số quan hệ.", 5, "database"),
    ("DBS_05", "Ngôn ngữ định nghĩa dữ liệu SQL DDL", "Các câu lệnh CREATE, ALTER, DROP dùng để khởi tạo và chỉnh sửa cấu trúc bảng.", "Học phần COS135 Nhập môn CSDL - Chương 5: Khởi tạo lược đồ và ràng buộc CHECK, UNIQUE trên SQL Server.", 5, "database"),
    ("DBS_06", "Ngôn ngữ thao tác dữ liệu SQL DML", "Các câu lệnh INSERT, UPDATE, DELETE dùng để thêm mới và cập nhật bản ghi.", "Học phần COS135 Nhập môn CSDL - Chương 5: Thao tác cập nhật dữ liệu an toàn trong bảng.", 6, "database"),
    ("DBS_07", "Truy vấn dữ liệu nâng cao SELECT JOIN GROUP BY", "Kết nối nhiều bảng, lọc điều kiện, gom nhóm thống kê và truy vấn lồng nhau.", "Học phần COS135 Nhập môn CSDL - Chương 6: Truy vấn nhiều bảng, hàm gộp và subquery.", 6, "database"),
    ("DBS_08", "Phụ thuộc hàm và Bao đóng thuộc tính", "Mối quan hệ xác định giá trị giữa các tập thuộc tính cùng hệ tiên đề Armstrong.", "Học phần COS135 Nhập môn CSDL - Chương 7: Lý thuyết phụ thuộc hàm và tìm khóa của lược đồ.", 6, "database"),
    ("DBS_09", "Chuẩn hóa cơ sở dữ liệu 1NF 2NF 3NF BCNF", "Quy trình tách bảng có hệ thống nhằm triệt tiêu dư thừa dữ liệu và dị thường cập nhật.", "Học phần COS135 Nhập môn CSDL - Chương 7: Các dạng chuẩn hóa và thuật toán tách bảo toàn thông tin.", 7, "database"),
    ("DBS_10", "Khung nhìn View và Chỉ mục Index", "Tạo bảng ảo bảo mật dữ liệu và cấu trúc cây B-Tree tăng tốc độ truy vấn.", "Học phần COS136 Quản trị CSDL - Chương 2: Thiết kế View và tối ưu chỉ mục B+Tree.", 7, "database"),
    ("DBS_11", "Thủ tục lưu trữ Stored Procedure và Trigger", "Đoạn mã T-SQL biên dịch sẵn trên máy chủ giúp xử lý nghiệp vụ và tự động kiểm tra ràng buộc.", "Học phần COS136 Quản trị CSDL - Chương 3: Lập trình hàm, thủ tục và bẫy sự kiện Trigger.", 7, "database"),
    ("DBS_12", "Quản lý Giao dịch Transaction và Tính chất ACID", "Đảm bảo khối thao tác dữ liệu thực hiện trọn vẹn theo 4 tính chất nguyên tử, nhất quán, cô lập, bền vững.", "Học phần COS101 Cơ sở dữ liệu nâng cao - Chương 1: Điều khiển đồng thời, khóa và mức cô lập.", 8, "database"),
    ("DBS_13", "Sao lưu, Phục hồi và Phân quyền CSDL", "Chiến lược Backup/Restore phòng chống mất mát và cấp quyền tối thiểu cho người dùng.", "Học phần COS136 Quản trị CSDL - Chương 5: Vận hành bảo trì và phục hồi sự cố CSDL.", 8, "database"),
    ("DBS_14", "Tối ưu hóa câu truy vấn Query Optimization", "Phân tích kế hoạch thực thi để chọn thứ tự phép kết và sử dụng chỉ mục hiệu quả.", "Học phần COS101 Cơ sở dữ liệu nâng cao - Chương 2: Execution Plan và tối ưu chi phí truy vấn.", 8, "database"),
    ("DBS_15", "Cơ sở dữ liệu NoSQL và Hướng tài liệu", "Lưu trữ dữ liệu phi cấu trúc hoặc bán cấu trúc dạng Key-Value, Document như MongoDB.", "Học phần COS101 Cơ sở dữ liệu nâng cao - Chương 4: Mô hình CAP và thiết kế lược đồ NoSQL.", 9, "database"),
    ("DBS_16", "Cơ sở dữ liệu Đồ thị Graph Database", "Lưu trữ tri thức dưới dạng đỉnh, cạnh có hướng và thuộc tính phục vụ truy vấn liên kết sâu.", "Học phần COS101 Cơ sở dữ liệu nâng cao - Chương 5: Mô hình Property Graph và truy vấn Cypher.", 9, "database"),
    ("DBS_17", "Kho dữ liệu Data Warehouse và Mô hình Sao", "Tích hợp dữ liệu lịch sử đa nguồn theo bảng Fact và Dimension phục vụ phân tích OLAP.", "Học phần Kho dữ liệu và Kinh doanh thông minh - Chương 2: Lược đồ hình sao và quy trình ETL.", 9, "database"),
    ("DBS_18", "Cơ sở dữ liệu Phân tán và Phân mảnh dữ liệu", "Lưu trữ dữ liệu trên nhiều nút mạng kèm cơ chế nhân bản và phân mảnh ngang dọc.", "Học phần COS101 Cơ sở dữ liệu nâng cao - Chương 6: Thiết kế phân tán và đồng bộ dữ liệu.", 10, "database"),

    # --- 5. SYSTEMS & NETWORKING (17 nodes): COS137, COS138, CMP172 ---
    ("SYS_01", "Hệ đếm nhị phân và Biểu diễn dữ liệu máy tính", "Biểu diễn số nguyên bù 2, số dấu phẩy động và mã ký tự trong hệ thống số.", "Học phần COS137 Nhập môn Kiến trúc máy tính - Chương 1: Hệ cơ số và mã hóa thông tin.", 2, "systems_net"),
    ("SYS_02", "Mạch logic số và Bộ cộng đại số", "Cài đặt các cổng AND, OR, NOT, Flip-Flop từ đại số Boole để tạo thanh ghi và ALU.", "Học phần COS137 Nhập môn Kiến trúc máy tính - Chương 2: Mạch tổ hợp và mạch tuần tự.", 3, "systems_net"),
    ("SYS_03", "Kiến trúc CPU, Thanh ghi và Tập lệnh", "Chu trình nạp-giải mã-thực thi lệnh máy tính trong khối điều khiển và đơn vị số học logic.", "Học phần COS137 Nhập môn Kiến trúc máy tính - Chương 3: Kiến trúc Von Neumann và tập lệnh Assembly.", 4, "systems_net"),
    ("SYS_04", "Phân cấp bộ nhớ Cache và RAM", "Tổ chức từ thanh ghi, bộ nhớ đệm Cache, RAM đến ổ đĩa theo nguyên lý cục bộ.", "Học phần COS137 Nhập môn Kiến trúc máy tính - Chương 4: Nguyên lý ánh xạ Cache và băng thông nhớ.", 5, "systems_net"),
    ("SYS_05", "Tổng quan Hệ điều hành và Lời gọi hệ thống", "Vai trò lớp phần mềm trung gian quản lý phần cứng và cung cấp System Call cho ứng dụng.", "Học phần COS138 Nhập môn Hệ điều hành - Chương 1: Cấu trúc hạt nhân và chế độ nhân/người dùng.", 5, "systems_net"),
    ("SYS_06", "Tiến trình Process và Điều phối CPU", "Thực thể chương trình đang chạy, khối PCB và các giải thuật lập lịch FCFS, SJF, Round Robin.", "Học phần COS138 Nhập môn Hệ điều hành - Chương 2: Vòng đời tiến trình và định thời CPU.", 6, "systems_net"),
    ("SYS_07", "Luồng Thread và Đồng bộ hóa tiến trình", "Thực thi đa luồng chia sẻ không gian nhớ và tránh xung đột bằng Mutex, Semaphore.", "Học phần COS138 Nhập môn Hệ điều hành - Chương 3: Bài toán miền găng và đồng bộ đa luồng.", 7, "systems_net"),
    ("SYS_08", "Tắc nghẽn Deadlock và Cách phòng tránh", "Tình trạng các tiến trình chờ tài nguyên lẫn nhau vô hạn cùng 4 điều kiện Coffman.", "Học phần COS138 Nhập môn Hệ điều hành - Chương 4: Đồ thị cấp phát tài nguyên và thuật toán Banker.", 7, "systems_net"),
    ("SYS_09", "Quản lý bộ nhớ ảo và Phân trang", "Tách không gian địa chỉ logic khỏi bộ nhớ vật lý bằng bảng trang và thuật toán thay thế LRU.", "Học phần COS138 Nhập môn Hệ điều hành - Chương 5: Phân trang, phân đoạn và lỗi trang.", 7, "systems_net"),
    ("SYS_10", "Hệ thống tập tin và Quản lý vào ra", "Tổ chức thư mục, cấp phát khối đĩa và điều phối đầu đọc I/O.", "Học phần COS138 Nhập môn Hệ điều hành - Chương 6: Cấu trúc Inode và hệ thống tệp tin.", 8, "systems_net"),
    ("SYS_11", "Mô hình tham chiếu OSI và TCP/IP", "Phân tầng chức năng truyền thông mạng thành 7 tầng OSI và 4 tầng TCP/IP.", "Học phần CMP172 Mạng máy tính - Chương 1: Kiến trúc phân tầng và đóng gói gói tin.", 5, "systems_net"),
    ("SYS_12", "Địa chỉ IP, Chia mạng con Subnetting", "Định danh thiết bị mạng theo IPv4/IPv6 và kỹ thuật chia subnet mask CIDR.", "Học phần CMP172 Mạng máy tính - Chương 3: Tầng mạng, địa chỉ IP và mặt nạ mạng con.", 6, "systems_net"),
    ("SYS_13", "Giao thức truyền tải TCP và UDP", "So sánh truyền tin tin cậy có kết nối của TCP với truyền nhanh không kết nối của UDP.", "Học phần CMP172 Mạng máy tính - Chương 4: Bắt tay 3 bước TCP, kiểm soát tắc nghẽn và cổng dịch vụ.", 6, "systems_net"),
    ("SYS_14", "Định tuyến mạng và Thuật toán tìm đường", "Chuyển tiếp gói tin qua các Router bằng định tuyến tĩnh và định tuyến động OSPF/RIP.", "Học phần CMP172 Mạng máy tính - Chương 3: Bảng định tuyến và thuật toán trạng thái liên kết.", 7, "systems_net"),
    ("SYS_15", "Giao thức tầng ứng dụng HTTP DNS DHCP", "Cơ chế phân giải tên miền, cấp phát IP động và truyền tải siêu văn bản trên Web.", "Học phần CMP172 Mạng máy tính - Chương 5: Phân tích bản tin HTTP/HTTPS và truy vấn DNS.", 7, "systems_net"),
    ("SYS_16", "An toàn mạng, Tường lửa và VPN", "Lọc lưu lượng, phát hiện xâm nhập và thiết lập đường hầm mã hóa truyền thông.", "Học phần Bảo mật mạng máy tính - Chương 3: Tường lửa trạng thái, IDS/IPS và IPsec VPN.", 8, "systems_net"),
    ("SYS_17", "Tính toán song song và GPU Computing", "Khai thác hàng nghìn nhân xử lý đồng thời cho nhân ma trận và huấn luyện mô hình AI.", "Học phần Hệ thống phân tán & Tính toán hiệu năng cao - Chương 4: Kiến trúc CUDA và xử lý lô.", 9, "systems_net"),

    # --- 6. AI, MACHINE LEARNING, DEEP LEARNING & GNN (25 nodes) ---
    ("AI_01", "Tác nhân thông minh và Không gian trạng thái", "Mô hình hóa bài toán AI thành trạng thái khởi đầu, tập hành động và trạng thái đích.", "Học phần Trí tuệ nhân tạo - Chương 1: Khái niệm tác nhân thông minh và bài toán tìm kiếm.", 8, "ai_ml"),
    ("AI_02", "Tìm kiếm mù và Tìm kiếm Heuristic A*", "Giải quyết bài toán không gian trạng thái bằng BFS, DFS và hàm đánh giá heuristic f(n)=g(n)+h(n).", "Học phần Trí tuệ nhân tạo - Chương 2: Chiến lược tìm kiếm có thông tin và tính chấp nhận được.", 9, "ai_ml"),
    ("AI_03", "Tìm kiếm đối kháng và Cắt tỉa Alpha-Beta", "Tìm nước đi tối ưu trong trò chơi hai người bằng thuật toán Minimax.", "Học phần Trí tuệ nhân tạo - Chương 3: Lý thuyết trò chơi và tối ưu nhánh tìm kiếm.", 9, "ai_ml"),
    ("AI_04", "Biểu diễn tri thức và Suy diễn logic", "Mã hóa hiểu biết chuyên gia bằng luật suy diễn tiến, lùi và mạng ngữ nghĩa.", "Học phần Trí tuệ nhân tạo - Chương 4: Hệ cơ sở tri thức và giải thuật hợp giải.", 9, "ai_ml"),
    ("AI_05", "Tiền xử lý dữ liệu và Kỹ thuật đặc trưng", "Làm sạch dữ liệu thiếu, chuẩn hóa thang đo và mã hóa biến phân loại trước khi huấn luyện.", "Học phần Học máy và Ứng dụng - Chương 2: Normalization, Standardization và Feature Engineering.", 9, "ai_ml"),
    ("AI_06", "Học có giám sát và Không giám sát", "Phân biệt bài toán học từ dữ liệu có nhãn (hồi quy, phân loại) với dữ liệu không nhãn (gom cụm).", "Học phần Học máy và Ứng dụng - Chương 1: Tổng quan quy trình huấn luyện và suy luận.", 9, "ai_ml"),
    ("AI_07", "Hồi quy tuyến tính và Hàm mất mát MSE", "Mô hình dự đoán giá trị liên tục bằng tổ hợp tuyến tính đặc trưng tối thiểu hóa bình phương sai số.", "Học phần Học máy và Ứng dụng - Chương 3: Linear Regression và tối ưu bình phương tối thiểu.", 10, "ai_ml"),
    ("AI_08", "Hồi quy Logistic và Phân loại nhị phân", "Ánh xạ đầu ra qua hàm Sigmoid để ước lượng xác suất thuộc lớp dương và tối ưu Binary Cross-Entropy.", "Học phần Học máy và Ứng dụng - Chương 4: Logistic Regression và phân loại hai lớp.", 10, "ai_ml"),
    ("AI_09", "Thuật toán tối ưu Gradient Descent", "Cập nhật tham số mô hình lặp đi lặp lại theo hướng ngược dấu Gradient của hàm mất mát.", "Học phần Học máy và Ứng dụng - Chương 3: Batch GD, SGD và tốc độ học Learning Rate.", 10, "ai_ml"),
    ("AI_10", "Quá khớp Overfitting và Điều chuẩn Regularization", "Hiện tượng mô hình học vẹt nhiễu tập huấn luyện và cách khắc phục bằng L1/L2, chia Train/Val/Test.", "Học phần Học máy và Ứng dụng - Chương 5: Bias-Variance Tradeoff và Cross-Validation.", 10, "ai_ml"),
    ("AI_11", "Cây quyết định và Rừng ngẫu nhiên Random Forest", "Phân hoạch không gian đặc trưng theo độ giảm Entropy/Gini và kết hợp nhiều cây theo cơ chế Bagging.", "Học phần Học máy và Ứng dụng - Chương 6: Decision Tree, Entropy và Ensemble Learning.", 10, "ai_ml"),
    ("AI_12", "Máy vector hỗ trợ SVM và Kernel Trick", "Tìm siêu phẳng phân tách có lề cực đại và ánh xạ sang không gian chiều cao qua hàm nhân.", "Học phần Học máy và Ứng dụng - Chương 7: Maximum Margin Classifier và RBF Kernel.", 11, "ai_ml"),
    ("AI_13", "Gom cụm K-Means và Giảm chiều PCA", "Phân nhóm dữ liệu không nhãn theo tâm cụm và chiếu dữ liệu lên các thành phần chính trực giao.", "Học phần Học máy và Ứng dụng - Chương 8: Unsupervised Learning, K-Means và PCA.", 11, "ai_ml"),
    ("AI_14", "Thước đo đánh giá phân loại AUC, AP và F1-Score", "Đánh giá mô hình mất cân bằng lớp qua đường cong ROC-AUC, Precision-Recall AP và điểm F1.", "Học phần Học máy và Ứng dụng - Chương 5: Ma trận nhầm lẫn, ROC-AUC, Average Precision và F1.", 11, "ai_ml"),
    ("AI_15", "Mạng nơ-ron đa tầng MLP và Hàm kích hoạt", "Xếp chồng các tầng tuyến tính kết hợp hàm phi tuyến ReLU/Sigmoid để học biểu diễn phức tạp.", "Học phần Học sâu (Deep Learning) - Chương 1: Perceptron, MLP và tính phi tuyến.", 11, "ai_ml"),
    ("AI_16", "Thuật toán Lan truyền ngược Backpropagation", "Tính Gradient từ lớp cuối ngược về lớp đầu theo quy tắc dây chuyền để cập nhật trọng số mạng sâu.", "Học phần Học sâu (Deep Learning) - Chương 2: Đồ thị tính toán, Backprop và bộ tối ưu Adam.", 11, "ai_ml"),
    ("AI_17", "Mạng tích chập CNN và Học chuyển giao", "Trích xuất đặc trưng không gian bất biến dịch chuyển qua lớp tích chập và gộp mẫu.", "Học phần Học sâu (Deep Learning) - Chương 3: Convolution, Pooling và Dropout.", 12, "ai_ml"),
    ("AI_18", "Biểu diễn từ và Ngữ nghĩa văn bản Embedding", "Ánh xạ từ và câu văn thành vector dày đặc trong không gian ngữ nghĩa liên tục.", "Học phần Xử lý ngôn ngữ tự nhiên - Chương 2: Word2Vec, Cosine Similarity và Sentence Embedding.", 11, "ai_ml"),
    ("AI_19", "Cơ chế chú ý Self-Attention và Kiến trúc Transformer", "Tính trọng số tương tác cặp đôi giữa mọi token trong chuỗi giúp nắm bắt ngữ cảnh dài.", "Học phần Xử lý ngôn ngữ tự nhiên - Chương 5: Query-Key-Value Attention và Multi-Head Transformer.", 12, "ai_ml"),
    ("AI_20", "Mô hình ngôn ngữ lớn LLM và Trích xuất đặc trưng", "Dùng các mô hình Transformer tiền huấn luyện (SBERT, BERT, BGE) mã hóa tên, mô tả, giáo trình thành vector nút.", "Học phần Chuyên đề AI hiện đại - Chương 2: Bi-Encoder Sentence-Transformers và Offline Feature Caching.", 12, "ai_ml"),
    ("AI_21", "Đồ thị thuộc tính văn bản và Cơ chế Truyền thông điệp", "Mạng đồ thị có văn bản gắn trên từng nút, cập nhật biểu diễn nút bằng tổng hợp lân cận (Message Passing).", "Học phần Chuyên đề Đồ thị tri thức & GNN - Chương 1: Text-Attributed Graph và Neighborhood Aggregation.", 12, "ai_ml"),
    ("AI_22", "Mạng tích chập đồ thị GCN và GraphSAGE", "GCN tổng hợp chuẩn hóa theo bậc nút trên toàn đồ thị; GraphSAGE lấy mẫu lân cận hỗ trợ suy luận quy nạp.", "Học phần Chuyên đề Đồ thị tri thức & GNN - Chương 2: Phép tích chập phổ GCNConv và Inductive SAGEConv.", 13, "ai_ml"),
    ("AI_23", "Mạng chú ý đồ thị GAT và GATv2", "Gán trọng số chú ý động giữa nút đích và lân cận; GATv2 khắc phục lỗi chú ý tĩnh của GAT.", "Học phần Chuyên đề Đồ thị tri thức & GNN - Chương 3: Graph Attention Networks và Dynamic Attention.", 13, "ai_ml"),
    ("AI_24", "Dự đoán liên kết có hướng và Bộ giải mã bất đối xứng", "Dự đoán chiều cạnh A -> B bằng ghép nối [zA, zB, zA - zB, zA * zB] và mẫu âm đảo chiều.", "Học phần Chuyên đề Đồ thị tri thức & GNN - Chương 4: Directed Link Prediction và Hard Negative Sampling.", 14, "ai_ml"),
    ("AI_25", "Dự đoán quan hệ tiên quyết và Bản đồ khái niệm bán tự động", "Ứng dụng LLM + GNN dự đoán hướng tiên quyết giáo dục (kể cả khái niệm mới) kèm giảng viên duyệt DAG.", "Học phần Đồ án Chuyên ngành CNTT - Chương 5: Cold-start Bridge, Direction Accuracy và Human-in-the-loop.", 14, "ai_ml"),
]

# Pedagogical directed edges (source_id -> target_id): source is prerequisite of target.
EDGES: list[tuple[str, str]] = [
    # Math internal
    ("MTH_01", "MTH_02"),
    ("MTH_01", "MTH_06"),
    ("MTH_03", "MTH_04"),
    ("MTH_03", "MTH_05"),
    ("MTH_04", "MTH_07"),
    ("MTH_05", "MTH_10"),
    ("MTH_07", "MTH_08"),
    ("MTH_08", "MTH_09"),
    ("MTH_10", "MTH_11"),
    ("MTH_12", "MTH_13"),
    ("MTH_13", "MTH_14"),
    ("MTH_13", "MTH_15"),
    ("MTH_14", "MTH_15"),
    ("MTH_04", "MTH_16"),
    ("MTH_16", "MTH_17"),
    ("MTH_12", "MTH_17"),
    ("MTH_03", "MTH_18"),
    ("MTH_07", "MTH_18"),
    ("MTH_18", "MTH_19"),
    ("MTH_16", "MTH_19"),
    ("MTH_19", "MTH_20"),

    # Programming & Algorithms internal
    ("PRG_01", "PRG_02"),
    ("PRG_02", "PRG_03"),
    ("PRG_03", "PRG_04"),
    ("PRG_04", "PRG_05"),
    ("PRG_04", "PRG_06"),
    ("PRG_06", "PRG_07"),
    ("PRG_05", "PRG_08"),
    ("PRG_06", "PRG_08"),
    ("PRG_01", "PRG_09"),
    ("PRG_05", "PRG_10"),
    ("PRG_09", "PRG_11"),
    ("PRG_07", "PRG_11"),
    ("PRG_04", "PRG_12"),
    ("PRG_06", "PRG_13"),
    ("PRG_12", "PRG_13"),
    ("PRG_06", "PRG_14"),
    ("PRG_12", "PRG_14"),
    ("PRG_10", "PRG_15"),
    ("PRG_14", "PRG_15"),
    ("PRG_08", "PRG_16"),
    ("PRG_09", "PRG_16"),
    ("PRG_16", "PRG_17"),
    ("PRG_16", "PRG_18"),
    ("PRG_06", "PRG_19"),
    ("PRG_16", "PRG_19"),
    ("PRG_10", "PRG_20"),
    ("PRG_16", "PRG_20"),
    ("PRG_20", "PRG_21"),
    ("PRG_21", "PRG_22"),
    ("PRG_06", "PRG_23"),
    ("PRG_16", "PRG_23"),
    ("PRG_17", "PRG_24"),
    ("PRG_18", "PRG_24"),
    ("PRG_23", "PRG_24"),
    ("PRG_18", "PRG_25"),
    ("PRG_24", "PRG_25"),

    # OOP, Software Engineering & Security internal
    ("OOP_01", "OOP_02"),
    ("OOP_02", "OOP_03"),
    ("OOP_03", "OOP_04"),
    ("OOP_03", "OOP_05"),
    ("OOP_04", "OOP_06"),
    ("OOP_04", "OOP_07"),
    ("OOP_04", "OOP_08"),
    ("OOP_01", "OOP_09"),
    ("OOP_03", "OOP_09"),
    ("OOP_10", "OOP_09"),
    ("OOP_11", "OOP_10"),
    ("OOP_05", "OOP_12"),
    ("OOP_08", "OOP_12"),
    ("OOP_13", "OOP_14"),
    ("OOP_04", "OOP_15"),
    ("OOP_14", "OOP_15"),
    ("OOP_16", "OOP_17"),
    ("OOP_17", "OOP_18"),
    ("OOP_14", "OOP_18"),
    ("OOP_15", "OOP_19"),
    ("OOP_18", "OOP_19"),
    ("OOP_11", "OOP_20"),
    ("OOP_14", "OOP_20"),

    # Database internal
    ("DBS_01", "DBS_02"),
    ("DBS_02", "DBS_03"),
    ("DBS_03", "DBS_04"),
    ("DBS_03", "DBS_05"),
    ("DBS_05", "DBS_06"),
    ("DBS_04", "DBS_07"),
    ("DBS_06", "DBS_07"),
    ("DBS_03", "DBS_08"),
    ("DBS_08", "DBS_09"),
    ("DBS_07", "DBS_10"),
    ("DBS_07", "DBS_11"),
    ("DBS_09", "DBS_11"),
    ("DBS_06", "DBS_12"),
    ("DBS_11", "DBS_12"),
    ("DBS_05", "DBS_13"),
    ("DBS_12", "DBS_13"),
    ("DBS_10", "DBS_14"),
    ("DBS_12", "DBS_14"),
    ("DBS_03", "DBS_15"),
    ("DBS_12", "DBS_15"),
    ("DBS_03", "DBS_16"),
    ("DBS_15", "DBS_16"),
    ("DBS_09", "DBS_17"),
    ("DBS_07", "DBS_17"),
    ("DBS_12", "DBS_18"),
    ("DBS_14", "DBS_18"),

    # Systems & Networking internal
    ("SYS_01", "SYS_02"),
    ("SYS_02", "SYS_03"),
    ("SYS_03", "SYS_04"),
    ("SYS_03", "SYS_05"),
    ("SYS_04", "SYS_05"),
    ("SYS_05", "SYS_06"),
    ("SYS_06", "SYS_07"),
    ("SYS_07", "SYS_08"),
    ("SYS_04", "SYS_09"),
    ("SYS_06", "SYS_09"),
    ("SYS_05", "SYS_10"),
    ("SYS_11", "SYS_12"),
    ("SYS_11", "SYS_13"),
    ("SYS_12", "SYS_14"),
    ("SYS_13", "SYS_15"),
    ("SYS_14", "SYS_15"),
    ("SYS_14", "SYS_16"),
    ("SYS_15", "SYS_16"),
    ("SYS_04", "SYS_17"),
    ("SYS_07", "SYS_17"),

    # AI / ML / DL / GNN internal
    ("AI_01", "AI_02"),
    ("AI_01", "AI_03"),
    ("AI_01", "AI_04"),
    ("AI_06", "AI_05"),
    ("AI_05", "AI_07"),
    ("AI_06", "AI_07"),
    ("AI_07", "AI_08"),
    ("AI_07", "AI_09"),
    ("AI_08", "AI_09"),
    ("AI_07", "AI_10"),
    ("AI_08", "AI_10"),
    ("AI_06", "AI_11"),
    ("AI_10", "AI_11"),
    ("AI_08", "AI_12"),
    ("AI_10", "AI_12"),
    ("AI_06", "AI_13"),
    ("AI_05", "AI_13"),
    ("AI_08", "AI_14"),
    ("AI_10", "AI_14"),
    ("AI_08", "AI_15"),
    ("AI_09", "AI_15"),
    ("AI_15", "AI_16"),
    ("AI_15", "AI_17"),
    ("AI_16", "AI_17"),
    ("AI_15", "AI_18"),
    ("AI_18", "AI_19"),
    ("AI_16", "AI_19"),
    ("AI_19", "AI_20"),
    ("AI_18", "AI_20"),
    ("AI_20", "AI_21"),
    ("AI_21", "AI_22"),
    ("AI_21", "AI_23"),
    ("AI_22", "AI_23"),
    ("AI_22", "AI_24"),
    ("AI_23", "AI_24"),
    ("AI_14", "AI_24"),
    ("AI_24", "AI_25"),
    ("AI_20", "AI_25"),

    # Cross-domain prerequisites following HUTECH IT curriculum
    ("MTH_01", "PRG_03"),       # Logic mệnh đề -> Rẽ nhánh
    ("MTH_08", "PRG_10"),       # Quy nạp toán học -> Đệ quy
    ("MTH_09", "PRG_12"),       # Hệ thức truy hồi -> Big-O
    ("MTH_10", "PRG_23"),       # Lý thuyết đồ thị -> Biểu diễn đồ thị
    ("MTH_11", "PRG_20"),       # Cây toán rời rạc -> Cây nhị phân
    ("MTH_05", "DBS_03"),       # Quan hệ tập hợp -> Mô hình quan hệ
    ("MTH_06", "SYS_02"),       # Đại số Boole -> Mạch logic số
    ("MTH_13", "AI_07"),        # Ma trận -> Hồi quy tuyến tính
    ("MTH_15", "AI_13"),        # Trị riêng/SVD -> Giảm chiều PCA
    ("MTH_17", "AI_09"),        # Đạo hàm riêng/Gradient -> Gradient Descent
    ("MTH_17", "AI_16"),        # Quy tắc dây chuyền/Gradient -> Backpropagation
    ("MTH_18", "AI_06"),        # Xác suất có điều kiện -> Học máy
    ("MTH_19", "AI_10"),        # Biến ngẫu nhiên/Phân phối -> Overfitting & Val
    ("MTH_20", "AI_14"),        # Kiểm định thống kê -> Đánh giá mô hình
    ("PRG_05", "OOP_01"),       # CMP164 Hàm -> CMP167 Lớp và Đối tượng
    ("PRG_09", "OOP_01"),       # CMP164 Struct -> CMP167 Lớp và Đối tượng
    ("PRG_11", "OOP_05"),       # Đọc ghi tập tin -> Ngoại lệ I/O
    ("PRG_16", "OOP_06"),       # Danh sách liên kết -> Collections
    ("PRG_09", "DBS_02"),       # Struct/Bản ghi -> Mô hình ERD
    ("PRG_21", "DBS_10"),       # BST/Cây tìm kiếm -> Chỉ mục B+Tree
    ("PRG_23", "DBS_16"),       # Biểu diễn đồ thị -> Graph Database
    ("PRG_24", "AI_02"),        # COS120 BFS/DFS -> Trí tuệ nhân tạo Tìm kiếm A*
    ("PRG_25", "SYS_14"),       # Dijkstra -> Định tuyến mạng OSPF
    ("PRG_18", "SYS_06"),       # Hàng đợi -> Điều phối tiến trình CPU
    ("PRG_13", "AI_05"),        # Thuật toán tìm kiếm -> Tiền xử lý dữ liệu
    ("PRG_19", "OOP_17"),       # Bảng băm -> Hàm băm mật mã
    ("OOP_04", "OOP_15"),       # Đa hình -> Kiến trúc MVC
    ("OOP_14", "AI_25"),        # API/JSON -> Tích hợp công cụ PoC
    ("DBS_07", "OOP_14"),       # Truy vấn SQL -> Xây dựng API Backend
    ("DBS_07", "OOP_19"),       # SQL -> Phòng chống SQL Injection
    ("DBS_16", "AI_21"),        # Graph Database -> Đồ thị thuộc tính văn bản
    ("SYS_13", "OOP_14"),       # TCP/UDP -> RESTful API HTTP
    ("SYS_15", "OOP_18"),       # HTTP -> Xác thực JWT/OAuth2
    ("SYS_05", "OOP_20"),       # Hệ điều hành -> Container Docker
    ("SYS_17", "AI_17"),        # GPU Computing -> Huấn luyện mạng sâu CNN
    ("SYS_17", "AI_20"),        # GPU Computing -> Mô hình ngôn ngữ lớn
    ("MTH_01", "AI_04"),        # Logic mệnh đề -> Biểu diễn tri thức AI
    ("MTH_02", "AI_04"),        # Logic vị từ -> Suy diễn logic AI
    ("MTH_13", "AI_21"),        # Phép nhân ma trận -> Truyền thông điệp đồ thị
    ("PRG_24", "AI_21"),        # Duyệt đồ thị BFS/DFS -> Message Passing nhiều lớp
    ("MTH_10", "AI_25"),        # Đồ thị có hướng -> Bản đồ khái niệm DAG
    ("PRG_24", "AI_25"),        # Phát hiện chu trình DFS -> DAG Check bản đồ bán tự động

    # Additional pedagogical depth & cross-course links
    ("MTH_02", "DBS_04"),       # Logic vị từ -> Đại số quan hệ
    ("MTH_04", "PRG_05"),       # Ánh xạ và hàm số -> Hàm trong lập trình
    ("MTH_05", "DBS_08"),       # Quan hệ và bao đóng -> Phụ thuộc hàm & bao đóng
    ("MTH_07", "PRG_12"),       # Nguyên lý đếm -> Đánh giá độ phức tạp Big-O
    ("MTH_12", "AI_18"),        # Không gian vector -> Embedding ngữ nghĩa
    ("MTH_13", "AI_15"),        # Phép nhân ma trận -> Mạng nơ-ron MLP
    ("MTH_16", "AI_07"),        # Đạo hàm -> Tối ưu MSE hồi quy tuyến tính
    ("MTH_18", "AI_08"),        # Xác suất có điều kiện -> Xác suất Logistic
    ("MTH_19", "AI_13"),        # Phân phối dữ liệu -> K-Means & PCA
    ("PRG_02", "SYS_02"),       # Toán tử logic -> Mạch logic số
    ("PRG_03", "DBS_07"),       # Điều kiện rẽ nhánh -> Lọc WHERE/CASE trong SQL
    ("PRG_05", "DBS_11"),       # Hàm & tham số -> Stored Procedure
    ("PRG_06", "MTH_13"),       # Mảng 2 chiều -> Cài đặt ma trận
    ("PRG_07", "AI_18"),        # Chuỗi ký tự -> Xử lý văn bản NLP Embedding
    ("PRG_08", "SYS_09"),       # Con trỏ & địa chỉ -> Quản lý bộ nhớ ảo
    ("PRG_10", "PRG_21"),       # Đệ quy -> Thêm/xóa đệ quy trên BST
    ("PRG_11", "DBS_01"),       # Lưu trữ tập tin -> Động lực ra đời DBMS
    ("PRG_12", "PRG_15"),       # Big-O -> Phân tích QuickSort/MergeSort
    ("PRG_13", "DBS_10"),       # Tìm kiếm nhị phân -> Chỉ mục B+Tree
    ("PRG_17", "AI_02"),        # Stack -> DFS trong không gian trạng thái
    ("PRG_18", "AI_02"),        # Queue & Priority Queue -> BFS & A*
    ("PRG_19", "DBS_14"),       # Hash Table -> Hash Join trong tối ưu truy vấn
    ("PRG_20", "PRG_22"),       # Phép duyệt cây -> Xoay cân bằng AVL
    ("OOP_02", "OOP_08"),       # Đóng gói -> Nguyên lý SOLID
    ("OOP_03", "OOP_07"),       # Kế thừa -> Design Patterns
    ("OOP_06", "OOP_14"),       # Collections & JSON -> RESTful API
    ("OOP_10", "OOP_12"),       # Quy trình Agile -> Kiểm thử liên tục
    ("OOP_13", "OOP_15"),       # Frontend HTML/JS -> View trong MVC
    ("OOP_13", "OOP_19"),       # JavaScript/DOM -> Phòng chống XSS
    ("OOP_16", "SYS_16"),       # Mã hóa đối xứng/bất đối xứng -> VPN bảo mật mạng
    ("OOP_17", "SYS_16"),       # Hàm băm & PKI -> Chứng thực an toàn mạng
    ("DBS_02", "OOP_09"),       # Sơ đồ ERD -> Mô hình hóa UML Class Diagram
    ("DBS_03", "OOP_15"),       # Mô hình quan hệ -> Tầng Model / ORM
    ("DBS_05", "DBS_10"),       # SQL DDL -> Tạo View và Index
    ("DBS_09", "DBS_14"),       # Chuẩn hóa lược đồ -> Tối ưu hóa truy vấn
    ("DBS_15", "DBS_18"),       # NoSQL CAP -> CSDL phân tán
    ("SYS_01", "PRG_01"),       # Biểu diễn nhị phân -> Kiểu dữ liệu cơ bản
    ("SYS_03", "PRG_08"),       # Thanh ghi & địa chỉ -> Con trỏ bộ nhớ
    ("SYS_07", "DBS_12"),       # Đồng bộ hóa Mutex -> Giao dịch đồng thời ACID
    ("SYS_11", "OOP_14"),       # Mô hình TCP/IP -> Giao thức HTTP REST
    ("SYS_12", "SYS_16"),       # IP & Subnetting -> Quy tắc Firewall
    ("AI_05", "AI_10"),         # Tiền xử lý & chia tập -> Chống Overfitting
    ("AI_14", "AI_25"),         # Thước đo AUC/AP/F1 -> Đánh giá PreGraph Studio
    ("AI_19", "AI_23"),         # Self-Attention -> Graph Attention GAT/GATv2
    ("AI_21", "AI_24"),         # Message Passing -> Dự đoán liên kết có hướng
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nodes_path = OUT_DIR / "nodes.csv"
    edges_path = OUT_DIR / "edges.csv"

    with nodes_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "name", "description", "syllabus_text", "chapter_order", "domain", "lang"])
        for nid, name, desc, syl, chap, dom in NODES:
            writer.writerow([nid, name, desc, syl, chap, dom, "vi"])

    # Deduplicate while preserving deterministic order
    unique_edges = list(dict.fromkeys(EDGES))
    with edges_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_id", "target_id"])
        for src, dst in unique_edges:
            writer.writerow([src, dst])

    stats = {
        "dataset_id": "hutech_cntt",
        "num_nodes": len(NODES),
        "num_edges": len(unique_edges),
        "domains": sorted({d for *_, d in NODES}),
        "lang": "vi",
    }
    (OUT_DIR / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Generated {nodes_path} ({len(NODES)} nodes) and {edges_path} ({len(unique_edges)} edges).")


if __name__ == "__main__":
    main()
