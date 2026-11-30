# Mô hình đang train trong notebook PositNN

## Mục tiêu

Ta đưa một ảnh vào mạng và yêu cầu mạng chọn đúng một trong 10 lớp. Thí nghiệm hỏi liệu **Posit độ chính xác hỗn hợp O12L10** có giữ được độ chính xác gần **FP32** khi huấn luyện cùng kiến trúc và cùng dataset. Mỗi nhánh tự học trọng số. So sánh MNIST với MNIST và CIFAR-10 với CIFAR-10.

Theo cấu hình đã lưu của [notebook 02](../train/02_tai_lap_positnn_fashion_mnist.ipynb), Bảng 5 đang bật, gồm **MNIST/LeNet-5 (10 epoch)** và **CIFAR-10/CifarNet (20 epoch)**. Nhánh Fashion-MNIST đang tắt trong cấu hình đó.

## Đầu vào và đầu ra

| Dataset | Ảnh đầu vào mỗi mẫu | Nhãn đúng | Đầu ra dự đoán |
|---|---|---|---|
| MNIST | Ảnh xám 1×28×28 | Chữ số 0–9 | Một chữ số |
| CIFAR-10 | Ảnh RGB 3×32×32 | Một trong 10 lớp đồ vật hoặc động vật | Chỉ số lớp 0–9 |

Mạng nhận một batch theo thứ tự kích thước `[batch, kênh, cao, rộng]`. Pixel được đổi về thang 0–1 rồi chuẩn hóa theo công thức `(pixel - mean) / std`. MNIST dùng mean 0,1307 và std 0,3081. CIFAR-10 dùng mean RGB `[0.4914, 0.4822, 0.4465]` và std `[0.247, 0.243, 0.261]`.

Mỗi ảnh cho **10 điểm**, mỗi điểm ứng với một lớp. Nhánh FP32 trả log xác suất sau log-softmax, nhánh Posit trả logits từ lớp cuối. Khi dự đoán, lấy chỉ số điểm lớn nhất (argmax). Accuracy top-1 là tỷ lệ ảnh có nhãn dự đoán trùng nhãn đúng.

## Kiến trúc theo từng dataset

Conv tìm đặc trưng cục bộ như nét và cạnh. MaxPool thu nhỏ bản đồ đặc trưng. ReLU đưa giá trị âm về 0. Flatten trải tensor thành một vector để các lớp Linear tính điểm phân loại.

| Bước | MNIST / LeNet-5 | CIFAR-10 / CifarNet |
|---|---|---|
| Đầu vào | 1×28×28 | 3×32×32 |
| Khối 1 | Conv 5×5, padding 2 → 6×28×28; MaxPool 2×2 và ReLU → 6×14×14 | Conv 5×5, padding 2 → 8×32×32; MaxPool 2×2 và ReLU → 8×16×16 |
| Khối 2 | Conv 5×5, padding 0 → 16×10×10; MaxPool 2×2 và ReLU → 16×5×5 | Conv 5×5, padding 2 → 16×16×16; MaxPool 2×2 và ReLU → 16×8×8 |
| Chuẩn bị vector | Conv 5×5, padding 0 và ReLU → 120×1×1; flatten → 120 | Flatten → 1024 |
| Các lớp cuối | Linear 120→84, ReLU, Linear 84→10 | Linear 1024→384→192→10, ReLU sau hai lớp đầu |

CifarNet có dropout 50% trước hai lớp Linear đầu trong lúc train. Dropout được tắt khi đánh giá. Mã gốc của các mạng nằm trong thư mục `include/` của ví dụ `mnist_lenet5` và `cifar10_cifarnet` tại commit PositNN được ghim trong notebook.

## Một lượt train diễn ra thế nào?

1. Mạng nhận batch ảnh và tạo 10 điểm cho mỗi ảnh.
2. Hàm loss đối chiếu các điểm với nhãn thật. Lan truyền ngược tính hướng điều chỉnh trọng số và optimizer SGD áp dụng cập nhật.
3. Sau mỗi epoch, chương trình đánh giá trên tập test chính thức và lưu checkpoint. Khi điền bảng kết quả của lượt, lấy dòng test cuối và checkpoint cùng epoch.
4. Trong nhánh O12L10, forward, backward và gradient dùng Posit(8,2). Optimizer dùng Posit(12,2) và loss dùng Posit(10,2). Quire giữ tổng các tích trước khi làm tròn. Notebook chạy phép toán Posit/Quire bằng C++ mô phỏng trên CPU.

## Kết quả cuối cùng cần bàn giao

Mỗi lượt hoàn tất cung cấp **checkpoint trọng số, log, test loss và accuracy**. Dưới đây là số đọc được từ các log hoàn tất hiện có khi soạn tài liệu.

| Run ID | Epoch cuối | Test loss | Accuracy top-1 |
|---|---:|---:|---:|
| `mnist_t5_float` | 10 | 0,0239 | 99,31% (9.931/10.000) |
| `mnist_t5_o12_l10` | 10 | Chưa có log hoàn tất | — |
| `cifar10_t5_float` | 20 | 0,8680 | 70,14% (7.014/10.000) |
| `cifar10_t5_o12_l10` | 20 | Chưa có log hoàn tất | — |

Các ô thiếu mô tả tình trạng log lúc soạn, không phản ánh trạng thái tiến trình hiện tại. Log nằm dưới `train/results/<run_id>/training.log`. Checkpoint nằm dưới `train/third_party/posit-neuralnet/examples/<example>/runs/<run_id>/`.

Partner dùng checkpoint FP32 và Posit cùng dataset, cùng epoch cuối để triển khai **đường suy luận** trên FPGA. Ghép accuracy từ log với accuracy, ảnh/giây và năng lượng mỗi ảnh của đúng checkpoint trong bảng Vivado. Xem [hướng dẫn Vivado](thiet_ke_va_huong_dan_vivado_posit.md) để biết cách xuất trọng số, kiểm chứng kết quả và đo hiệu năng.
