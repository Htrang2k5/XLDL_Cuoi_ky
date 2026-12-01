# Bàn giao kết quả PositNN Bảng 5

| Dataset | Nhánh | Epoch | Top-1 test | Test loss | Checkpoint |
|---|---|---:|---:|---:|---|
| MNIST | FP32 | 10 | 99,31% | 0,0239 | [FP32](mnist_t5_float/model_epoch_10_float.pt) |
| MNIST | Posit O12L10 | 10 | 99,13% | 0,0255 | [Posit](mnist_t5_o12_l10/model_epoch_10_posit.dat) |
| CIFAR-10 | FP32 | 20 | 70,14% | 0,8680 | [FP32](cifar10_t5_float/model_epoch_20_float.pt) |
| CIFAR-10 | Posit O12L10 | — | Chưa có kết quả cuối | — | — |

Mỗi thư mục có checkpoint epoch cuối và log của cùng lượt train. MNIST đủ cả hai nhánh để bắt đầu Vivado. CIFAR-10 hiện có baseline FP32. Kiểm tra các bản sao bằng `shasum -a 256 -c SHA256SUMS` từ thư mục này.

Dùng loader LibTorch của ví dụ tương ứng cho `.pt` và loader PositNN với định dạng lưu Posit(12,2) cho `.dat` của O12L10. Trước khi xuất trọng số cho FPGA, đối chiếu dự đoán từ checkpoint với log. Xem [kiến trúc và cách đọc kết quả](../../docs/kien_truc_va_ket_qua_train_positnn.md), [hướng dẫn Vivado](../../docs/thiet_ke_va_huong_dan_vivado_posit.md) và [phiên bản mã nguồn trong notebook](../../train/02_tai_lap_positnn_fashion_mnist.ipynb).
