# Thiết kế Vivado từ checkpoint PositNN

Partner phụ trách phần FPGA: nhận checkpoint từ notebook, triển khai **đường suy luận đầy đủ** từ tensor ảnh đã chuẩn hóa đến nhãn dự đoán, rồi báo cáo accuracy, độ trễ, thông lượng, tài nguyên và năng lượng trên mỗi ảnh. Người phụ trách notebook bàn giao checkpoint và log. Kết quả huấn luyện trên CPU và kết quả suy luận FPGA dùng chung mã lượt chạy để đối chiếu.

## 1. Chốt các lượt chạy cần đánh giá

Notebook 02 hiện bật Bảng 5. Ưu tiên **MNIST/LeNet-5**, sau đó **CIFAR-10/CifarNet**. Chỉ thêm Fashion-MNIST khi đã có đủ hai checkpoint của cặp đó.

| Dataset và mạng | Checkpoint FP32 | Checkpoint Posit O12L10 |
|---|---|---|
| MNIST / LeNet-5 | `mnist_t5_float` | `mnist_t5_o12_l10` |
| CIFAR-10 / CifarNet | `cifar10_t5_float` | `cifar10_t5_o12_l10` |
| Fashion-MNIST / LeNet-5 nếu chạy thêm | `fashion_t2_float` | `fashion_t4_o12_l10` |

So sánh hai nhánh **trong từng dataset**, cùng tập test và quy tắc chọn checkpoint. Ưu tiên checkpoint epoch cuối (MNIST/Fashion-MNIST 10, CIFAR-10 20) để khớp kết quả cuối trong log. Nếu lượt Posit chưa xong, partner có thể triển khai và kiểm thử với vector mẫu hoặc checkpoint FP32 trước. Chỉ đưa kết quả đó vào bảng chính khi đúng checkpoint của lượt được ghi trong bảng.

## 2. Gói bàn giao từ notebook

1. Lấy log ở `CK_XLDL/train/results/<run_id>/training.log`. Notebook đặt checkpoint dưới `CK_XLDL/train/third_party/posit-neuralnet/examples/<example>/runs/<run_id>/`. Đối chiếu dòng đường dẫn lưu trong log, epoch và tệp thực tế. Sao chép checkpoint đã ghi xong sang thư mục riêng.
2. Tạo manifest cho mỗi lượt gồm run ID, dataset, commit PositNN/Universal, epoch, tên và SHA-256 checkpoint, loss/accuracy cuối, số ảnh test và thời gian train nếu đã đo. Ô thiếu dữ liệu ghi “chưa đo”.
3. Dùng loader C++ tương ứng với từng định dạng checkpoint để nạp mạng. Dùng chính hàm forward/test của ví dụ để xuất thứ tự lớp, shape, tham số, trọng số, bias và đầu ra tham chiếu. Với Posit, xuất **mã bit thật ở định dạng dùng cho forward**, rồi kiểm chứng các mã đã xuất tái tạo được kết quả. Tránh chuyển qua số thập phân rồi lượng tử hóa lại mà chưa kiểm tra tương đương.
4. Xuất cùng thứ tự ảnh và nhãn cho hai nhánh. Ghi rõ cách layout tensor và chuẩn hóa. Theo mã train, MNIST dùng mean/std 0.1307/0.3081, Fashion-MNIST 0.2860/0.3300, CIFAR-10 chuẩn hóa theo từng kênh. Lấy các tham số CIFAR-10 trực tiếp từ mã đã build. Xuất cả đầu vào đã mã hóa, đầu ra từng lớp cho một tập debug nhỏ, và nhãn dự đoán tham chiếu cho toàn tập test.

## 3. Kiến trúc FPGA

```text
Ảnh đã chuẩn hóa/mã hóa → Bộ đệm ảnh → Bộ điều khiển lớp
    → Conv / Linear + bias → ReLU / Pool theo đúng đồ thị
    → Bộ đệm activation → Lặp qua các lớp → Điểm 10 lớp → Argmax
```

- Đọc định nghĩa mạng và hàm test trong từng ví dụ PositNN để lấy chính xác thứ tự lớp, stride, padding, pooling, flatten và phép biến đổi điểm cuối. LeNet-5 dùng chung kiến trúc cho MNIST và Fashion-MNIST, với hai bộ trọng số riêng. CifarNet cần đồ thị và tensor riêng. Chỉ bỏ phép biến đổi điểm cuối nếu chứng minh nhãn và cách xử lý đồng hạng giữ nguyên.
- Dùng bộ điều khiển lớp và một khối MAC tái sử dụng để giảm tài nguyên. Lưu trọng số và activation bằng BRAM hoặc bộ nhớ ngoài nếu thiếu chỗ. Nếu dùng bộ nhớ ngoài, các lần truy cập trong forward phải nằm trong cửa sổ đo. Nạp checkpoint trước khi đo chế độ chạy ổn định. Ghi riêng chi phí nạp lần đầu nếu cần.
- **Posit:** theo đúng đường forward O12L10, kiểm tra nơi dùng Posit(8,2), nơi cộng vào Quire, vị trí cộng bias, chuyển kiểu và làm tròn. Dùng Universal ở commit notebook với `QUIRE_MODE=1` làm oracle. Xác định độ rộng accumulator theo **tích vô hướng dài nhất của toàn mạng**, kể cả bias nếu cộng trong Quire. Con số dành cho cửa sổ 25 phần tử ở thiết kế cũ không áp dụng cho mọi lớp.
- **FP32:** dùng IP FP32, ghi rõ dùng FMA hay nhân và cộng riêng, cách cộng dồn và xử lý subnormal. Khác biệt giữa IP và thứ tự cộng của LibTorch phải được đánh giá bằng sai số điểm số và tỷ lệ khớp nhãn.
- Dùng giao diện `valid/ready` cho luồng ảnh và kết quả. Bắt đầu với batch 1, cùng số luồng xử lý, cùng FPGA, clock và phạm vi I/O. Giữ ổn định cấu hình khi so sánh. Nếu tăng song song hoặc đổi bộ nhớ cho một nhánh, ghi rõ đó là cấu hình được tối ưu riêng.
- Loss 10 bit và optimizer 12 bit thuộc quá trình train. Kết quả FPGA của tài liệu này đánh giá **suy luận từ mô hình đã train**. Đánh giá hiệu suất huấn luyện trên FPGA cần thêm backward, gradient, loss và cập nhật trọng số, rồi đo giây/epoch và joule/epoch trên triển khai đó.

## 4. Chạy Vivado từ mô phỏng đến báo cáo

1. **Môi trường.** Dùng Windows/Linux x86-64 có Vivado và ghi phiên bản, giấy phép, part/package/speed grade. Có thể chạy implementation với mã FPGA khi chưa có board. Đề xuất lưu RTL, testbench, script, XDC và báo cáo dưới `CK_XLDL/hardware/`. [Hệ điều hành được AMD hỗ trợ](https://docs.amd.com/r/en-US/ug973-vivado-release-notes-install-license/Supported-Operating-Systems)
2. **Tạo project.** Chọn RTL Project và part; thêm RTL vào Design Sources, testbench vào Simulation Sources và clock vào Constraints. Ví dụ với cổng `clk`, XDC là `create_clock -name clk -period 10.000 [get_ports clk]`. Đây là mục tiêu 100 MHz; thay đổi theo board và mức timing mà cả hai nhánh đạt được.
3. **Kiểm chứng chức năng.** Mô phỏng từ khối MAC, đến một lớp, rồi toàn mạng. Dùng vector 0, số âm, triệt tiêu, ca biên, sau đó dùng tensor thật. Testbench so với tham chiếu từng lớp để bắt lỗi layout, padding và rounding. Với hệ thống hoàn chỉnh, xuất nhãn, số ảnh đúng, tỷ lệ nhãn khớp phần mềm và sai số logits nếu có. Nếu chỉ mô phỏng một tập con, ghi chính xác số ảnh và dùng lại đúng tập con cho hai nhánh. Chỉ ghi “accuracy toàn test” khi đã đánh giá toàn tập.
4. **Implementation.** Chạy Run Synthesis → Run Implementation → Open Implemented Design. Kiểm tra DRC, setup/hold và các đường chưa có ràng buộc. Xuất `report_utilization -file utilization.rpt` và `report_timing_summary -file timing.rpt` riêng cho từng nhánh. Nếu một nhánh thiếu timing, sửa pipeline hoặc chọn lại clock chung và chạy cả hai. [AMD UG906](https://docs.amd.com/r/en-US/ug906-vivado-design-analysis/Implementation-Log)
5. **Đo theo ảnh.** Đếm từ lúc nhận beat đầu tiên của ảnh đến lúc nhãn hợp lệ. Ghi latency của một ảnh với bên nhận luôn sẵn sàng. Đo throughput riêng bằng số nhãn trả về chia cho thời gian trong cửa sổ hoạt động ổn định khi cấp liên tục. Báo rõ phép chuẩn hóa và mã hóa trên host nằm ngoài cửa sổ. Nếu benchmark thêm đường từ ảnh thô trên host đến nhãn, ghi thành số đo hệ thống riêng.
6. **Công suất.** Chạy mô phỏng timing sau implementation với chuỗi ảnh đại diện từ tập test, cùng điều kiện đầu vào và clock. Dùng `open_saif`, `log_saif`, chạy mô phỏng rồi `close_saif`. Nạp SAIF đúng thiết kế trong Report Power, kiểm tra instance mapping và ghi mức độ ánh xạ. Dùng cùng điều kiện điện áp và nhiệt độ. Ghi W động và W tổng ước lượng riêng. Tính **mJ/ảnh = W trung bình / ảnh mỗi giây × 1000**, lấy công suất và thông lượng trong cùng chế độ chạy. [AMD UG900 về SAIF](https://docs.amd.com/r/en-US/ug900-vivado-logic-simulation/Generating-SAIF-Dumping), [AMD UG907 về công suất](https://docs.amd.com/r/en-US/ug907-vivado-power-analysis-optimization)
7. **Nếu có board.** Nạp bitstream và trọng số, chạy ảnh thật, đếm chu kỳ trên FPGA và đọc cảm biến rail hoặc nguồn toàn board. Lặp nhiều lượt, ghi phạm vi đo và mức idle. Lưu kết quả đo thực tế bằng cột hoặc bảng riêng với số ước lượng từ Vivado.

## 5. Bảng kết quả và điều kiện nghiệm thu

Mỗi hàng đại diện cho một checkpoint. Nếu dùng chung bitstream giữa MNIST và Fashion-MNIST, ghi cùng ID bitstream nhưng dùng đúng trọng số và ảnh của từng dataset.

| Dataset / run ID / epoch | Loss / accuracy test từ notebook | Accuracy RTL/board / số ảnh | Nhãn khớp oracle | Clock / WNS | ms/ảnh | ảnh/s | LUT / FF / DSP / BRAM | W động / W tổng | mJ/ảnh | Nguồn số liệu |
|---|---|---|---|---|---|---|---|---|---|---|
| MNIST FP32 | — | — | — | — | — | — | — | — | — | — |
| MNIST O12L10 | — | — | — | — | — | — | — | — | — | — |
| CIFAR-10 FP32 | — | — | — | — | — | — | — | — | — | — |
| CIFAR-10 O12L10 | — | — | — | — | — | — | — | — | — | — |

- [ ] Mỗi cặp có manifest truy ngược được về log huấn luyện, checksum checkpoint và tập test.
- [ ] Toàn bộ forward được kiểm chứng tới nhãn dự đoán. Có log đối chiếu từng lớp cho các ca sai và báo rõ chênh lệch accuracy so với phần mềm.
- [ ] Có báo cáo timing và tài nguyên, cửa sổ đo hiệu năng, SAIF hoặc log đo board và cách tính năng lượng.
- [ ] Báo cáo đánh đổi accuracy, throughput, LUT/DSP và năng lượng trong từng cặp. Ghi rõ hai nhánh dùng checkpoint huấn luyện riêng và khác độ rộng bit. Kết quả so sánh hai cấu hình cụ thể trong đồ án.
- [ ] Nếu mới xong một khối MAC hoặc một lớp, báo mốc đó trong phần kiểm thử thành phần. Các ô cấp mô hình tương ứng ghi “chưa đo”.

Tài liệu là đặc tả triển khai và bàn giao. Các con số trong bảng sẽ được điền từ log notebook và kết quả chạy Vivado hoặc board.
