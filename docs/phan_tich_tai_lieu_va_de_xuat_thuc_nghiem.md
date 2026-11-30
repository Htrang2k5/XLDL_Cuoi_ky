# Tổng hợp nghiên cứu Posit và đề xuất hướng thực nghiệm

> Tài liệu đọc định hướng cho đồ án cuối kỳ. Nội dung tổng hợp từ 21 ghi chú bài báo, README dự án giữa kỳ, README demo và dàn ý slide đã hiệu chỉnh trong `Gk_XLDL`. Các con số được gắn với nguồn bài báo hoặc kết quả nhóm; đây là phân tích trên tài liệu ghi chú hiện có, cần quay lại PDF gốc trước khi trích dẫn chính thức.

## 1. Kết luận nhanh

**Hướng chủ chốt đề xuất: PositNN của Raposo et al. [11], tập trung vào huấn luyện mixed-precision trên LeNet-5/Fashion-MNIST.** Đây là lựa chọn phù hợp nhất để tiếp tục từ đồ án giữa kỳ: bài báo dùng đúng bài toán và kiến trúc gần với demo hiện có; repo đã có thí nghiệm D chạy posit(8,2) thuần và cấu hình hỗn hợp O12L10; đồng thời ghi chú đã chỉ rõ lỗi diễn giải thường gặp: quire một mình không cứu được huấn luyện 8-bit, cần tăng độ chính xác cho loss và optimizer.

**Phương thức thực nghiệm ổn định nhất trong phạm vi hiện tại:** khóa một pipeline Fashion-MNIST/LeNet-5, chạy baseline FP32 và cấu hình PositNN O12L10 bằng cùng split, optimizer, lịch học và nhiều seed; báo cáo từng seed cùng trung bình ± độ lệch chuẩn. Trước khi mở rộng, dành một vòng kiểm tra cho dữ liệu, metric, seed và cách lưu cấu hình. Sau khi hướng chính ổn định, thử warm-up FP32 và scaling theo lớp của Lu et al. [08] thành từng ablation độc lập.

**Giới hạn cần nói thẳng:** thí nghiệm D hiện tại là fake quantization trên PyTorch, phép MAC và cross-entropy dùng FP32, không phải phép toán posit/quire bit-accurate. Nó kiểm tra xu hướng, chưa tái lập chính xác PositNN. Tài liệu đề xuất một quy trình có thể thực hiện và đánh giá ổn định trên máy hiện có; nó không chứng minh tốc độ, năng lượng hay diện tích phần cứng.

## 2. Phạm vi tài liệu đã xem

- Toàn bộ 21 ghi chú trong `Gk_XLDL/01_ghi_chu_bai_bao/`, cùng mục lục và ma trận bằng chứng.
- README tổng quan `Gk_XLDL/README.md`, README demo `Gk_XLDL/02_demo/README.md` và README slide `Gk_XLDL/04_slide/impress/README.md`.
- Dàn ý 18 slide đã hiệu chỉnh `Gk_XLDL/04_slide/Dan_y_slide_da_hieu_chinh.md`.
- Script và kết quả của thí nghiệm D để xác định chính xác cấu hình đã chạy.

Skill tên **repo scan** hiện không có trong bộ skill được cài. Theo chỉ dẫn của repo, phần khám phá cấu trúc được thực hiện với `codebase-memory`; nội dung phân tích tài liệu được kiểm tra trực tiếp từ các file Markdown vì chúng là nguồn nội dung chính.

## 3. Bức tranh chung từ 21 bài báo

### 3.1 Điều mà các bài báo cùng chỉ ra

1. **Posit không tự động tốt hơn ở mọi độ rộng bit.** Hiệu quả phụ thuộc vào `es`, phân bố trọng số/activation, mô hình, kiểu accumulator và scaling. Các trường hợp posit(8,0) sụp trên ResNet-50/ImageNet [43], VGG/ResNet [18] hoặc huấn luyện LeNet [11] là phản ví dụ quan trọng.
2. **Scaling và mixed precision thường quan trọng ngang định dạng.** Cheetah [07], Lu [08], PositNN [11], PositGAN [40], ALPS [12] và Logarithmic Posit [35] đều xử lý khác biệt phân bố giữa lớp hoặc độ nhạy giữa các giai đoạn tính toán.
3. **Quire giảm sai số tích lũy, nhưng không sửa mọi lỗi lượng tử hóa.** Nó tránh làm tròn sau mỗi phép nhân-cộng; tuy vậy, PositNN cho thấy thêm quire mà không tăng độ chính xác của loss/optimizer vẫn để huấn luyện 8-bit ở mức rất thấp [11].
4. **Lợi ích phần cứng cần đo đúng đối tượng.** Một số bài tổng hợp FPGA/ASIC hoặc mô phỏng chu kỳ; các bài khác chỉ mô phỏng số học phần mềm. Thời gian chạy Python không phải latency phần cứng. So sánh khác số bit hoặc thiếu xử lý ngoại lệ cũng không đủ để khẳng định định dạng nào hiệu quả hơn.
5. **Các kết quả mới đi theo hướng đồng thiết kế, thích ứng và đa độ chính xác.** Adaptive Posit [33], ALPS [12], Logarithmic Posit [35] và preprint SPADE [48] cho thấy nhu cầu chọn định dạng theo lớp/phần cứng thay vì dùng một posit duy nhất cho mọi tensor.

### 3.2 Những ý cần giữ khi trình bày

- Posit biểu diễn tapered, có một mã zero và một mã NaR; vùng chính xác cao phụ thuộc độ lớn nên phân phối dữ liệu và scaling ảnh hưởng trực tiếp.
- Quire/EMAC là cách cộng dồn rộng và chỉ làm tròn một lần ở cuối. Không gộp quire chuẩn với các accumulator nhỏ/xấp xỉ như nhau.
- So sánh phải ghi rõ tác vụ, dataset, số bit, `es`, có scaling hay không, cách cộng dồn, seed và phần cứng.
- Phân biệt số trong bài báo với số nhóm tự chạy. Dàn ý slide của Gk đã đính chính nhiều nhầm lẫn: Deep Positron [03] dùng MLP dữ liệu bảng, PositNN [11] là huấn luyện, warm-up/scaling theo lớp bắt nguồn từ [08], và PLAM [36] là xấp xỉ bộ nhân chứ không phải kết quả nhóm đã chạy.
- Posit Standard 2022 và cấu hình nghiên cứu trong các bài không đồng nhất. Một số bài dùng `es` tùy chọn hoặc chuẩn nháp cũ; không gọi tất cả cấu hình là cùng một chuẩn.

## 4. Bài báo chủ chốt và lý do chọn

### Đề xuất: [11] PositNN — Training Deep Neural Networks with Mixed Low-Precision Posit

PositNN là hướng chính hợp lý nhất cho đồ án cuối kỳ vì:

- **Khớp thực nghiệm hiện có:** bài dùng LeNet-5 trên Fashion-MNIST và báo cáo cấu hình posit(8,2)*; repo hiện có LeNet-5/Fashion-MNIST và thí nghiệm D.
- **Câu hỏi đo được:** liệu giữ W/A/G ở posit(8,2), nhưng tăng độ chính xác cho loss và trạng thái optimizer (O12L10), có giúp độ chính xác gần baseline FP32 hơn so với posit(8,2) thuần không?
- **Có đối chứng có ý nghĩa:** bài báo cho thấy posit(8,0) không hội tụ; quire một mình chỉ nâng accuracy tối đa đến 19.39%; quire cùng mixed precision O12L10 đạt 90.25% so với FP32 90.42% trên thiết lập của bài [11]. Không nên gộp các kết quả này thành “quire hoặc mixed precision đều đủ”.
- **Có đường mở rộng vừa sức:** sau khi tái lập xu hướng PositNN, có thể thêm warm-up và layer-wise scaling từ [08] như ablation riêng, không trộn thay đổi vào lần đầu.

### Vì sao chưa chọn [08] làm bài chủ chốt

[08] là bài quan trọng và là nguồn đúng của warm-up FP32, scaling theo lớp `S_f = 2^(center+σ)` và chọn `es` theo tensor. Kết quả ResNet-18/ImageNet đáng chú ý, nhưng tái lập đúng cần mô hình/dataset/tài nguyên lớn hơn nhiều so với demo hiện tại. Bài còn dùng round-to-zero và quy tắc đưa giá trị nhỏ hơn minpos về zero, khác với phép làm tròn RNE của Posit Standard; số epoch ImageNet cũng có mâu thuẫn giữa bảng và phần mô tả. Vì vậy [08] phù hợp làm **hướng ablation hoặc tham khảo phương pháp**, còn [11] phù hợp hơn làm điểm xuất phát khả thi.

### Câu hỏi nghiên cứu đề xuất

> Trên LeNet-5/Fashion-MNIST, cấu hình PositNN mixed-precision O12L10 giữ accuracy và độ ổn định qua seed tốt đến mức nào so với FP32 và posit(8,2) thuần trong cùng pipeline?

**Giả thuyết:** tăng độ chính xác của loss và trạng thái optimizer sẽ cải thiện hội tụ so với posit(8,2) thuần; mức chênh lệch với FP32 phải được ước lượng qua nhiều seed, không kết luận từ một run.

## 5. Phương thức thực nghiệm đề xuất

### Giai đoạn A — khóa protocol và baseline

1. Dùng Fashion-MNIST cùng một phiên bản dữ liệu, LeNet-5 của demo, cùng preprocessing và cùng split cho mọi cấu hình.
2. Tách validation từ train để theo dõi/chọn checkpoint; giữ test cho đánh giá cuối. Không chọn cấu hình bằng cách xem test lặp đi lặp lại.
3. Chốt trước 10 epoch, batch size 128, SGD momentum 0.9, learning rate khởi đầu 0.05 và cosine decay như script D hiện tại. Nếu thay đổi một tham số, ghi thành protocol mới và áp dụng đồng đều.
4. Chạy FP32 baseline trên seed 0, 1, 2; lưu metric từng epoch, cấu hình, seed, phiên bản môi trường và checkpoint. Có thể dùng 5 seed nếu thời gian cho phép.

### Giai đoạn B — chạy so sánh PositNN

Chạy cùng các seed và cùng protocol ở ba cấu hình tối thiểu:

| Nhánh | W/A/G | Loss gradient | Optimizer/master | Mục đích |
|---|---|---|---|---|
| FP32 | FP32 | FP32 | FP32 | Mốc chất lượng và độ dao động |
| Posit(8,2) thuần | Posit(8,2) | Posit(8,2) | Posit(8,2) | Đo giới hạn khi không mixed precision |
| Posit(8,2)* O12L10 | Posit(8,2) | Posit(10,2) | Posit(12,2) | Kiểm tra cấu hình chính theo [11] |

Nếu nguồn lực cho phép, thêm FP16 thuần làm mốc phụ. Không thay đồng thời kiến trúc, dataset và số học.

### Giai đoạn C — phân tích và mở rộng

- Báo accuracy cuối, accuracy tốt nhất theo validation, loss theo epoch và thời điểm dừng; báo từng seed, trung bình ± độ lệch chuẩn và chênh lệch tuyệt đối so với FP32.
- Theo dõi NaN/Inf, gradient bằng 0 hoặc cập nhật trọng số không đổi để giải thích lỗi hội tụ.
- Sau khi tái lập được chênh lệch giữa hai nhánh posit, thử **một yếu tố mỗi lần**: warm-up FP32, layer-wise scaling theo [08], hoặc thay `es`. Giữ một cấu hình PositNN làm mốc cố định.
- Nếu test đã được dùng để điều chỉnh protocol, phải ghi nhận và tạo đánh giá cuối theo quy tắc đã chốt; không trình bày test như một tập hoàn toàn chưa đụng tới.

### Tiêu chí kết luận

- **Hội tụ ổn định:** các seed đều học tốt hơn mức ngẫu nhiên 10%, không có run lỗi bị bỏ qua mà thiếu ghi chú.
- **Chất lượng:** chênh lệch O12L10–FP32 được báo theo seed và mean ± SD; không gọi “tương đương” nếu chưa đặt trước ngưỡng chấp nhận và kiểm định phù hợp.
- **Tính tái lập:** cấu hình, split, seed, script, log và phiên bản dữ liệu đủ để chạy lại.
- **Phạm vi tuyên bố:** đây là kiểm chứng trên mô phỏng fake quantization nếu vẫn dùng phép toán hiện tại; không suy ra lợi ích phần cứng.

## 6. Đối chiếu với demo và slide hiện có

Thí nghiệm D hiện tại (`Gk_XLDL/02_demo/06_expD_lowprec_training.py`) chạy 10 epoch, batch 128, SGD momentum 0.9, learning rate 0.05 theo cosine decay và chỉ seed 0. Kết quả hiện ghi: FP32 **90.66%**, posit(8,2) thuần **82.40%**, posit(8,2)* O12L10 **90.07%**, posit(8,0) thuần **10.00%**. Đây là dữ liệu một run; không có mean hay độ lệch chuẩn. Script đang tính accuracy trên **test sau mỗi epoch**, nên hãy coi các kết quả cũ là thăm dò; ở lượt thực nghiệm tiếp theo cần tạo validation từ train và chỉ dùng test cho đánh giá cuối.

Script mô phỏng làm tròn W/A/G/L/O trong PyTorch nhưng conv/linear MAC và cross-entropy dùng FP32. Vì vậy:

- Dùng các số trên để **minh họa xu hướng** và xác định cấu hình đáng chạy tiếp.
- Không ghi rằng nhóm đã tái lập chính xác PositNN hoặc đã thực hiện quire chuẩn.
- Không dùng `time_s` làm bằng chứng posit chậm/nhanh hơn phần cứng.
- Trước khi viết kết quả cuối, chạy lại baseline và ba nhánh trên cùng các seed; lưu kết quả mới tách khỏi JSON cũ để giữ lịch sử.

### Gợi ý đồng bộ với slide

- Slide về tổng quan huấn luyện: ghi đúng PositNN [11] là bài huấn luyện và phân biệt với nghiên cứu suy luận trùng tên.
- Slide về phương pháp: trình bày `W/A/G = P(8,2)`, `L = P(10,2)`, `O = P(12,2)`; giải thích loss/optimizer cần thêm độ chính xác vì gradient nhỏ và cập nhật có thể bị lượng tử hóa mất.
- Slide kết quả: tách cột **Bài báo [11]** khỏi **Nhóm tự chạy (seed 0, fake quantization)**. Không đặt hai số như phép so sánh trực tiếp vì protocol và phép toán khác nhau.
- Slide hướng tiếp theo: ưu tiên chạy seed 1, 2 (hoặc nhiều hơn) cho D, tính mean ± SD, sau đó mới thêm [08] warm-up/scaling hoặc [36] PLAM.
- README giữa kỳ cho biết bản nội dung đã hiệu chỉnh là nguồn slide chính; PDF/Word cũ có thể chưa đồng bộ. Khi cập nhật slide chính, dùng `Dan_y_slide_da_hieu_chinh.md` và rà nhãn nguồn/số liệu trước khi xuất.

## 7. Kế hoạch làm tiếp theo, theo thứ tự

1. Tạo `01_literature/selection_matrix.md` và `research_protocol.md` từ đề xuất trong tài liệu này; xác nhận dataset, split, metric và ngưỡng so sánh.
2. Chạy lại FP32 trên seed 0–2, kiểm tra độ khớp với mốc hiện có và lưu manifest.
3. Chạy Posit(8,2) thuần và O12L10 trên đúng các seed, tách output mới.
4. Tổng hợp biểu đồ loss/accuracy và bảng mean ± SD; viết rõ fake quantization và giới hạn phép toán.
5. Chỉ sau đó thử một ablation của [08] (warm-up **hoặc** layer-wise scaling), rồi cân nhắc PLAM [36] như mở rộng độc lập.
6. Cập nhật slide từ kết quả run đã khóa và kiểm tra mọi con số có nhãn nguồn.

## 8. Ghi chú về độ tin cậy

- Bài đã qua bình duyệt và có kết quả phù hợp trực tiếp: [11] (ICASSP), [08] (SoCC/IEEE TC), [12] (CVPR Workshops), [18] (CoNGA), [35] (DAC), cùng các bài hội nghị/tạp chí nêu trong ma trận dưới đây.
- Một số nguồn chỉ là preprint hoặc báo cáo môn học, đặc biệt [48] SPADE (preprint có các lỗi nội tại đã ghi nhận) và [42] (báo cáo đồ án Harvard). Dùng làm hướng tham khảo, không làm bằng chứng trung tâm nếu chưa kiểm PDF gốc.
- Ma trận cuối bên dưới là bản rút gọn để chọn hướng, không thay thế việc trích bài gốc. Mỗi ô kết quả chỉ nhắc một phát hiện đại diện và kèm mã bài để truy ngược ghi chú/PDF.

## 9. Bảng so sánh 21 bài báo

| Mã / bài báo | Năm / loại bằng chứng | Bài toán và phương pháp chính | Kết quả hoặc đóng góp đại diện trong ghi chú | Điểm mạnh khi tham khảo | Hạn chế / độ phù hợp với đồ án cuối kỳ |
|---|---|---|---|---|---|
| [01] Langroudi — Fixed-Point vs Posit | 2018, workshop/arXiv | Lưu trọng số CNN bằng posit; tính vẫn FP32 | Sai lệch <1% với ít bit hơn fixed ở các mô hình thử | Mở đầu hướng suy luận posit, đối chiếu PTQ | Không kiểm tra số học posit lúc tính; bài ngắn |
| [03] Carmichael — Deep Positron | 2019, DATE | FPGA EMAC/quire; suy luận MLP dữ liệu bảng | Posit 8-bit bằng hoặc hơn float/fixed 8-bit trên ba dataset nhỏ | Minh họa EMAC và phần cứng thật | Không phải CNN; dataset nhỏ; chỉ suy luận |
| [04] Carmichael — Performance–Efficiency Trade-off | 2019, CoNGA | So fixed/float/posit 5–8 bit cùng EMAC | Posit/float gần nhau ở 8 bit; `es` và số bit ảnh hưởng accuracy/EDP | Đánh giá nhiều metric và cấu hình | Mạng FC nhỏ; chọn tốt nhất sau quét |
| [05] Murillo — Template-Based Posit Multiplier | 2019, arXiv | Bộ nhân posit mọi `es`; sigmoid gần đúng; demo huấn luyện | Posit(8,0) thất bại trên CIFAR-10 nhưng gần FP32 trên MNIST | Cho thấy đánh đổi es và hàm kích hoạt bitwise | MLP đồ chơi; phép sigmoid xấp xỉ; chi phí phần cứng so sánh chưa hoàn toàn ngang |
| [06] Langroudi — Training on the Edge | 2019, arXiv ngắn | Huấn luyện MLP bằng posit/float 16/32 bit | Posit16 hơn float16 thuần khoảng 5–6 điểm trên MNIST/Fashion-MNIST | Có 10 lần chạy độc lập | MLP nhỏ; float16 không loss scaling/master weights hiện đại |
| [07] Langroudi — Cheetah | 2019, arXiv | Co-design software/FPGA, rounding và linear scaling | Scaling cải thiện mạnh lượng tử hóa 5-bit; CIFAR-10 posit 5-bit vượt float/fixed trong cấu hình khảo sát | Nối kết mô hình, quantization và phần cứng | Nhiều kết quả là best-of-sweep; chưa phải protocol đơn giản để tái lập toàn phần |
| [08] Lu — Training DNNs Using Posit | 2019/2021, SoCC và tạp chí | Warm-up FP32, layer-wise scaling, `es` riêng cho gradient | ResNet-18 ImageNet: posit16 71.09% so FP32 71.02% theo bài | Phương pháp huấn luyện cụ thể, bài chính thức | ImageNet tốn nguồn lực; round-to-zero khác RNE; có mâu thuẫn epoch |
| [11] Raposo — PositNN | 2021, ICASSP | Huấn luyện bit-accurate mô phỏng, quire và mixed precision | Fashion-MNIST LeNet: FP32 90.42%, O12L10 90.25%; quire đơn lẻ không đủ | **Khớp nhất với demo và câu hỏi đồ án; cấu hình rõ, mã nguồn được ghi** | Bài chỉ 1 lần chạy; chạy CPU chậm; nhóm demo hiện fake quantization |
| [12] Langroudi — ALPS | 2021, CVPR Workshops | Generalized posit, tự chọn tham số theo kurtosis/SQNR | Trên CIFAR-10 5-bit ResNet-50, GP hơn posit chuẩn ~41.63 điểm trong cấu hình bài | Mở rộng thích ứng theo lớp, có lý giải định lượng | Phương pháp/phần cứng phức tạp; phần cứng mô phỏng; 5-bit vẫn xa FP32 |
| [18] Desrentes — Posit8 Decompression | 2022, CoNGA | Lưu Posit8, giải nén sang FP16 để tính trên phần cứng có sẵn | Posit8.1/8.2 giữ kết quả tốt hơn nhiều so với es=0 ở một số mạng | Hướng triển khai thực dụng không cần ALU posit | Phụ thuộc thiết kế Kalray; không huấn luyện; có lỗi số liệu bảng được ghi chú |
| [21] Cococcioni — RISC-V Vectorization | 2021, tạp chí | Vector hóa phép toán posit và biểu diễn truyền dữ liệu | Posit8 gần FP32 trên GTSRB trong thử nghiệm; hàm vector hóa nhanh hơn bản naive | Nối số học với ISA/vector | Đo trên simulator, speedup so naive posit chứ không phải float |
| [27] Nakahara — Small Quire MAC | 2022, tạp chí | Quire floating-point nhỏ với độ chính xác hữu hạn | Quire 15-bit đạt accuracy như quire 63-bit trong thiết lập ResNet-9; MAC giảm diện tích | Minh họa đánh đổi chi phí/độ chính xác accumulator | Một mạng, một cấu hình; không còn quire chính xác tuyệt đối |
| [33] Langroudi — Adaptive Posit | 2020, CVPRW | Chỉnh regime bias và độ dài regime theo lớp | ResNet-50 CIFAR-10 5-bit: 51.49% so posit 15.18% | Cảnh báo posit chuẩn thấp bit có thể sụp và mở hướng thích ứng | Một số dataset/mạng không cải thiện; tính toán vẫn FP32 |
| [35] Ramachandran — Logarithmic Posit | 2024, DAC | LP/LPQ/LPA: định dạng log-tapered, tìm cấu hình và PE mixed-bit | CNN ImageNet giảm trung bình ~0.94 điểm trong bảng; hỗ trợ 2/4/8-bit | Công trình mới, gồm ViT và thiết kế phần cứng | Tìm kiếm di truyền; phần cứng tổng hợp/mô phỏng; ViT-B giảm 4.39 điểm |
| [36] Murillo — PLAM | 2021, IEEE TETC | Bộ nhân posit xấp xỉ theo log Mitchell | Giảm diện tích/công suất bộ nhân 32-bit so bộ nhân posit chính xác trong ASIC bài báo | Mở rộng rõ ràng sau khi baseline posit được khóa | Nhân có sai số tối đa 11.1%; chưa chạy trong demo; không chứng minh lợi ích toàn mạng |
| [40] Ho — Posit Arithmetic for GANs | 2021, DATE | Posit8/16 mixed precision, weight scaling, loss scaling | P8+ gần FP16 ở nhiều GAN; FP8 thất bại mạnh ở một số tác vụ | Kiểm tra tác vụ sinh nhạy với số học | Mô phỏng, cộng dồn FP32 thay quire; phức tạp hơn scope hiện tại |
| [42] Wan — Posit Speech Recognition | 2018, báo cáo môn học | Lượng tử hóa tham số RNN tiếng nói | Posit8 gần WER FP32 trong hai mô hình được thử | Một ví dụ ngoài thị giác máy tính | Không bình duyệt; activation vẫn FP32; cẩn trọng so sánh phần cứng |
| [43] Johnson — Rethinking Floating Point | 2018, preprint | Tapered posit, quire/EMA và nhân log-ELMA | ResNet-50: posit(8,1) gần FP32; posit(8,0) sụp trong cấu hình bài | Giải thích vai trò riêng của `es`, quire và nhân log | Bản work-in-progress; vài so sánh không trực tiếp |
| [44] Ciocirlan — POSAR | 2021, arXiv; FPGA thật | Thay FPU Rocket bằng đơn vị posit, đánh giá ứng dụng | P32 có trường hợp nhanh hơn nhưng tốn LUT/DSP hơn; P8 sai ở một số workload | Phản biện cân bằng, có phần cứng thật | Chưa xác nhận hội nghị chính thức; không có quire; ghi chú phát hiện lỗi số liệu trong bài |
| [46] Alouani — Posit Robustness | 2021, VLSID/arXiv | Tiêm lỗi bit, so độ bền posit và FP32 | Posit ít sai hơn trong >95% trường hợp lật một bit ở thí nghiệm | Góc nhìn reliability khác accuracy | Chỉ 32-bit; lỗi được tiêm vào đầu vào, không phải datapath DNN |
| [48] Kumar — SPADE | 2026, preprint | Datapath SIMD posit 8/16/32-bit dùng chung | Đề xuất một MAC hỗ trợ 1×P32/2×P16/4×P8 | Xu hướng phần cứng multi-precision mới | Preprint chưa bình duyệt, nhiều điểm không nhất quán; không chọn làm bằng chứng chính |
