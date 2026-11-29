# Kế hoạch đồ án cuối kỳ Xử lý dữ liệu

> **Mục tiêu:** chọn một phương pháp chủ chốt từ bài báo về Posit, xây dựng dữ liệu và quy trình thực nghiệm phù hợp, tái lập phương pháp theo đúng thứ tự tác giả mô tả, so sánh với baseline, sau đó thử một số phương pháp mở rộng từ các bài báo khác trên cùng bài toán thực tế. Chuẩn bị báo cáo và slide có thể truy vết từ số liệu gốc.

## 1. Bối cảnh và điểm xuất phát

Thư mục `../Gk_XLDL/` là nền nghiên cứu giữa kỳ: có ghi chú 21 bài báo, bản PDF bài báo, demo Fashion-MNIST/LeNet-5, thư viện mô phỏng Posit và các kết quả A–E. Hãy dùng nó làm tài liệu tham khảo, không xem các thí nghiệm hiện có như tái lập hoàn chỉnh bài báo.

Các giới hạn đã được ghi nhận trong `Gk_XLDL/02_demo/README.md`:

- Thí nghiệm hiện tại không tái lập toàn bộ thuật toán của 21 bài báo.
- Một số phép tính dùng fake quantization hoặc xấp xỉ FP64; chúng không tương đương thực thi Posit/quire chính xác ở mọi phép toán.
- Thí nghiệm huấn luyện có ít seed/cấu hình để kết luận thống kê.
- Thời gian mô phỏng trên máy cá nhân không chứng minh tốc độ, năng lượng hay diện tích phần cứng Posit.

Vì vậy, đồ án cuối kỳ cần tuyên bố rõ phần nào là **tái lập**, phần nào là **xấp xỉ**, và phần nào là **mở rộng của nhóm**.

## 2. Mục tiêu và câu hỏi nghiên cứu

### Mục tiêu

1. Chọn một bài báo và một phương pháp chính có thể thực hiện trong giới hạn thời gian, thiết bị và dữ liệu.
2. Tạo pipeline dữ liệu có kiểm tra, phiên bản và mô tả đầy đủ.
3. Tái lập baseline và phương pháp chính theo đúng quy trình trong bài báo trong phạm vi có thể.
4. Định lượng chênh lệch so với baseline và đối chiếu với kết quả được công bố.
5. Thử các phương pháp tiên tiến phù hợp từ các bài khác, từng phương pháp một, để đánh giá thêm trên cùng bài toán.
6. Công bố mã nguồn, cấu hình, log, số liệu, biểu đồ và slide có thể kiểm tra lại.

### Câu hỏi nghiên cứu mẫu

- Với cùng dữ liệu và kiến trúc, phương pháp Posit được chọn giữ chất lượng dự đoán ở mức nào so với FP32/FP16 hoặc baseline gốc?
- Thành phần nào của phương pháp đóng góp nhiều nhất: warm-up, layer-wise scaling, chọn `es`, mixed precision, quire hay phương pháp khác?
- Phần mở rộng cải thiện chỉ số nào, và phải trả giá bằng bộ nhớ, thời gian chạy hay độ phức tạp nào?
- Kết quả có ổn định qua nhiều seed và các cách chia dữ liệu không?

Chốt câu hỏi nghiên cứu sau khi chọn bài báo và bài toán. Không nên đưa quá nhiều phương pháp vào một lần chạy: mỗi phần mở rộng phải trả lời một câu hỏi riêng.

## 3. Quy trình chọn bài báo và phương pháp

Lập danh sách rút gọn từ `Gk_XLDL/01_ghi_chu_bai_bao/00_MUC_LUC_va_MA_TRAN_BANG_CHUNG.md`. Với mỗi ứng viên, đọc bài PDF gốc và điền bảng sau:

| Tiêu chí | Cần xác minh |
|---|---|
| Phương pháp | Thuật toán, thứ tự các bước, giả định và các thành phần bắt buộc |
| Dữ liệu | Dataset, nguồn tải, giấy phép, cách tiền xử lý/chia tập, khả năng tiếp cận |
| Mô hình | Kiến trúc, tham số, checkpoint hoặc mã nguồn tham chiếu |
| Cấu hình | Optimizer, learning rate, batch, epoch, seed, phần cứng, thư viện |
| Đánh giá | Chỉ số, baseline, số lần chạy, cách tính sai số và cách trình bày kết quả |
| Khả năng tái lập | Có mã/dữ liệu không? Những chi tiết nào còn thiếu hoặc mơ hồ? |
| Khả năng mở rộng | Có phương pháp bổ trợ từ bài khác để thử trên cùng bài toán không? |
| Rủi ro | Tài nguyên, thời gian chạy, tính tương thích, giới hạn giấy phép/dữ liệu |

Chấm mỗi tiêu chí 1–5 và ghi bằng chứng/trang PDF. Chọn bài có phương pháp cốt lõi rõ, dữ liệu lấy được, baseline chạy được và phạm vi vừa sức. Bài [08] về huấn luyện DNN bằng Posit là một ứng viên để thẩm định vì ghi chú hiện có mô tả warm-up, layer-wise scaling và lựa chọn `es`; chưa chốt bài này cho đến khi kiểm tra PDF/mã nguồn/dữ liệu gốc và khả năng chạy thực tế. Bài [48] SPADE là preprint có các điểm không nhất quán đã ghi trong ghi chú, nên nếu dùng thì chỉ phù hợp làm hướng tham khảo/đối chiếu có cảnh báo, không làm bằng chứng chính mà chưa xác minh.

### Cổng quyết định trước khi chốt đề tài

- [ ] Có thể diễn đạt một câu hỏi nghiên cứu hẹp và đo được.
- [ ] Có thể lấy hợp pháp dữ liệu hoặc tạo dữ liệu phù hợp.
- [ ] Có baseline và chỉ số đánh giá xác định trước.
- [ ] Có thể chạy tối thiểu một lần đầy đủ trên máy/tài nguyên sẵn có.
- [ ] Thuật toán chính đủ chi tiết để triển khai tuần tự; điểm thiếu đã được ghi ra.
- [ ] Có ít nhất một phương pháp mở rộng khả thi và không làm vỡ phạm vi.
- [ ] Có kế hoạch dự phòng nếu dữ liệu, mã nguồn hoặc tài nguyên gặp trở ngại.

## 4. Nguyên tắc tái lập công bằng

1. **Đọc bài gốc trước khi cài đặt.** Trích từng bước thuật toán, định nghĩa dữ liệu, metric và cấu hình; lưu số trang hoặc mục tương ứng.
2. **Tách hai mục tiêu:** tái lập theo đúng bài báo và thích nghi cho dữ liệu/bài toán của nhóm. Không trộn kết quả của hai chế độ.
3. **Khóa baseline trước.** Chạy baseline FP32/chuẩn trước, kiểm tra pipeline dữ liệu và metric rồi mới bật phương pháp Posit.
4. **Thay một yếu tố mỗi lần.** Lưu cấu hình độc lập cho từng ablation/phương pháp mở rộng.
5. **Không nhìn test trong lúc chọn mô hình.** Dùng train/validation để chọn cấu hình; chỉ mở test ở lần đánh giá cuối theo protocol đã định.
6. **Chạy nhiều seed nếu tài nguyên cho phép.** Báo cáo từng seed, trung bình và độ lệch chuẩn; không suy diễn ý nghĩa thống kê từ một lần chạy.
7. **Kiểm tra số học.** Đối chiếu bộ mã hóa/lượng tử hóa với thư viện tham chiếu như SoftPosit nếu phù hợp; nêu rõ phép toán nào vẫn ở FP32/FP64.
8. **So sánh cùng điều kiện.** Dùng cùng split, kiến trúc, số epoch, scheduler và quy tắc chọn checkpoint khi so sánh định dạng số.
9. **Ghi sai khác với bài báo.** Ví dụ: phiên bản dataset, batch, GPU/CPU, số epoch, cách làm tròn, warm-up, scaling hoặc số seed.
10. **Không gọi thời gian Python là hiệu năng phần cứng.** Muốn tuyên bố latency/energy/area phần cứng phải đo bằng implementation và phương pháp đo tương ứng.

## 5. Kế hoạch công việc theo giai đoạn

Thời điểm cụ thể sẽ điền sau khi biết deadline của môn. Các giai đoạn có tiêu chí hoàn thành để dễ điều chỉnh tiến độ.

### Giai đoạn 0 — Khởi tạo và chốt phạm vi

- Đọc README và các ghi chú bài báo liên quan trong `Gk_XLDL`.
- Lập bảng ứng viên bài báo, chấm tiêu chí, chọn một bài chính và tối đa 1–3 hướng mở rộng.
- Viết câu hỏi nghiên cứu, giả thuyết, metric chính, điều kiện thành công và rủi ro.
- Ước lượng dung lượng dữ liệu, thời gian một run, số seed và bộ nhớ cần dùng.
- **Đầu ra:** `01_literature/selection_matrix.md`, `01_literature/research_protocol.md`.
- **Hoàn thành khi:** đề tài có phạm vi, dữ liệu, baseline, metric và kế hoạch dự phòng được chốt.

### Giai đoạn 1 — Khảo sát sâu bài báo và protocol

- Đọc PDF gốc, ghi pipeline từng bước theo đúng thứ tự tác giả.
- Ghi rõ mọi cấu hình, giả định, phép toán, pseudo-code, bảng/hình cần đối chiếu.
- Tách điều tác giả báo cáo khỏi giả thuyết/diễn giải của nhóm.
- Ghi các điểm thiếu, mâu thuẫn hoặc không thể tái lập; tìm nguồn chính thức/mã đi kèm nếu có.
- **Đầu ra:** `01_literature/main_paper_notes.md`, bảng ánh xạ “bước trong bài ↔ module/commit/run”.
- **Hoàn thành khi:** người khác có thể đọc protocol và biết chính xác quy trình sẽ chạy.

### Giai đoạn 2 — Dữ liệu và kiểm tra chất lượng

- Tải/thu thập dữ liệu từ nguồn có thể trích dẫn; lưu giấy phép, URL/DOI và ngày truy cập.
- Nếu tự xây dựng dataset: định nghĩa đơn vị quan sát, nhãn, tiêu chí thu thập/loại bỏ, quy trình gán nhãn và kiểm tra chất lượng.
- Chia train/validation/test theo protocol; tránh rò rỉ giữa các tập, nhất là dữ liệu cùng người dùng/thiết bị/thời gian.
- Xây script tiền xử lý chạy lặp lại được, lưu seed và checksum/version của dữ liệu.
- Thống kê missing, phân bố lớp, ngoại lệ, trùng lặp và kích thước mẫu; chỉ công bố dữ liệu nếu quyền sử dụng cho phép.
- **Đầu ra:** `02_data/README.md`, script tiền xử lý, thống kê và manifest dữ liệu.
- **Hoàn thành khi:** từ dữ liệu nguồn có thể tái tạo split và đặc trưng/đầu vào đúng như protocol.

### Giai đoạn 3 — Baseline và pipeline đánh giá

- Thiết lập môi trường có phiên bản Python/thư viện/phần cứng ghi lại.
- Cài pipeline dữ liệu, mô hình baseline và metric; kiểm tra shape, nhãn, loss, gradient và checkpoint.
- Chạy baseline nhỏ để kiểm tra end-to-end, sau đó chạy đầy đủ theo cấu hình bài báo.
- Lưu config, log, checkpoint, metric theo epoch, thời gian và thông tin máy.
- Xác nhận metric tính đúng bằng kiểm tra mẫu thủ công hoặc implementation tham chiếu.
- **Đầu ra:** baseline tái chạy được và báo cáo kiểm tra dữ liệu/metric.
- **Hoàn thành khi:** baseline ổn định, không có lỗi rò rỉ dữ liệu, và kết quả có thể so với bài báo.

### Giai đoạn 4 — Cài đặt phương pháp Posit chính

- Cài từng bước theo thứ tự bài báo; giữ riêng code baseline và code phương pháp.
- Xác định rõ định dạng (`n`, `es`), quy tắc làm tròn, xử lý zero/minpos/maxpos, overflow/underflow và vị trí chuyển định dạng.
- Nếu phương pháp gồm warm-up, scaling theo lớp, nhiều `es` hoặc mixed precision, log lại giá trị/cấu hình của từng lớp và thời điểm chuyển.
- Kiểm thử số học ở mức đơn vị và đối chiếu thư viện tham chiếu trên trường hợp biên trước khi chạy huấn luyện dài.
- Chạy thử batch nhỏ; kiểm tra NaN/Inf, gradient, loss và khả năng hội tụ.
- **Đầu ra:** phương pháp chính chạy end-to-end, log đầy đủ và mô tả sai khác so với bài báo.
- **Hoàn thành khi:** một run có thể tái chạy từ config mới và cho cùng kết quả trong sai số kỳ vọng.

### Giai đoạn 5 — Tái lập chính thức và so sánh

- Chạy các cấu hình chính đã đăng ký trước, cùng split và seed với baseline.
- Chạy số seed đủ để mô tả độ biến thiên theo nguồn lực; ưu tiên 3–5 seed nếu chi phí cho phép.
- So sánh metric chính/phụ, đường học, thời gian phần mềm, bộ nhớ và kích thước checkpoint.
- Đối chiếu với số bài báo, giải thích mọi khoảng cách bằng khác biệt dữ liệu, mô hình, protocol hoặc triển khai.
- **Đầu ra:** bảng kết quả tái lập, biểu đồ và phân tích độ lệch.
- **Hoàn thành khi:** mọi con số trong bảng đều truy về run ID, cấu hình và log nguồn.

### Giai đoạn 6 — Phương pháp mở rộng và ablation

- Chọn một số kỹ thuật từ bài báo khác phù hợp với cùng bài toán; ví dụ chỉ cân nhắc mixed precision/adaptive precision, scaling, quire hoặc phép toán xấp xỉ sau khi kiểm tra tính tương thích.
- Với mỗi kỹ thuật, nêu cơ chế dự kiến, biến được thay đổi và metric kỳ vọng trước khi chạy.
- Thực hiện ablation theo từng yếu tố: baseline → phương pháp chính → phương pháp chính + một thành phần mở rộng.
- Tránh so sánh nhiều thay đổi cùng lúc, vì không thể quy kết cải thiện cho kỹ thuật nào.
- **Đầu ra:** bảng ablation, biểu đồ, chi phí và phân tích điều kiện kỹ thuật có/không hiệu quả.
- **Hoàn thành khi:** mỗi mở rộng có baseline đối chứng, protocol, kết quả và giới hạn rõ ràng.

### Giai đoạn 7 — Phân tích, báo cáo và đóng gói

- Tổng hợp câu trả lời cho từng câu hỏi nghiên cứu; phân biệt kết quả nhóm tự chạy và số trích từ bài báo.
- Thảo luận độ tin cậy, sai số, hạn chế tài nguyên, giới hạn mô phỏng và khả năng áp dụng thực tế.
- Làm sạch README chạy lại, requirements/environment, config, manifest, citation và hướng dẫn tạo hình/bảng.
- **Đầu ra:** báo cáo cuối kỳ, mã nguồn, dữ liệu/manifest hợp lệ, kết quả và slide.
- **Hoàn thành khi:** nhóm khác có thể chạy lại pipeline và hiểu đúng mức độ bằng chứng của kết luận.

## 6. Cấu trúc thư mục đề xuất

```text
CK_XLDL/
├── README.md
├── 01_literature/
│   ├── selection_matrix.md
│   ├── research_protocol.md
│   └── main_paper_notes.md
├── 02_data/
│   ├── README.md
│   ├── manifests/
│   └── processed/                 # không commit dữ liệu hạn chế/khổng lồ
├── 03_src/
│   ├── data/
│   ├── models/
│   ├── methods/
│   ├── evaluation/
│   └── utils/
├── 04_configs/                    # một config cho mỗi run/ablation
├── 05_runs/                       # log, manifest, checkpoint theo run ID
├── 06_analysis/                   # notebook phân tích, bảng, hình
├── 07_report/
│   ├── report.md
│   └── references.bib
└── 08_slides/
    ├── outline.md
    ├── assets/
    └── slides.*
```

Đây là cấu trúc mục tiêu, không bắt buộc tạo tất cả thư mục ngay. Giữ dữ liệu tải lại được ngoài Git khi lớn; commit manifest, hướng dẫn và checksum. Không để kết quả mới ghi đè kết quả cũ.

## 7. Quản lý run và kết quả

Mỗi lần chạy cần có `run_id` duy nhất và lưu tối thiểu:

- commit/hash mã nguồn, config đầy đủ, seed, thời điểm bắt đầu/kết thúc;
- nguồn và checksum/version dataset, split, preprocessing;
- Python, thư viện, CUDA/driver, CPU/GPU và số luồng;
- epoch/step, metric train/validation, metric test cuối cùng;
- định dạng số và quy tắc lượng tử hóa từng tensor/lớp;
- checkpoint, stdout/stderr và lỗi nếu có;
- liên kết tới bảng/hình đã sinh từ run đó.

Không chỉnh sửa tay JSON/CSV gốc sau chạy. Tạo bảng/đồ thị bằng script phân tích để có thể tái sinh. Ghi rõ các run bị lỗi hoặc loại khỏi phân tích và lý do.

## 8. Đánh giá và báo cáo kết quả

Chọn metric theo tác vụ; không chọn metric sau khi đã thấy kết quả. Tối thiểu báo cáo:

- metric chất lượng chính và phụ, trên test một lần theo protocol;
- trung bình ± độ lệch chuẩn qua seed nếu có nhiều lần chạy;
- đường hội tụ/loss và độ ổn định số;
- thời gian huấn luyện/suy luận trên môi trường đã nêu, bộ nhớ và kích thước checkpoint;
- chênh lệch tuyệt đối so baseline và chênh lệch so con số bài báo;
- giới hạn công bằng của phép so sánh (ví dụ khác bit-width, phần cứng, dữ liệu hoặc optimizer).

Với phân loại có thể dùng accuracy, macro-F1, precision/recall và confusion matrix khi phù hợp; với hồi quy dùng MAE/RMSE/R² khi hợp mục tiêu. Không nhất thiết báo cáo tất cả: metric phải gắn với câu hỏi nghiên cứu.

## 9. Kế hoạch làm slide báo cáo

Tạo slide song song với báo cáo, sau khi protocol đã chốt; cập nhật số liệu từ kết quả chính thức, không nhập lại số bằng tay nếu có thể sinh tự động. Thời lượng và số slide sẽ điều chỉnh theo yêu cầu giảng viên.

### Dàn ý đề xuất (12–16 slide cho khoảng 10–15 phút)

1. **Bìa:** tên đề tài, nhóm, môn học, giảng viên, ngày báo cáo.
2. **Bối cảnh:** bài toán thực tế và vì sao độ chính xác số/Posit đáng nghiên cứu.
3. **Vấn đề và khoảng trống:** điều bài báo giải quyết, hạn chế còn lại.
4. **Mục tiêu/câu hỏi nghiên cứu:** câu hỏi đo được và giả thuyết.
5. **Bài báo chính:** đóng góp, dữ liệu, mô hình, điều kiện gốc và lý do chọn.
6. **Protocol tái lập:** sơ đồ pipeline tuần tự từ dữ liệu đến metric.
7. **Dữ liệu:** nguồn, quy mô, nhãn, preprocessing, chia tập, chất lượng và ví dụ.
8. **Phương pháp Posit:** định dạng, các bước thuật toán và vị trí áp dụng; dùng sơ đồ thay cho đoạn code dài.
9. **Thiết kế so sánh:** baseline, phương pháp chính, mở rộng/ablation, seed và metric.
10. **Thiết lập thực nghiệm:** phần cứng/phần mềm, cấu hình, khác biệt với bài báo.
11. **Kết quả tái lập:** bảng/đồ thị baseline và phương pháp chính; phân biệt số nhóm chạy với số bài báo.
12. **Kết quả mở rộng:** ablation và hiệu quả/chi phí của từng kỹ thuật.
13. **Phân tích:** lỗi, độ ổn định, ví dụ dự đoán, trường hợp cải thiện/suy giảm.
14. **Ứng dụng thực tế:** lợi ích đo được, điều kiện triển khai, chi phí và giới hạn.
15. **Hạn chế và hướng tiếp:** những phần chưa tái lập được, rủi ro và bước tiếp theo.
16. **Kết luận & Q&A:** trả lời trực tiếp câu hỏi nghiên cứu.

### Quy tắc thiết kế và bằng chứng trên slide

- Mỗi slide chỉ nên có một thông điệp chính; ưu tiên đồ thị pipeline, bảng ngắn và biểu đồ hơn đoạn văn dài.
- Mọi con số phải có nhãn nguồn: **nhóm tự chạy** (run ID/seed) hay **trích bài báo** (trang/bảng/hình).
- Bảng so sánh phải ghi rõ bit-width, `es`, split, seed, metric và điều kiện khác nhau.
- Chú thích trục, đơn vị, cỡ mẫu và sai số; không dùng biểu đồ cắt trục gây hiểu sai.
- Đưa chi tiết cấu hình, định nghĩa Posit, bảng đầy đủ và log kiểm chứng vào phụ lục.
- Chuẩn bị slide dự phòng: pseudo-code, cấu hình, ablation, kiểm tra số học, ví dụ sai số và câu hỏi thường gặp.
- Kiểm tra trình chiếu trên đúng máy/phần mềm; xuất PDF dự phòng; xác nhận font, công thức, hình và video/mô phỏng hoạt động.

### Tiến độ slide

- Khi chốt đề tài: tạo thông điệp, sơ đồ pipeline và storyboard.
- Sau baseline: làm các slide dữ liệu và thiết lập.
- Sau run chính: dựng bảng/hình từ script và điền kết quả.
- Trước báo cáo: rà nguồn từng con số, luyện nói theo thời lượng, chạy thử file trình chiếu và PDF.

## 10. Rủi ro và kế hoạch dự phòng

| Rủi ro | Cách xử lý |
|---|---|
| Không lấy được dữ liệu hoặc giấy phép không rõ | Chuyển sang dataset công khai tương đương; mô tả đây là thích nghi chứ không phải tái lập nguyên bản |
| Bài báo thiếu chi tiết/mã nguồn | Ghi giả định; liên hệ tác giả nếu phù hợp; tạo protocol tái lập một phần và giới hạn kết luận |
| Mô hình vượt tài nguyên/thời gian | Chạy subset/proxy để kiểm tra kỹ thuật; giảm kích thước chỉ khi có protocol rõ; không so trực tiếp với con số đầy đủ của bài |
| Posit/quire chậm hoặc không có kernel phù hợp | Tách đánh giá số học khỏi đánh giá chất lượng; công bố rõ mô phỏng/fake quantization; không suy ra hiệu năng phần cứng |
| Kết quả không khớp bài báo | Kiểm tra split, seed, preprocessing, phiên bản code, optimizer, rounding và metric; báo cáo sai khác thay vì chọn run thuận lợi |
| Dataset nhỏ hoặc mất cân bằng | Chọn metric phù hợp, stratified/group split, báo khoảng biến thiên và hạn chế khái quát hóa |
| Phương pháp mở rộng làm phạm vi quá lớn | Giữ một phương pháp chính và tối đa một đến ba ablation có câu hỏi rõ; ưu tiên hoàn tất tái lập chính |

## 11. Danh sách kiểm tra trước khi nộp/báo cáo

- [ ] Câu hỏi nghiên cứu và protocol được viết trước kết quả cuối.
- [ ] Dataset có nguồn, giấy phép, manifest, split và preprocessing được ghi rõ.
- [ ] Baseline và phương pháp chính dùng cùng điều kiện so sánh hợp lý.
- [ ] Mọi sai khác với bài báo được liệt kê.
- [ ] Metric, seed, trung bình/độ lệch chuẩn và trường hợp loại trừ được trình bày trung thực.
- [ ] Mã, config, môi trường, log và run ID đủ để truy lại kết quả.
- [ ] Kết luận không vượt quá bằng chứng; giới hạn mô phỏng và phần cứng được nêu.
- [ ] Báo cáo và slide phân biệt rõ kết quả tự chạy với số trích tài liệu.
- [ ] Slide có nguồn, đơn vị, nhãn trục và PDF dự phòng; đã luyện đúng thời lượng.
- [ ] Dữ liệu/checkpoint nhạy cảm hoặc quá lớn không bị đưa nhầm lên Git.

## 12. Tài liệu nội bộ bắt đầu đọc

- `../Gk_XLDL/README.md` — bối cảnh dự án giữa kỳ.
- `../Gk_XLDL/01_ghi_chu_bai_bao/00_MUC_LUC_va_MA_TRAN_BANG_CHUNG.md` — mục lục 21 bài và ma trận bằng chứng.
- `../Gk_XLDL/02_demo/README.md` — thí nghiệm hiện có và giới hạn kết luận.
- `../Gk_XLDL/02_demo/HUONG_DAN_NOTEBOOK.md` — môi trường và cách đọc/chạy notebook.
- `../Gk_XLDL/01_ghi_chu_bai_bao/08_Lu2019_TrainingDNNwithPosit.md` — ứng viên về warm-up, scaling theo lớp và chọn `es`.
- `../Gk_XLDL/01_ghi_chu_bai_bao/48_Kumar2026_SPADE.md` — hướng SIMD đa độ chính xác; ghi chú cũng liệt kê các điểm cần thận trọng.

---

**Trạng thái hiện tại:** kế hoạch tổng thể đã được phác thảo; bài báo chính, dataset, deadline, metric và phương pháp mở rộng vẫn cần chốt. Những mục đó là quyết định nghiên cứu, không nên tự điền bằng giả định.
