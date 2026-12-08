# Receipt Field Detector — Báo cáo kỹ thuật

## 1. Bài toán

Nhân viên nhập liệu chứng từ cần tìm nhanh bốn nhóm thông tin trên ảnh biên lai: tên người bán (SELLER), địa chỉ
(ADDRESS), ngày/giờ (TIMESTAMP) và tổng thanh toán (TOTAL_COST). Hệ thống nhận một ảnh và trả về các vùng chứa từng
trường (box xyxy, lớp, confidence) để người dùng kiểm tra trên giao diện hoặc cắt vùng làm đầu vào cho OCR. Phạm vi
dự án dừng ở phát hiện vùng: chưa đọc chữ, chưa ghép key–value, chưa xác thực số tiền.

**Metric chính: COCO AP50:95.** Bài toán là detection nên kết quả phải đúng cả lớp lẫn vị trí; AP50:95 lấy trung bình
qua nhiều ngưỡng IoU nên phản ánh cả hai. AP50 cho biết khả năng định vị thô. Khi vận hành ở một ngưỡng score cố định,
precision/recall/F1 theo box mô tả trade-off giữa box thừa và vùng bỏ sót. Latency được đo riêng cho phần triển khai.

## 2. Dữ liệu

**Nguồn:** UIT-MLReceipts — 2.147 ảnh, 13.072 vùng nhãn (định dạng COCO). Paper công bố cho mục đích nghiên cứu phi
thương mại; quyền tái phân phối ảnh và annotation chưa được xác nhận nên dữ liệu không nằm trong repository.

**Kiểm định trước khi train** (notebook 01):

- Tính toàn vẹn: đọc được ảnh, kích thước khớp metadata, box hợp lệ, SHA-256 từng ảnh.
- Phát hiện 5 nhóm ảnh trùng byte xuyên split, 10 ảnh lệch kích thước so với metadata, 4 ảnh có box không dương.
- Review trực quan 40 mẫu (20 train, 20 validation) đã qua kiểm tra tự động và 1 ảnh bất thường phát hiện khi EDA:
  36 đạt, 5 cách ly (box trộn trường, nghi thiếu nhãn ngày, quy tắc gán nhãn logo chưa rõ, ảnh nhiều chứng từ, box
  1×4 px nằm ngoài hóa đơn).
- Kết quả ghi vào manifest có hash: loại 5 bản train trùng, cách ly 19 ảnh, dữ liệu gốc giữ nguyên.

**Split sau lọc:** 986 train / 354 validation / 783 test. Split này khác bản công bố nên AP không so trực tiếp với benchmark.

**Mất cân bằng lớp:** số box không đều giữa các trường (test: SELLER 878, ADDRESS 1.045, TIMESTAMP 1.340,
TOTAL_COST 1.548; một trường có thể gồm nhiều box). Mức chênh lệch vừa phải nên không dùng class weighting hay
oversampling; thay vào đó luôn báo cáo AP theo từng lớp để lớp yếu không bị che sau metric tổng.

**Augmentation:** không dùng augmentation ngẫu nhiên. Lật và xoay làm đảo chiều chữ và bố cục hóa đơn, tạo ra ảnh không
gặp trong thực tế; đồng thời baseline và ablation cần cùng một pipeline dữ liệu để phép so sánh chỉ khác độ phân giải.
Ảnh chỉ được resize giữ tỷ lệ và normalize bên trong model (đã kiểm tra hình học box sau resize). Augmentation độ sáng/
tương phản là ứng viên cho lỗi chữ nhạt (mục 5).

**Rủi ro dữ liệu:** nhiều cửa hàng xuất hiện ở cả train và test; ảnh gần trùng (không trùng byte) chưa được kiểm hết. Kết
quả vì vậy chưa đại diện cho cửa hàng hoàn toàn mới.

## 3. Phương pháp và huấn luyện

**Model:** Faster R-CNN ResNet50-FPN, pretrained COCO (TorchVision), thay head thành 5 lớp (4 trường + background),
đóng băng stem và layer1, dùng FrozenBatchNorm. Lý do chọn:

- FPN trích đặc trưng nhiều tỷ lệ, phù hợp với vùng thông tin có kích thước rất khác nhau — từ logo tên cửa hàng đến dòng
  ngày giờ cỡ chữ nhỏ.
- Độ phức tạp vừa đủ cho 986 ảnh train khi fine-tune từ trọng số COCO; không cần model lớn hơn để có baseline đáng tin.
- TorchVision có sẵn quy trình fine-tune, đánh giá COCO và export ONNX, đầu ra box rõ ràng và dễ kiểm soát — thời gian
  tập trung vào dữ liệu, đánh giá và phân tích lỗi.

```mermaid
flowchart LR
    I["Ảnh RGB<br/>resize giữ tỷ lệ"] --> B["ResNet50<br/>(đóng băng stem + layer1)"]
    B --> F["FPN<br/>đặc trưng nhiều tỷ lệ"]
    F --> R["RPN<br/>anchor → proposal"]
    F --> A["RoI Align"]
    R --> A
    A --> H["Box head"]
    H --> C["Phân lớp<br/>5 lớp"]
    H --> G["Hồi quy box"]
    C --> N["NMS / lọc score"]
    G --> N
```

**Recipe:** FP32, batch 2, seed 42, SGD (momentum 0.9, weight decay 0.0005), LR 0.0025, warm-up tuyến tính 500 bước,
giảm LR ×0.1 sau epoch 8 và 11, gradient clipping 1.0. 12 epoch (5.916 bước) trên T4; chọn checkpoint theo AP50:95
validation. Mỗi run lưu config, môi trường, hash dữ liệu/source, loss và metric theo epoch
([results/](results/README.md), biểu đồ `results/training_curves.png`).

**Kiểm tra pipeline trước baseline:** smoke test forward/backward; overfit 12 ảnh train đạt AP50:95 81,54% (AP50 99,21%),
reload checkpoint cho prediction trùng khớp 12/12; kiểm tra resume cho cùng trạng thái optimizer trước/sau khi nạp lại.
Các con số này chỉ xác nhận pipeline học được, không phải chất lượng model.

**Ablation (đổi một biến):** độ phân giải đầu vào 640/1024 → 800/1333 (cạnh ngắn/cạnh dài tối đa). Hai run khởi tạo độc
lập từ cùng pretrained COCO, giữ nguyên seed, batch, optimizer, lịch LR và số epoch.

| Validation | Baseline 640/1024 | Ablation 800/1333 |
|---|---:|---:|
| AP50:95 | 58,27% | **59,31%** |
| AP50 | 81,71% | 82,75% |
| SELLER AP50:95 | 62,84% | 63,77% |
| ADDRESS AP50:95 | 60,70% | 59,76% |
| TIMESTAMP AP50:95 | 52,72% | 54,62% |
| TOTAL_COST AP50:95 | 56,82% | 59,11% |
| FP / FN (score 0.5, IoU 0.5) | 1.263 / 387 | 1.196 / 386 |
| Thời gian train + validation | 69,2 phút | 93,7 phút |
| Peak GPU allocated | 2,66 GiB | 4,25 GiB |

Cả hai run đạt tốt nhất ở epoch 9. Độ phân giải cao tăng 1,04 điểm AP50:95, đổi lại thời gian huấn luyện tăng ~35% và
bộ nhớ ~60%. Ba lớp cải thiện, ADDRESS giảm 0,94 điểm; số vùng bỏ sót gần như không đổi. Với một seed, mức chênh này
là tín hiệu tích cực nhưng chưa đủ để khẳng định ý nghĩa thống kê.

## 4. Đánh giá và phân tích lỗi

**Chọn ngưỡng trên validation.** Quét score 0.3–0.9 (bước 0.1), ghép box cùng lớp với IoU ≥ 0.5:

| Score | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0.5 | 59,53% | 82,00% | 68,98% |
| 0.7 | 73,96% | 76,55% | 75,23% |
| **0.8** | **81,67%** | **72,07%** | **76,57%** |
| 0.9 | 90,85% | 63,87% | 75,01% |

Ngưỡng 0.8 cho F1 cao nhất và được dùng cho demo. So với 0.5, ngưỡng này loại 849 box thừa nhưng mất 213 box đúng; nếu ưu
tiên không bỏ sót để người dùng tự lọc, 0.5 là lựa chọn hợp lý hơn. COCO AP luôn tính trên toàn bộ dự đoán (score ≥ 0.001).

**Test (783 ảnh)** — chạy một lần sau khi đã cố định model, độ phân giải và ngưỡng:

| Trường | AP50:95 | AP50 | Recall @0.8 |
|---|---:|---:|---:|
| SELLER | 59,42% | 84,43% | 72,67% |
| ADDRESS | 54,20% | 80,74% | 73,11% |
| TIMESTAMP | 44,11% | 61,98% | 48,36% |
| TOTAL_COST | 52,47% | 69,85% | 62,92% |
| **Tổng** | **52,55%** | **74,25%** | P 74,30% · R 62,86% · F1 68,10% |

AP50:95 trên test thấp hơn validation 6,77 điểm. Nguyên nhân có thể là phân bố cửa hàng/chất lượng ảnh của test khác
validation; dữ liệu hiện có chưa đủ để tách riêng phần overfitting.

**Phân tích lỗi.** So sánh dự đoán với ground truth trên toàn validation, sau đó xem trực quan các ảnh có nhiều lỗi nhất
cùng một số ca đối chứng (overlay GT / baseline / ablation), và lặp lại với 8 ảnh test (4 ảnh đầu, 4 ảnh nhiều lỗi nhất).
Các pattern lặp lại:

1. **Nhầm dòng tiền:** dòng thuế, tiền mặt, tiền thối bị nhận là TOTAL_COST — các dòng này giống nhau về hình thức, khác
   nhau ở ngữ nghĩa mà detector chỉ dựa vào hình ảnh khó phân biệt.
2. **Chuỗi số bị nhận là TIMESTAMP:** số điện thoại, mã hóa đơn, số trong bảng hàng. TIMESTAMP là lớp yếu nhất trên test.
3. **Số điện thoại bị nhận là ADDRESS** do thường nằm ngay dưới địa chỉ ở phần header.
4. **Bỏ sót trên ảnh chữ nhạt, ảnh xoay/ngược:** độ phân giải cao không cải thiện nhóm này (ví dụ val:146 ảnh đảo ngược,
   lỗi tăng 12 → 14).
5. **Box thừa ở header và bảng hàng** — ngưỡng 0.8 loại phần lớn nhưng đổi lại giảm recall.

Lợi ích của ablation không đồng đều: 148 ảnh validation giảm tổng FP+FN, 112 ảnh tăng, 94 ảnh không đổi. Ảnh trực quan
được giữ local cùng tài liệu trình bày vì quyền tái phân phối ảnh dữ liệu.

## 5. Vòng cải tiến

| Bước | Quan sát | Hành động | Kết quả |
|---|---|---|---|
| 1 | EDA: trung vị cạnh ngắn box ~23–25 px ở 640/1024; baseline bỏ sót ngày/giờ, box chưa khít dòng chữ nhỏ | Tăng độ phân giải 800/1333 (ablation) | AP50:95 +1,04; TIMESTAMP +1,90; TOTAL_COST +2,29; FP −67; FN gần như không đổi |
| 2 | Nhiều box thừa ở header/bảng hàng tại score 0.5 | Chọn ngưỡng theo F1 trên validation | F1 68,98% → 76,57% (FP 1.196 → 347, recall 82,00% → 72,07%) |

Độ phân giải cao giảm box thừa và cải thiện định vị, nhưng không giải quyết được nhóm lỗi ngữ nghĩa (nhầm dòng tiền,
chuỗi số) và ảnh xoay/chữ nhạt. Các hướng tiếp theo theo từng nhóm lỗi:

- Ảnh xoay/ngược: chuẩn hóa hướng ảnh trước detector (phân loại góc 0/90/180/270).
- Chữ nhạt: augmentation độ sáng/tương phản, so sánh có kiểm soát như ablation trên.
- Nhầm dòng tiền và chuỗi số: bổ sung thông tin văn bản (OCR + layout model như LayoutLM) — giới hạn của detector chỉ dựa
  vào hình ảnh.
- Lặp lại ablation với nhiều seed để ước lượng độ dao động.

## 6. Đề xuất riêng: kiểm tra tính đầy đủ trước OCR

Confidence của các box đã phát hiện không cho biết hóa đơn còn thiếu trường nào. Ví dụ val:1: nhiều vùng header có
confidence cao nhưng không có TOTAL_COST ở ngưỡng 0.8 — nhìn kết quả, người dùng dễ nghĩ ảnh đã xử lý xong.

Đề xuất: sau detector, kiểm tra theo loại chứng từ xem đã có đủ các nhóm trường bắt buộc chưa. Nếu thiếu, gắn trạng thái
**"cần kiểm tra"**, mở overlay để người dùng bổ sung vùng trước khi chuyển sang OCR. Không mặc định mọi biên lai phải đủ
bốn trường — quy tắc phụ thuộc loại chứng từ để tránh cảnh báo sai khi trường thực sự không có.

Cách đánh giá khi triển khai: gán nhãn các ca thiếu trường (thiếu thật / detector bỏ sót), đo recall của ca cần kiểm tra,
tỷ lệ cảnh báo thừa và thời gian chỉnh sửa của người dùng. Phần này chưa được hiện thực trong phiên bản hiện tại.

## 7. Triển khai

```mermaid
flowchart LR
    U["Web demo<br/>upload ảnh"] -->|"POST /predict<br/>raw bytes"| A["FastAPI"]
    A --> V["Kiểm tra đầu vào<br/>≤10 MiB, ≤20 MP"]
    V --> O["EXIF orientation → RGB"]
    O --> M["Faster R-CNN (PyTorch)<br/>resize 800/1333"]
    M --> T["Lọc score ≥ ngưỡng<br/>box theo ảnh gốc"]
    T -->|"JSON: box, lớp, score,<br/>thời gian xử lý"| U
```

**API:** FastAPI với `GET /health`, `POST /predict` (nhận raw bytes) và trang web upload/vẽ box. Ảnh được chuẩn hóa hướng
EXIF, box trả về theo tọa độ ảnh gốc. Giới hạn 10 MiB / 20 MP; ảnh lỗi trả 400, score không hợp lệ trả 422, vượt giới hạn
trả 413. Ảnh upload không được lưu.

**Export ONNX và tối ưu:** opset 17, batch 1, input cố định 800×800 (letterbox nền trắng). ONNX checker đạt; parity với
PyTorch đạt 5/5 ảnh validation (sai số box tối đa 0,00034 px, score 0,0000026; tolerance 0,1 px / 0,001).

| CPU 1 thread, cùng input 800×800 | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 | 6,368 s | 5,973 s (−6,21%) |
| p95 | 7,632 s | 7,559 s (−0,95%) |

5 ảnh × (3 lượt warm-up + 10 lượt đo) mỗi backend; chỉ tính inference. ONNX Runtime nhanh hơn ~6% ở median. Vì đường
letterbox khác preprocessing đã đánh giá trên test, API giữ backend PyTorch với ảnh gốc; chỉ chuyển sang ONNX sau khi đánh
giá lại AP trên đường letterbox.

**Latency API** (CPU Colab, 3 ảnh × 3 lượt, 1 lượt warm-up): HTTP p50 7,84 s, p95 9,57 s; inference chiếm 7,77 s ở p50.
Faster R-CNN ResNet50 trên CPU chậm cho dùng tương tác; triển khai thực tế cần GPU hoặc một detector nhẹ hơn, kết hợp
ONNX Runtime và quantization.

## 8. Kết luận và giới hạn

Dự án đi trọn vòng: kiểm định dữ liệu → baseline → phân tích lỗi → ablation → chọn ngưỡng → test → export → API và web.
Model đạt 52,55% AP50:95 trên test; TIMESTAMP và việc chọn đúng dòng tổng tiền là điểm yếu chính. Hệ thống phù hợp vai trò
gợi ý vùng để người dùng kiểm tra, chưa phù hợp tự động hóa không giám sát.

Giới hạn: một seed cho mỗi cấu hình; split sau lọc khác bản công bố; chưa đánh giá trên cửa hàng mới; confidence chưa được
hiệu chỉnh; API chưa có xác thực và rate limiting.

## Tham khảo

- UIT-MLReceipts: https://www.rev-jec.org/index.php/rev-jec/article/view/330
- TorchVision object detection finetuning: https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html
- Faster R-CNN (TorchVision): https://github.com/pytorch/vision/blob/main/torchvision/models/detection/faster_rcnn.py
- Lịch huấn luyện 1x (MMDetection): https://github.com/open-mmlab/mmdetection/blob/main/configs/_base_/schedules/schedule_1x.py
- Số liệu: `results_summary.json`, `results/`; cấu hình: [TRAINING_PLAN.md](TRAINING_PLAN.md).
