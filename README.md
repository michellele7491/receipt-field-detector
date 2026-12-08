# Receipt Field Detector

**Tác giả:** Le Thi Minh Tam · Mini project cuối module Computer Vision.

Phát hiện bốn vùng thông tin trên ảnh biên lai tiếng Việt — **SELLER, ADDRESS, TIMESTAMP, TOTAL_COST** — bằng Faster R-CNN
ResNet50-FPN, kèm FastAPI và web demo để kiểm tra vùng trước bước OCR/nhập liệu. Đầu ra là box, lớp và confidence; dự án
chưa đọc hay chuẩn hóa nội dung chữ.

## Kết quả

| Thí nghiệm | Tập | AP50:95 | AP50 |
|---|---|---:|---:|
| Baseline, resize 640/1024 | Validation | 58.27% | 81.71% |
| Ablation, resize 800/1333 | Validation | 59.31% | 82.75% |
| Model được chọn (ablation, epoch 9) | Test | **52.55%** | **74.25%** |

- Split sau lọc dữ liệu: 986 train / 354 validation / 783 test.
- Ngưỡng demo 0.8 (F1 cao nhất trên validation): test precision 74.30%, recall 62.86%, F1 68.10%.
- ONNX Runtime: parity 5/5 ảnh, p50 inference CPU nhanh hơn PyTorch 6.21%.
- API trên CPU Colab: HTTP p50 7.84 s, p95 9.57 s.

![Log huấn luyện](results/training_curves.png)

Chi tiết: [báo cáo kỹ thuật](report.md) · [cấu hình huấn luyện](TRAINING_PLAN.md) · [log và số liệu từng run](results/README.md) · [slide](slides.html)

## Kiến trúc

Luồng xử lý end-to-end:

```mermaid
flowchart LR
    A[Ảnh biên lai] --> B[EXIF orientation / RGB]
    B --> C[Resize giữ tỷ lệ / normalize]
    C --> D[ResNet50 + FPN]
    D --> E[RPN / RoI Align]
    E --> F[Phân lớp / hồi quy box / NMS]
    F --> G[Box theo ảnh gốc + label + score]
    G --> H[FastAPI / web overlay]
```

Sơ đồ kiến trúc model và sơ đồ triển khai: [report.md §3, §7](report.md).

## Cấu trúc

```text
notebooks/01_data.ipynb              EDA, kiểm định dữ liệu, manifest
notebooks/02_train.ipynb             smoke test, overfit, baseline, ablation
notebooks/03_evaluate.ipynb          đánh giá test với cấu hình đã chốt
notebooks/04_export_benchmark.ipynb  export ONNX, parity, benchmark CPU
notebooks/05_api_demo.ipynb          FastAPI + web demo trên Colab
src/                                 dataset, model, train, evaluate, export, inference
app.py / demo.html                   API và giao diện web
tests/                               unit test: API, lịch huấn luyện, metric, resume
results/                             log theo epoch, config, metric từng run
report.md / slides.html              báo cáo kỹ thuật và slide
results_summary.json                 số liệu tổng hợp
```

## Dữ liệu và checkpoint

Dữ liệu không đi kèm repository (xem [data/README.md](data/README.md) để tải UIT-MLReceipts và điều kiện sử dụng). Đặt ảnh ở
`data/raw/UIT-MLReceipts/{train,val,test}` và annotation `{train,val,test}.json` tại thư mục gốc dữ liệu, sau đó chạy
notebook 01 để tạo manifest.

Để dùng đúng split đã báo cáo, manifest phải có SHA256
`cc4645e03d3a57e9de0d4814f97e3b1b525cd1bc6b2d3e12894271324c6fc0b4`.

Checkpoint được chọn: `outputs/ablation_resolution_v1/best.pt`
(SHA256 `f1c4c23343f874c70030220f5f1cb06951f35c2c2e61b7d05a41a161004561f5`, ~330 MB, không đưa vào Git). Có thể huấn
luyện lại bằng notebook 02; kết quả có thể chênh nhẹ giữa phần cứng và phiên bản thư viện.

## Huấn luyện trên Colab

Đặt dự án tại `/content/drive/MyDrive/Project/receipt-field-detector`. Notebook copy code và dữ liệu sang ổ local của
runtime, output ghi về Drive. Notebook 02–03 dùng GPU T4; 04 đo trên CPU; 05 tự chọn CUDA nếu có.

Môi trường huấn luyện: torch 2.14.1+cu130, torchvision 0.29.1+cu130 (môi trường Colab có sẵn, không cài đè
`requirements.txt`). Mỗi bước chạy được bật bằng cờ riêng trong notebook (mặc định `False`). Run bị ngắt có thể resume từ
`last.pt` với cùng code, dữ liệu và cấu hình.

## Chạy API local

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
MODEL_PATH=outputs/ablation_resolution_v1/best.pt DEVICE=cpu python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000/` để dùng web demo, hoặc gọi API trực tiếp:

```bash
curl -X POST 'http://127.0.0.1:8000/predict' -H 'Content-Type: image/jpeg' --data-binary @receipt.jpg
```

- Request: raw bytes của ảnh (không phải multipart); tham số `score` mặc định 0.8.
- Response: `model_version`, `image_size`, `coordinate_space`, `detections`, `inference_ms`, `server_ms`; box dạng xyxy theo
  pixel ảnh sau EXIF orientation.
- Giới hạn 10 MiB / 20 MP. Ảnh lỗi → 400, score không hợp lệ → 422, vượt giới hạn → 413. Ảnh upload không được lưu.

`requirements.txt` là môi trường chạy local (torch 2.8.0 / torchvision 0.23.0), khác môi trường huấn luyện trên Colab.

## Kiểm thử

```bash
python -m unittest discover -s tests
```

Test dùng dữ liệu giả lập để kiểm tra hợp đồng API, lịch learning rate, metric và resume.

## Giới hạn

- TIMESTAMP là lớp yếu nhất (test AP50:95 44.11%); detector còn nhầm giữa các dòng tiền và bỏ sót trên ảnh chữ nhạt, ảnh xoay.
- Chưa đánh giá trên cửa hàng hoàn toàn mới; một seed cho mỗi cấu hình.
- Confidence chưa được hiệu chỉnh xác suất; API chưa có xác thực và rate limiting.
- Hệ thống dùng để gợi ý vùng cho người kiểm tra, không dùng cho quyết định tài chính tự động.

Slide: mở `slides.html` trong trình duyệt, phím ←/→ chuyển slide, phím N bật ghi chú.

## Ghi nguồn và quyền sử dụng

- **Dữ liệu:** UIT-MLReceipts ([paper](https://www.rev-jec.org/index.php/rev-jec/article/view/330)). Nhóm tác giả công bố bộ
  dữ liệu cho nghiên cứu phi thương mại; metadata không ghi giấy phép phân phối lại. Vì vậy repository **không chứa** ảnh
  hóa đơn, ảnh cắt hay annotation gốc, chỉ có script, thống kê tổng hợp và kết quả đánh giá. Ai dùng lại cần tải dữ liệu từ
  nguồn tác giả và tuân theo điều kiện của họ.
- **Model nền:** Faster R-CNN ResNet50-FPN và trọng số pretrained COCO của
  [TorchVision](https://github.com/pytorch/vision) (giấy phép BSD-3-Clause). Checkpoint fine-tune không được phát hành.
- **Phạm vi sử dụng:** dự án học tập, phi thương mại. Kết quả chỉ dùng để gợi ý vùng thông tin cho người kiểm tra.
