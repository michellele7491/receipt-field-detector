# API và web demo

FastAPI, backend PyTorch trên CPU, checkpoint đã chọn (model_version khớp hash). Kiểm tra trên 3 ảnh validation
(val:0, val:1, val:10):

- Box nằm trong kích thước ảnh, score ≥ 0.8.
- File không hợp lệ → HTTP 400; `score=2` → HTTP 422.
- `GET /`, `GET /health`, `POST /predict` thành công trong log.

## Latency (CPU Colab, 1 lượt warm-up, 3 lượt/ảnh, 9 mẫu)

| Phạm vi | p50 | p95 |
|---|---:|---:|
| HTTP localhost | 7.842 s | 9.572 s |
| Server | 7.827 s | 9.567 s |
| Inference | 7.765 s | 9.505 s |

Gần như toàn bộ thời gian nằm ở inference. Đây là phép đo nhỏ, không phải load test; chưa gồm độ trễ mạng giữa trình duyệt
và server.

Trên giao diện: val:0 hiển thị đủ bốn trường; val:1 không có TOTAL_COST tại ngưỡng 0.8 dù header có confidence cao (cơ sở
cho đề xuất kiểm tra tính đầy đủ trong báo cáo); val:10 phát hiện được một phần vùng trên ảnh xoay.
