# Export ONNX và benchmark CPU

Checkpoint: model đã chọn cho test (hash khớp). Export opset 17, batch 1, input 1×3×800×800 (letterbox giữ tỷ lệ, nền
trắng). ONNX 1.23.2, ONNX Runtime 1.32.0; PyTorch 2.14.1+cpu, TorchVision 0.29.1+cpu.

## Parity (5 ảnh validation)

ONNX checker đạt; 5/5 ảnh cùng số detection. Sai số lớn nhất: box 0.0003357 px, score 0.000002623 (ngưỡng chấp nhận
0.1 px / 0.001).

## Latency (CPU 1 thread, cùng tensor, 3 lượt warm-up + 10 lượt đo mỗi ảnh, 50 mẫu/backend)

| Chỉ số | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 | 6368.39 ms | 5972.75 ms |
| p95 | 7631.76 ms | 7559.19 ms |

p50 giảm 6.21% (~396 ms, tỷ lệ 1.066×); p95 giảm 0.95%. Chỉ tính inference, không gồm đọc ảnh, preprocessing, mạng hay
startup. Kết quả đo trên CPU Colab; phần cứng khác cần đo lại.

## Quyết định

Đường ONNX dùng letterbox nên khác preprocessing đã đánh giá trên test (ảnh gốc, resize nội bộ 800/1333); AP test 52.55%
không áp dụng trực tiếp cho bản ONNX. API giữ backend PyTorch; ONNX là phương án tối ưu sau khi đánh giá lại AP trên đường letterbox.
