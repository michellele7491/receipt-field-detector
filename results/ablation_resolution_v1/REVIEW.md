# Ablation: độ phân giải đầu vào

**Thay đổi so với baseline:** resize 640/1024 → 800/1333 (min_size/max_size). Giữ nguyên dữ liệu, seed 42, batch 2,
optimizer, lịch LR, 12 epoch (5.916 bước); khởi tạo lại từ pretrained COCO. Manifest, annotation và source hash khớp
baseline. Môi trường: torch 2.14.1+cu130, torchvision 0.29.1+cu130, T4.

## Kết quả (checkpoint tốt nhất theo AP50:95 validation — epoch 9 ở cả hai run)

| Chỉ số | Baseline | Resize 800/1333 |
|---|---:|---:|
| AP50:95 | 58.27% | 59.31% |
| AP50 | 81.71% | 82.75% |
| SELLER AP50:95 | 62.84% | 63.77% |
| ADDRESS AP50:95 | 60.70% | 59.76% |
| TIMESTAMP AP50:95 | 52.72% | 54.62% |
| TOTAL_COST AP50:95 | 56.82% | 59.11% |
| FP tại score/IoU 0.5 | 1263 | 1196 |
| FN tại score/IoU 0.5 | 387 | 386 |
| Train + validation (phút) | 69.23 | 93.73 |
| Peak GPU allocated (GiB) | 2.66 | 4.25 |

Thời gian là tổng `epoch_seconds` (không gồm setup và lưu checkpoint); bộ nhớ là PyTorch allocated, không phải tổng VRAM.

## Nhận xét

- AP50:95 +1.04 điểm; ba lớp tăng, ADDRESS giảm 0.94 điểm. Chi phí: thời gian +35%, bộ nhớ +60%.
- TIMESTAMP: recall tại score 0.5 không đổi (430 TP, 155 FN) nhưng FP giảm 372 → 288 — cải thiện chủ yếu đến từ giảm box
  thừa, không phải giảm bỏ sót. ADDRESS FP tăng 323 → 363.
- Một seed: mức chênh là tín hiệu tích cực, chưa đủ để kết luận ý nghĩa thống kê.

**Quyết định:** chọn `best.pt` epoch 9 của run này làm model đánh giá cuối; chọn ngưỡng triển khai trên validation trước khi chạy test.
