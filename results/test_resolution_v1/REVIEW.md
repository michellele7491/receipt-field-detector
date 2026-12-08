# Đánh giá test

Cấu hình cố định trước khi chạy: ablation_resolution_v1, epoch 9, resize 800/1333, ngưỡng demo 0.8. Đủ 783 ảnh test theo
manifest; hash manifest, annotation, source và checkpoint khớp lựa chọn. AP và TP/FP/FN tính lại từ prediction khớp log.

## Kết quả

| Metric | Validation | Test |
|---|---:|---:|
| AP50:95 | 59.31% | 52.55% |
| AP50 | 82.75% | 74.25% |
| Micro precision (score 0.8 / IoU 0.5) | 81.67% | 74.30% |
| Micro recall (score 0.8 / IoU 0.5) | 72.07% | 62.86% |
| Micro F1 (score 0.8 / IoU 0.5) | 76.57% | 68.10% |

| Trường | Test AP50:95 | Test AP50 | Recall tại 0.8 |
|---|---:|---:|---:|
| SELLER | 59.42% | 84.43% | 72.67% |
| ADDRESS | 54.20% | 80.74% | 73.11% |
| TIMESTAMP | 44.11% | 61.98% | 48.36% |
| TOTAL_COST | 52.47% | 69.85% | 62.92% |

AP50:95 thấp hơn validation 6.77 điểm.

## Xem trực quan (8 ảnh: 4 ảnh đầu, 4 ảnh nhiều lỗi nhất tại ngưỡng 0.8)

- test:0, test:2 — tìm được header và ngày/giờ, bỏ sót giá trị tổng tiền.
- test:1 — bỏ sót logo SELLER và nhiều vùng TIMESTAMP; nhầm ADDRESS thành SELLER.
- test:3 — ảnh mờ, tên người bị nhận là TIMESTAMP; vùng BAEMIN không có trong nhãn nên tính là FP.
- test:499 — nhiều số trong bảng hàng bị gán TIMESTAMP.
- test:584 — bỏ sót nhiều vùng trên ảnh chữ nhạt.
- test:67 — nhầm dòng tiền, thuế, tiền mặt với tổng thanh toán.
- test:268 — ảnh quay ngang: nhầm lớp, nhận thêm vùng ngoài trường mục tiêu.

**Kết luận:** TIMESTAMP và việc chọn đúng dòng tổng tiền là điểm yếu chính. Model và ngưỡng giữ nguyên như đã chọn trên
validation; kết quả này chỉ dùng để báo cáo. Split sau lọc không tương đương benchmark công bố.
