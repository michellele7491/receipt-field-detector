# Phân tích lỗi validation và chọn ngưỡng

Dựa trên prediction của checkpoint epoch 9 (354 ảnh validation). AP tính lại từ prediction: AP50:95 59.31%, AP50 82.75%,
khớp log huấn luyện.

## So sánh lỗi baseline và ablation

Tại score/IoU 0.5: 148 ảnh giảm tổng FP+FN, 112 ảnh tăng, 94 ảnh giữ nguyên số lỗi (chưa chắc cùng loại lỗi). Tổng FP
1263 → 1196, FN 387 → 386.

Tạo 12 ảnh đối chiếu GT / baseline / ablation, chọn có chủ đích gồm cả ca tốt lên và xấu đi (không dùng để ước lượng tỷ lệ lỗi):

| Ảnh | Tổng lỗi (baseline → ablation) | Quan sát |
|---|---|---|
| val:64 | 19 → 6 | Giảm nhiều box thừa quanh header và tổng tiền |
| val:88 | 6 → 0 | Loại các box thừa trên nội dung ngoài trường mục tiêu |
| val:8 | 10 → 8 | Vẫn nhận số điện thoại là ADDRESS, còn box thừa ở header |
| val:20 | 6 → 7 | Vẫn bỏ sót timestamp, nhầm giữa các dòng tiền |
| val:146 | 12 → 14 | Ảnh đảo ngược: vẫn nhầm lớp, độ phân giải không giúp |
| val:245 | 9 → 18 | Nhiều dự đoán thừa ở bảng hàng và header |

AP small (COCO) của ablation ≈ 0.397. Không đủ cơ sở để quy phần tăng AP cho việc cải thiện riêng vùng nhỏ.

## Ngưỡng triển khai

Micro precision/recall/F1, ghép cùng lớp với IoU ≥ 0.5:

| Score | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|
| 0.3 | 45.37% | 86.34% | 59.48% | 2230 | 293 |
| 0.4 | 52.62% | 84.24% | 64.78% | 1627 | 338 |
| 0.5 | 59.53% | 82.00% | 68.98% | 1196 | 386 |
| 0.6 | 66.59% | 79.81% | 72.60% | 859 | 433 |
| 0.7 | 73.96% | 76.55% | 75.23% | 578 | 503 |
| 0.8 | 81.67% | 72.07% | 76.57% | 347 | 599 |
| 0.9 | 90.85% | 63.87% | 75.01% | 138 | 775 |

Chọn 0.8 (F1 cao nhất trong lưới). So với 0.5: bớt 849 FP, mất 213 TP. Nếu ưu tiên không bỏ sót để người dùng tự lọc,
0.5 phù hợp hơn — lựa chọn cuối phụ thuộc chi phí nghiệp vụ của từng loại lỗi. Ngưỡng demo không áp dụng khi tính COCO AP.

**Quyết định:** model đánh giá cuối là `best.pt` epoch 9 (resize 800/1333), ngưỡng demo 0.8.
