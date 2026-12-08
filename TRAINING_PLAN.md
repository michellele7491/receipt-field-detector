# Cấu hình huấn luyện

## Model và dữ liệu đầu vào

Faster R-CNN ResNet50-FPN pretrained COCO; head 5 lớp (4 trường + background). Đóng băng stem và layer1, huấn luyện
layer2–4, FPN, RPN và head; FrozenBatchNorm. Ảnh RGB float32 [0, 1]; normalize và resize giữ tỷ lệ thực hiện bên trong
model. Không dùng augmentation ngẫu nhiên.

| Tham số | Giá trị |
|---|---|
| Train / validation / test | 986 / 354 / 783 |
| Batch / seed | 2 / 42 |
| Optimizer | SGD, momentum 0.9, weight decay 0.0005 |
| LR / warm-up | 0.0025 / 500 bước, bắt đầu từ 0.001 × LR |
| Lịch LR | 12 epoch; ×0.1 sau epoch 8 và 11 |
| Gradient clipping | norm 1.0 |
| Resize baseline | cạnh ngắn 640, cạnh dài tối đa 1024 |
| Resize ablation | cạnh ngắn 800, cạnh dài tối đa 1333 |
| Chọn checkpoint | AP50:95 validation cao nhất |

Baseline và ablation khởi tạo độc lập từ cùng trọng số pretrained, chỉ khác chính sách resize. Epoch trong log đánh số từ
0 (epoch 9 tương ứng `val_epoch_008`).

## Kiểm tra pipeline trước khi huấn luyện

| Kiểm tra | Mục đích | Kết quả |
|---|---|---|
| Smoke | Forward/backward/optimizer chạy đúng trên một batch | Đạt |
| Overfit 12 ảnh train (300 bước, warm-up 20) | Pipeline nhãn–tọa độ–loss học được | Loss 5.33 → 0.25; AP50:95 81.54%, AP50 99.21%; reload 12/12 |
| Resume | Lưu/nạp lại cho cùng trạng thái model, optimizer, RNG | Đạt |

## Kết quả và lựa chọn

| Run | AP50:95 validation | Epoch tốt nhất |
|---|---:|---:|
| Baseline 640/1024 | 58.27% | 9 |
| Ablation 800/1333 | 59.31% | 9 |

Chọn ablation epoch 9. Ngưỡng demo 0.8 cho micro F1 cao nhất trên lưới validation {0.3, …, 0.9}. COCO AP tính trên toàn
bộ dự đoán (score ≥ 0.001, tối đa 100 box/ảnh), không cắt theo ngưỡng demo. Test chạy một lần sau khi cố định model và
ngưỡng: AP50:95 52.55%, AP50 74.25%.

## Tái lập

Notebook 02 chứa toàn bộ tham số. Mỗi run lưu config, môi trường, provenance (hash dữ liệu, annotation, source), history
và checkpoint. Resume từ `last.pt` của cùng run với cùng source, runtime, manifest và annotation; epoch đang dở được chạy
lại. Đánh giá test và export lưu ở thư mục riêng.

## Tham khảo

- TorchVision detection finetuning: https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html
- Lịch 1x của MMDetection: https://github.com/open-mmlab/mmdetection/blob/main/configs/_base_/schedules/schedule_1x.py
- UIT-MLReceipts: https://www.rev-jec.org/index.php/rev-jec/article/view/330

Kết quả không nhằm tái lập benchmark công bố (khác split sau lọc và recipe).
