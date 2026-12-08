# Overfit trên tập train nhỏ

Kiểm tra pipeline trước baseline (notebook 02, phần 5): 12 ảnh train cố định phủ đủ bốn lớp, seed 42, batch 2,
300 optimizer steps, LR 0.0025, warm-up 20 bước, gradient clipping 1.0, không augmentation, khởi tạo từ pretrained COCO.

Kết quả (`results/overfit_v1/`): loss trung bình 20 bước giảm 5.33 → 0.25; AP50:95 trên chính 12 ảnh đạt 81.54%, AP50
99.21%; gradient hữu hạn; prediction sau khi nạp lại checkpoint khớp 12/12 ảnh. Đây là kiểm tra khả năng học của pipeline,
không phải metric tổng quát hóa.

Checkpoint chẩn đoán `diagnostic.pt` không dùng cho sản phẩm. Để chạy lại, đặt `RUN_OVERFIT=True` trong notebook 02.
