# Dữ liệu — UIT-MLReceipts

Dữ liệu không đi kèm repository. Cấu trúc thư mục khi chạy local hoặc trên Colab:

```text
raw/UIT-MLReceipts/
  train/   train.json
  val/     val.json
  test/    test.json
manifests/ candidate_v1.jsonl và approval sau review
```

Nguồn: [paper](https://www.rev-jec.org/index.php/rev-jec/article/view/330), [link tác giả](https://tinyurl.com/uit-ml-receipts). Paper công bố cho nghiên cứu phi thương mại; trường license trong file JSON là Unknown, nên repository không phân phối lại ảnh, crop hay annotation.

Raw: 1.000 train/358 val/789 test, tổng 2.147 ảnh và 13.072 vùng. Nhãn COCO: images, annotations, categories; bbox xywh. ID nguồn 15–18 phải map qua tên lớp. Một field có thể gồm nhiều vùng. Annotation không bao phủ mọi dòng chữ và không phải mask tờ giấy.

Kiểm tra tự động phát hiện 5 nhóm ảnh trùng byte xuyên split (annotation khác nhau), 10 ảnh lệch kích thước và 4 ảnh có box không dương. Sau review trực quan 41 mẫu (36 đạt, 5 cách ly), manifest giữ 986 train / 354 val / 783 test, loại 5 bản train trùng và cách ly 19 ảnh.

Dữ liệu gốc không bị sửa; box không được tự scale khi chưa xác định được hệ tọa độ (các ảnh này được cách ly). Khi trùng xuyên split, giữ bản theo thứ tự ưu tiên test > val > train. Test không được dùng để chọn model, quy tắc hay ngưỡng.

Manifest: document_id, raw_path tương đối DATA_ROOT, split, hash, image_id, kích thước, reasons, status, visual_review. Hash đảm bảo toàn vẹn nhưng không phát hiện ảnh gần trùng hay nhiều ảnh cùng cửa hàng; đánh giá tổng quát sang cửa hàng mới cần thêm bước kiểm tra near-duplicate và tách split theo cửa hàng.
