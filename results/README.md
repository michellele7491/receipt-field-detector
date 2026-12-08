# Kết quả thực nghiệm

Log, config, môi trường và metric của từng run, lấy từ thư mục output trên Colab (checkpoint, prediction và ảnh không
đưa vào Git). Các bảng trong `report.md` tính lại được từ các file này.

| Thư mục | Nội dung | Mục báo cáo |
|---|---|---|
| `training_curves.png` | Train loss, validation AP50:95 tổng và theo lớp, theo epoch — vẽ từ `history.jsonl` | §3, §4 |
| `smoke_v1/`, `overfit_v1/`, `resume_check_v1/` | Kiểm tra trước baseline: forward/backward, overfit 12 ảnh, resume | §3 |
| `baseline_v1/` | Config, log, môi trường, `history.jsonl` và `epochs.csv` (12 epoch, resize 640/1024) | §3 |
| `ablation_resolution_v1/` | Như trên với resize 800/1333 (đổi đúng một biến, seed 42) + `error_analysis/` | §3, §4 |
| `test_resolution_v1/` | Metric test 783 ảnh của model đã chốt, log | §4 |
| `export_resolution_v1/` | ONNX export, parity 5/5, benchmark CPU PyTorch vs ONNX Runtime | §7 |
| `demo_v1/` | Kiểm tra API FastAPI: request hợp lệ/lỗi, latency | §7 |

Không gồm checkpoint (`*.pt`, `*.onnx`), `predictions.json`, `errors.json` và ảnh overlay — do dung lượng và do điều kiện
phân phối dữ liệu UIT-MLReceipts (xem `data/README.md`).
