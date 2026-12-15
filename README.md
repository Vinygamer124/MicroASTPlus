# MicroAST-Plus

Huấn luyện thêm [MicroAST](https://github.com/EndyWon/MicroAST) thành model mới **MicroAST-Plus**: ít mờ hơn, chi tiết hơn, bớt "AI".
Dùng `sh` (điều phối), `yml` (GitHub workflow) và `py` (train/đánh giá/ONNX).

## Cách dùng
1. Tạo repo, đẩy toàn bộ thư mục này lên. Bật *Settings → Actions → Workflow permissions → Read and write*.
2. Không cần link trọng số: repo MicroAST gốc đã kèm sẵn trong thư mục `models/` (Setup tự lấy). `weights_url` chỉ dùng nếu bạn muốn trọng số khác.
3. Chạy workflow **Setup** một lần: tải code, trọng số gốc, COCO + DIV2K (content), WikiArt + DTD (style) → Release `resources`.
4. Chạy workflow **Automatic Training**, chọn `30`, `60` hoặc `detailed` (300 phút). Hết giờ nó tự bắn workflow kế tiếp, nối tiếp đến khi đạt điều kiện dừng.
5. Mỗi round tạo Release `round-N`: `report.md` (thông số + chỉ số), `report_images.zip` (20 ảnh: nội dung | style | MicroAST gốc | MicroAST-Plus) và `MicroAST-Plus.onnx`.
6. Khi dừng: Release `microast-plus-final` (ONNX + trọng số .pth). Chạy lại Automatic Training bất kỳ lúc nào để train thêm tiếp từ checkpoint.

## Điều kiện "đã chi tiết, bớt AI" (config.yml → stop)
Tự đo trên 20 cặp cố định (không dùng để train): độ nét gấp ≥1.35× bản gốc, artifact tần số cao không tệ hơn gốc, khoảng cách style không quá 1.3×. Đây là proxy tự động; hãy xem ảnh thật. Mặc định có thêm `plateau_patience: 3` để không đốt giờ vô ích — đặt `0` nếu muốn nối tiếp vô hạn thật sự.

## Lưu ý
- Runner mặc định chỉ có CPU nên chậm; đặt Variable `TRAIN_RUNNER` sang runner GPU nếu có.
- `src/adapter.py` là chỗ duy nhất phụ thuộc API MicroAST; nếu lỗi import/forward, chỉnh ở đó (Setup có xuất `microast_api.txt` để tham khảo).
- Cải thiện độ nét đến từ: dữ liệu nhiều/chất lượng hơn, crop-resize đa tỉ lệ, loss chống mờ (Sobel đa tỉ lệ), identity loss, lr giảm dần theo round.
