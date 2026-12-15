# Manual test — ảnh do bạn tự upload

1. Upload **ảnh gốc (nội dung)** vào `manual_test/content/` và **ảnh tham chiếu (style)** vào `manual_test/style/`
   (GitHub web: *Add file → Upload files*). Định dạng: jpg, png, webp, bmp. Tên file tuỳ ý.
2. Chạy workflow **Manual Test** (Actions). Cũng có thể dán URL ảnh thay vì upload.
3. Ghép cặp: 1 style → dùng cho mọi ảnh nội dung · 1 nội dung → thử mọi style · số lượng bằng nhau → ghép theo thứ tự tên file.
4. Tải artifact `manual-test-…`: mở `index.html` (slider gốc/Plus, tích "Xem 1:1" để soi từng pixel) hoặc xem các PNG.

Mỗi cặp xuất ra `original_model.png`, `plus_model.png` (độ phân giải gốc, PNG), `compare_side_by_side.png`,
`compare_4up.png`, `diff_heatmap.png`, `detail_crops.jpg`, `diagnostics.jpg`, `color_histograms.png`, `metrics.json`.
