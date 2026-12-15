# MicroAST-Plus

Huấn luyện thêm [MicroAST](https://github.com/EndyWon/MicroAST) thành model mới **MicroAST-Plus**: ít mờ hơn, chi tiết hơn, bớt "AI".
Dùng `sh` (điều phối), `yml` (GitHub workflow) và `py` (train/đánh giá/ONNX).

## Cách dùng
1. Tạo repo, đẩy toàn bộ thư mục này lên. Bật *Settings → Actions → Workflow permissions → Read and write*.
2. Không cần link trọng số: repo MicroAST gốc đã kèm sẵn trong thư mục `models/` (Setup tự lấy). `weights_url` chỉ dùng nếu bạn muốn trọng số khác.
3. Chạy workflow **Setup** một lần: tải code, trọng số gốc, COCO + DIV2K (content), WikiArt + DTD (style) → Release `resources`.
4. Chạy workflow **Automatic Training**, chọn `30`, `60` hoặc `detailed` (300 phút). Hết giờ nó tự bắn workflow kế tiếp, nối tiếp đến khi đạt điều kiện dừng.
5. Mỗi round tạo Release `round-N`: `report.md` (thông số + **16 chỉ số**), `metrics.csv`, `report_images.zip` và `MicroAST-Plus.onnx`. Zip có **63 ảnh**: mỗi cặp 3 ảnh (`pair_XX` 4 cột nội dung|style|gốc|Plus · `detail_XX` crop 100% · `diff_XX` bản đồ biên + chênh lệch + phổ FFT) và 3 biểu đồ tổng hợp (`summary_scorecard`, `summary_distribution`, `summary_history`).
6. Khi dừng: Release `microast-plus-final` (ONNX + trọng số .pth). Chạy lại Automatic Training bất kỳ lúc nào để train thêm tiếp từ checkpoint.

## 16 chỉ số đánh giá (4 nhóm)
- **Chi tiết & độ nét**: độ nét Sobel, chi tiết mịn Laplacian đa tỉ lệ, năng lượng tần số cao so với ảnh nội dung, tương phản cục bộ.
- **Artifact kiểu AI**: đỉnh phổ tần số cao, lưới 4/8px (biên khối), nhiễu vùng phẳng, % điểm ảnh vượt dải màu.
- **Giữ nội dung**: tương quan biên, SSIM cấu trúc, khoảng cách nội dung VGG.
- **Khớp style**: khoảng cách style VGG, texture Gram, phân bố màu (Wasserstein), độ rực màu, dải tương phản.
Báo cáo ghi từng chỉ số "Plus tốt/kém/ngang" và số cặp thắng/thua. **Tiêu chí dừng vẫn là 3 chỉ số cũ** (không đổi hành vi train); 13 chỉ số còn lại để bạn đánh giá.

## Manual Test — tự upload ảnh gốc + ảnh tham chiếu
Upload ảnh vào `manual_test/content/` và `manual_test/style/` (hoặc dán URL), chạy workflow **Manual Test**. Mỗi cặp xuất ở **độ phân giải gốc, không resize** (đệm bội số 8 rồi cắt lại đúng WxH; ảnh >8MP tự chạy theo ô có chồng lấp): `original_model.png`, `plus_model.png` (riêng từng bản), `compare_side_by_side.png`, `compare_4up.png`, `diff_heatmap.png`, `detail_crops.jpg`, `diagnostics.jpg`, `color_histograms.png`, `metrics.json` và `index.html` (slider gốc↔Plus, xem 1:1). Chi tiết ở `manual_test/README.md`.

## Điều kiện "đã chi tiết, bớt AI" (config.yml → stop)
Tự đo trên 20 cặp cố định (không dùng để train): độ nét gấp ≥1.35× bản gốc, artifact tần số cao không tệ hơn gốc, khoảng cách style không quá 1.3×. Đây là proxy tự động; hãy xem ảnh thật. Mặc định có thêm `plateau_patience: 3` để không đốt giờ vô ích — đặt `0` nếu muốn nối tiếp vô hạn thật sự.

## Lưu ý
- Runner mặc định chỉ có CPU nên chậm; đặt Variable `TRAIN_RUNNER` sang runner GPU nếu có.
- `src/adapter.py` là chỗ duy nhất phụ thuộc API MicroAST; nếu lỗi import/forward, chỉnh ở đó (Setup có xuất `microast_api.txt` để tham khảo).
- Cải thiện độ nét đến từ: dữ liệu nhiều/chất lượng hơn, crop-resize đa tỉ lệ, loss chống mờ (Sobel đa tỉ lệ), identity loss, lr giảm dần theo round.

## Chống lệch style (ám màu)
Round mới thêm 2 loss: `color_weight` (khớp phân vị/trung bình/độ lệch chuẩn màu RGB với style) và `anchor_weight` (neo màu + ánh sáng tần số thấp về model MicroAST gốc đóng băng, vẫn để tự do ở chi tiết). Tắt anchor bằng `anchor_weight: 0` nếu muốn train nhanh hơn. Tiêu chí dừng có thêm `max_color_ratio`; `require_sharp: false` bỏ yêu cầu độ nét Sobel (đặt `true` để trở lại như cũ).
