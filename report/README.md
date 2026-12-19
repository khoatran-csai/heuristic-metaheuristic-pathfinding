# Nền báo cáo LaTeX

## Phần TV5 đang sử dụng

`uav3d/main.tex` là báo cáo độc lập cho mục 6.2 (SPSO/UAV), phần tổng kết
mở rộng và phụ lục cá nhân. Đây là phần được viết mới cho Chủ đề 4.
Số liệu lấy từ `results/spso_3d/test`, có dữ liệu thô, manifest và script tái lập.

Từ thư mục gốc repo:

```bash
python scripts/validate_spso_results.py results/spso_3d/test
python scripts/build_spso_report.py
cd report/uav3d
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

PDF sinh ra tại `report/uav3d/main.pdf` (không đưa file build vào Git).
Để ghép vào báo cáo chung, dùng các tệp trong `uav3d/sections`, điều chỉnh
đường dẫn hình/bảng và bibliography theo tài liệu nhóm; `main.tex` riêng đặt
chương 6, mục 6.2 và chương 7 để đối chiếu plan. `generated.tex` do script
sinh từ dữ liệu test. Kịch bản video cá nhân: `docs/spso-video-script.md`.
Các nội dung cần xác nhận từ nhóm được ghi rõ trong phần kết luận/phụ lục.

## Template được nhập ở commit nền

Nhập từ thư mục `C05115-MetaHeuristicVsHeuristicSearch` do thành viên cung cấp.
Commit nền giữ nguyên các tệp `.tex` và ảnh `.png`; bỏ PDF đã biên dịch,
tệp tạm LaTeX và `.DS_Store`.

## Nội dung hiện có

- `main.tex` và `images/`: template báo cáo cũ về IMDB/Bidirectional GRU.
  Tiêu đề, thông tin học kỳ, nội dung và số liệu cũ cần được thay khi soạn
  báo cáo Chủ đề 4; đây chưa phải kết quả của dự án tìm đường.
- `thetastar/`: báo cáo Theta* được cung cấp cùng template, gồm mã LaTeX,
  hình, bảng và `numbers.tex`. Nội dung và số liệu được giữ để đối chiếu,
  cần kiểm chứng nguồn và tái lập trước khi dùng trong báo cáo chung.

## Biên dịch

Cần bộ TeX Live có hỗ trợ tiếng Việt (T5, Babel Vietnamese) và các gói
được khai báo trong `main.tex`, cùng `latexmk`/`pdflatex`.

Từ thư mục gốc repository:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Để biên dịch báo cáo Theta* riêng, từ thư mục gốc repository:

```bash
cd report/thetastar
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

PDF và các tệp tạm được bỏ qua bởi `.gitignore` trong thư mục này.
