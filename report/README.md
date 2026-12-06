# Nền báo cáo LaTeX

Nhập từ thư mục `C05115-MetaHeuristicVsHeuristicSearch` do thành viên cung cấp.
Commit nền giữ nguyên các tệp `.tex` và ảnh `.png`; bỏ PDF đã biên dịch,
tệp tạm LaTeX và `.DS_Store`.

## Nội dung hiện có

- `main.tex` và `images/`: template báo cáo cũ về IMDB/Bidirectional GRU.
  Tiêu đề, thông tin học kỳ, nội dung và số liệu cũ cần được thay khi soạn
  báo cáo Chủ đề 4; đây chưa phải kết quả của dự án tìm đường.
- `Theta*/`: báo cáo Theta* được cung cấp cùng template, gồm mã LaTeX,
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
cd 'report/Theta*'
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

PDF và các tệp tạm được bỏ qua bởi `.gitignore` trong thư mục này.
