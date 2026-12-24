# Kiểm định tái lập toàn dự án (TV5)

Sinh bởi `python scripts/reproduce_all.py` trong một bản clone mới, với môi trường mới
tạo từ `environment.yml`.

| File | Nội dung |
| :--- | :--- |
| `environment.json` | Phần cứng, hệ điều hành, phiên bản Python/thư viện/LaTeX, Git revision |
| `steps.json` | Từng lệnh đã chạy, mã thoát, thời gian |
| `comparison.json` | Đối chiếu từng lượt chạy với kết quả đã lưu trong repo |
| `parameter_selection.json` | Tham số ACO đã lưu, tham số lượt chạy lại tự chọn, số cấu hình hòa nhau |
| `benchmark_other_parameters.json` | Đối chiếu benchmark 2D với hai bộ tham số khác mà hai lượt chạy trước tự chọn |
| `spso_test/` | Bảng tổng hợp của bộ SPSO test chạy lại |
| `theory_check.json` | Kiểm tra độc lập các nhận định về A* và Theta* ở Chương 4 |

`git_clean: true` nghĩa là bản clone không có sửa đổi nào ngoài revision đã ghi.
Diễn giải, các lỗi đã sửa và phần chưa tái lập được: Phụ lục C của báo cáo (`report/appendices/C_tai_lap.tex`).
Để cập nhật: chạy lại script, chép `outputs/reproduction_record/` vào đây rồi chạy
`python scripts/build_spso_report.py`.
