# Kịch bản TV5: 5 phút (đoạn 18:00–23:00 theo plan)

Bản nháp cho phần UAV độc lập. Hiện tên **Nguyễn Võ Thái Triều — TV5** trên
màn hình. Các hình dùng dữ liệu trong `results/spso_3d/test`; đọc số chính xác
trong `summary.csv` và `comparisons.json` trước khi quay. Chưa phải video đã nộp.

## 0:00–0:40 — Từ lưới 2D sang bài toán UAV

Chiếu `top_views.png` và `path_101.png`. Giới thiệu DEM, tọa độ tuyệt đối z,
độ cao tương đối h=z-Z(x,y), vùng cấm hình trụ, giới hạn góc. Nói rõ dùng địa
hình nhân tạo có seed để kiểm tra ý tưởng; chưa phải thí nghiệm bay thật.
Không dùng kết quả UAV để khẳng định SPSO thắng A* 2D vì hai mục tiêu khác nhau.

## 0:40–1:40 — Biểu diễn và thuật toán

Chiếu công thức `(rho, psi, phi)` trong mục 6.2 và hàm
`spherical_to_cartesian`. Giải thích góc nâng từ XY, hướng từ +X, N waypoint
trung gian, nối goal cố định. Giải thích pbest, gbest và cập nhật vận tốc.
Một nửa đàn có khởi tạo cung quanh đường thẳng; ablation dùng khởi tạo đều.
Giới hạn hướng tuyệt đối không tự đảm bảo góc rẽ: phải kiểm tra cả đoạn cuối.

## 1:40–2:35 — Hàm mục tiêu và kiểm tra tính khả thi

Trình bày F1 chiều dài, F2 threat, F3 độ cao, F4 đổi hướng/leo. Nhấn mạnh:
đường vi phạm ràng buộc không được trả là success; mức vi phạm chỉ dùng hướng
dẫn hạt đang bất khả thi. Chiếu test cực trị DEM giữa ô: hai đầu hợp lệ vẫn
có thể chạm núi. Giải thích chia đoạn theo ô, kiểm tra đa thức bậc hai và
khoảng cách giải tích tới vùng trụ. Nêu giới hạn: mô hình hình học và sai số
số thực, chưa có mô hình động lực học/bán kính lượn.

## 2:35–3:25 — Demo ngắn

Chuẩn bị sẵn môi trường và cửa sổ hình, tránh cài thư viện trong video:

```bash
python main.py --planner spso_3d --terrain-seed 42 --seed 3 \
  --save-result outputs/video_uav.json --save-plot outputs/video_uav.png
python scripts/validate_spso_results.py results/spso_3d/test
```

Xoay hình bằng cửa sổ `--visualize` nếu máy có giao diện đồ họa. Chỉ đường
bay qua waypoint, vùng cấm đã nới R+D, vành nguy hiểm R+D+S, start/goal.
File demo mặc định dùng config khác study; không gọi chi phí demo là một
hàng của bảng benchmark. Nếu cần demo đúng study, dùng các path đại diện
đã lưu và seed được ghi trong `representative_101.json`.

## 3:25–4:30 — Kết quả và phân tích

Chiếu `summary.csv`, `convergence.png` và bảng kiểm định của báo cáo:
3 terrain × 3 cấu hình × 30 seed = 270 lượt test; 1.220 đánh giá/lượt.
Đọc success rate, median/IQR cho F và runtime; trình bày ảnh hưởng của khởi
tạo và w=0.4 so với w=0.729. Kết luận chỉ theo chiều hiệu F và p-value Holm
thực đo; không diễn giải p>0.05 thành chứng minh hai cấu hình tương đương.
Nêu runtime có tracemalloc và số nhớ là Python allocation peak, không phải RSS.

## 4:30–5:00 — Hạn chế và bàn giao

Không bảo đảm completeness/tối ưu; số terrain và dạng vật cản còn hạn chế,
cần kiểm tra DEM thực và quỹ đạo trơn. NFL gợi ý lựa chọn theo cấu trúc bài
toán, không chứng minh SPSO luôn vượt A*. Nêu artifact/code/README có thể chạy
lại. Kết luận toàn nhóm, tỷ lệ đóng góp, khai báo AI chung và kiểm định toàn
repo sau merge cần hoàn thiện cùng các thành viên.
