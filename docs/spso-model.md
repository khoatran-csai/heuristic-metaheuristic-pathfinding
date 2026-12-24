# SPSO/UAV 3D: đặc tả triển khai của TV5

## Nguồn và phạm vi

- Phung, M. D. & Ha, Q. P. (2021), *Safety-enhanced UAV Path Planning with
  Spherical Vector-based Particle Swarm Optimization*, Applied Soft Computing 107,
  107376. DOI: https://doi.org/10.1016/j.asoc.2021.107376;
  bản đọc: https://arxiv.org/abs/2104.10033 (v1).
- Đối chiếu `MyCost.m`, `SphericalToCart.m`, `SPSO_MAIN.m` tại
  https://github.com/duongpm/SPSO/tree/30bcef24b4cf62d06f50afb0d67368588dd148b4.
- Python được tự hiện thực trên giao diện chung của repo. Không chép mã MATLAB.
  Thí nghiệm chính dùng địa hình nhân tạo với các điều chỉnh bên dưới. Scenario 3 của
  paper được dựng lại trên DEM Christmas Island thật (`configs/spso_paper.yaml`); bảy
  kịch bản còn lại không có cấu hình công khai nên không tái hiện.

## Trạng thái và miền tìm kiếm

`Point3D = (x, y, z)` tính theo cùng một đơn vị độ dài; `z` là độ cao tuyệt đối.
DEM có phần tử `[row, col] = Z(col * resolution, row * resolution)` và nội suy
song tuyến tính. Độ cao tương đối là `h = z - Z(x,y)`.

Đường bay gồm start, N waypoint trung gian và goal. Mỗi phần tử hạt là
`(rho, psi, phi)`, với psi là góc nâng từ mặt phẳng XY và phi là hướng từ trục +X:

```
dx = rho * cos(psi) * cos(phi)
dy = rho * cos(psi) * sin(phi)
dz = rho * sin(psi)
```

Cộng dồn N vector từ start, sau đó nối goal cố định. Không kẹp waypoint Đề-các
vào biên vì thao tác đó làm đổi hình học đường bay. `rho` có cận dương và cận
trên mặc định `2 * distance(start, goal) / N`; phi nằm trong một khoảng quanh
hướng start→goal, psi nằm trong giới hạn leo/hạ. Các góc tính bằng radian trong
code, cấu hình nhập bằng độ. Trường hợp start=goal trả đường đứng yên riêng.

## Ràng buộc và hàm mục tiêu

Đường được chấp nhận chỉ khi **mọi đoạn**, kể cả đoạn cuối tới goal, thỏa:

- Trong miền XY của DEM; mọi tọa độ hữu hạn.
- `h_min <= z - Z(x,y) <= h_max` trên toàn đoạn.
- Không chạm vùng trụ có bán kính `R + D` và trần tuyệt đối `height`.
  `D` là khoảng nới bảo thủ theo ký hiệu kích thước UAV của nguồn, mặc định 1;
  `S` là bề rộng vành nguy hiểm, mặc định 10. Trụ mặc định cao vô hạn.
- Mọi đoạn có độ dài chiếu XY dương, góc leo/hạ tuyệt đối không vượt
  `psi_max_deg`, góc đổi hướng ngang không vượt `phi_max_deg`, và thay đổi
  góc leo giữa hai đoạn không vượt `climb_change_max_deg` (mặc định 45°).

`F = b1*F1 + b2*F2 + b3*F3 + b4*F4`, chỉ hữu hạn khi khả thi:

- F1: tổng chiều dài Euclid 3D.
- F2: tổng chi phí theo khoảng cách nhỏ nhất từ hình chiếu đoạn bay tới tâm trụ
  (chỉ phần ở dưới trần trụ). Đặt C=R+D: bằng 0 khi d>C+S, bằng C+S-d khi
  C<d<=C+S, vô hạn khi d<=C.
- F3: tổng `abs(h - (h_min+h_max)/2)` tại **tất cả** waypoint, kể cả hai đầu.
- F4: tổng góc đổi hướng ngang và tổng trị tuyệt đối thay đổi góc leo.
  Hai hệ số bên trong mặc định 1; đơn vị radian. Vượt giới hạn góc là bất khả thi.

PSO lưu pbest/gbest theo thứ tự ưu tiên: khả thi trước, sau đó F nhỏ hơn;
khi chưa khả thi dùng tổng độ vi phạm chuẩn hóa để hướng dẫn tìm kiếm.
Giá trị hướng dẫn này không được báo cáo như F của một lời giải hợp lệ.
Khởi tạo và số vòng lặp hữu hạn, không lặp vô hạn để chờ hạt khả thi.
Một nửa đàn khởi tạo ngẫu nhiên đều trong miền cầu; phần còn lại mã hóa các
cung lệch ngang/đứng quanh đường start→goal, gồm một đường thẳng. Đây là thiên
lệch khởi tạo tự thiết kế, không gọi A* hay dùng lời giải tối ưu của bản đồ.
Vận tốc được giới hạn theo tỷ lệ chiều rộng miền biến, phản hướng khi vượt biên;
vị trí cầu được kẹp vào miền. Cập nhật đồng bộ theo gbest của vòng trước.
`function_evals = particles * (iterations + 1)` gồm cả khởi tạo;
history gồm khởi tạo và từng vòng, có thể bắt đầu bằng vô hạn.

## Khác biệt cần công khai khi báo cáo

Paper v1 dùng công thức góc cực tại (26)–(28), trong khi MATLAB dùng góc nâng
và hoán đổi sin/cos của hướng XY. Ở đây dùng quy ước góc nâng/+X ở trên.
Chỉ số phương trình trong TODO cũ không chính xác; đối chiếu theo tên đại lượng.
MATLAB biểu diễn độ cao tương đối và kẹp waypoint, còn repo dùng z tuyệt đối.
Ở đây kiểm tra cả đoạn bay với DEM nội suy và vùng trụ, dùng ràng buộc góc cứng,
F4 radian và xử lý bất khả thi hữu hạn. Không mô phỏng động lực học, thời gian,
bán kính lượn hay quỹ đạo trơn liên tục của máy bay thật.

Độ cao dọc một đoạn trên mỗi ô DEM là hàm bậc hai. Kiểm tra hai đầu và cực trị
trong ô cho phép kiểm tra clearance trên toàn đoạn, thay cho chỉ lấy mẫu thưa.
Kiểm tra trụ dùng khoảng cách đoạn–tâm giải tích và cắt đoạn theo trần trụ.
Đảm bảo này chỉ áp dụng cho mô hình DEM nội suy, trong sai số số thực.

## Tùy chọn không gian tìm kiếm

- `encoding: spherical` (mặc định) hoặc `cartesian`: PSO thường với biến là tọa độ waypoint,
  dùng làm baseline. Quy tắc cập nhật, hàm mục tiêu và ngân sách giống hệt nhau.
- `altitude_frame: absolute` (mặc định) hoặc `terrain`: biến thứ ba là độ cao trên mặt đất như
  mã MATLAB. Đường trả về và mọi kiểm tra luôn dùng z tuyệt đối.

## Thực nghiệm

Dùng terrain seed cố định, tách tuning/test; optimizer seed riêng để tránh đổi
bài toán khi đổi seed thuật toán. Chạy ít nhất 30 lần/instance test, ghi cả thất
bại; median/IQR của F chỉ tính trên lần thành công và luôn kèm success rate.
Lưu path, thành phần chi phí, history, thời gian, bộ nhớ Python do tracemalloc đo,
phiên bản thư viện, phần cứng, config và Git revision. Không so sánh F 3D với
chiều dài A* 2D hay gọi chênh lệch đó là optimality gap.

Kiểm định tái lập toàn repo sau merge: `results/reproduction/README.md`.
