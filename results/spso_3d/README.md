# Kết quả SPSO/UAV 3D của TV5

Dữ liệu đo trên DEM nhân tạo, không phải số liệu từ paper hay benchmark UAV thực.
Cấu hình: `configs/spso_experiments.yaml`. Nguồn planner/study: revision
`522a48104655` (xem SHA đầy đủ trong manifest).

## Tập test chính

- 3 terrain (101, 102, 103) × 3 cấu hình × 30 optimizer seed = **270 lượt**.
- Mỗi lượt: 20 hạt × (60 vòng + khởi tạo) = **1.220 đánh giá**.
- Tất cả 270 lượt khả thi trong mô hình hình học đã định nghĩa.
- Baseline median F / IQR: terrain 101: **509.51 / 21.68**;
  terrain 102: **581.88 / 17.80**; terrain 103: **531.20 / 23.89**.
- Median runtime khoảng 1.21 giây/lượt, có overhead tracemalloc; chỉ số memory
  là Python allocation peak, không phải peak RSS.
- 3/6 kiểm định Wilcoxon hai phía có p-value Holm < 0.05: baseline so với
  low inertia trên terrain 101, 102 và uniform init trên terrain 103.
  Kết quả có phạm vi theo terrain/cấu hình; không kết luận ưu thế phổ quát.

`test/runs.jsonl` lưu mọi đường bay, thành phần chi phí, lịch sử và số đo.
`manifest.json` lưu cấu hình, seed, Git revision, phiên bản và CPU.
Các DEM `.npy` có hash ma trận trong manifest. `summary.csv/json/tex` và
`comparisons.json` chứa số liệu tổng hợp; các hình `.png` có độ phân giải
300 DPI. Đường minh họa lấy từ lượt có F gần median nhất, ghi rõ seed trong
`representative_*.json`.

## Tập kiểm tra tuning

`tuning/` dùng terrain 901, 902 và optimizer seed 1000–1004, tách khỏi test.
Đây là kiểm tra cấu hình/pipeline, không phải bảng benchmark 30 lần.
Cấu hình được chốt trong commit `ee4dc86` trước test. Lần kiểm tra ban đầu
được lưu local ở `outputs/spso_tuning_pre_budget_audit`; sau khi sửa bộ đếm
ở `522a481`, chạy lại tập tuning để dữ liệu bàn giao có cùng cách đếm với test.
Không thay tham số dựa trên kết quả test. Manifest ghi đúng revision và trạng
thái tracked files ở mỗi lần chạy; thay đổi tài liệu đang soạn có thể làm cờ
`git_dirty` bật dù code thuật toán không đổi.

## Tái lập và kiểm chứng

Từ repo root, trong môi trường có thư viện theo requirements/lock file:

```bash
python scripts/validate_spso_results.py results/spso_3d/test
python scripts/validate_spso_results.py results/spso_3d/tuning
python scripts/run_spso_experiments.py --output results/spso_3d/test --render-only
python scripts/build_spso_report.py
# Chạy phép đo mới, dùng thư mục mới để giữ nguyên bằng chứng cũ:
python scripts/run_spso_experiments.py --phase test --output outputs/spso_test_rerun
```

Validator kiểm tra tập seed đủ/duy nhất, DEM/hash, ngân sách, endpoint,
clearance toàn đoạn, vùng cấm, góc, chi phí tính lại và history không tăng.
Không yêu cầu runtime/peak allocation giống từng byte giữa các lần đo.
Báo cáo phần việc TV5: `report/uav3d/main.tex`.
