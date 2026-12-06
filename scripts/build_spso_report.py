#!/usr/bin/env python3
"""Generate the quantitative TV5 report text and top views from audited raw data."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/topic4-mpl')

import numpy as np
from src.env.terrain_3d import Terrain3DEnv


def escape(text):
    mapping = {'_': r'\_', '&': r'\&', '%': r'\%', '#': r'\#', '$': r'\$'}
    return ''.join(mapping.get(c, c) for c in str(text))


def main():
    folder = ROOT/'results/spso_3d/test'
    manifest = json.loads((folder/'manifest.json').read_text())
    summaries = json.loads((folder/'summary.json').read_text())
    comparisons = json.loads((folder/'comparisons.json').read_text())
    rows = [json.loads(line) for line in (folder/'runs.jsonl').read_text().splitlines()]
    baseline = [r for r in summaries if r['variant'] == 'baseline']
    n = len(rows)
    success = sum(r['result']['success'] for r in rows)
    env = manifest['environment']
    lines = [r'\subsection{Kết quả thực đo}',
             f'Tổng cộng {n} lượt test; {success} lượt khả thi và {n-success} lượt thất bại. '
             'Tập tuning và tập test không trùng terrain hoặc optimizer seed. '
             'Cấu hình được giữ nguyên sau kiểm tra tuning.',
             r'\begin{table}[H]\centering\small',
             r'\caption{30 lần mỗi terrain/cấu hình; IQR là độ rộng khoảng tứ phân vị. '
             r'Thời gian là median trên mọi lần chạy, đơn vị giây.}',
             r'\input{../../results/spso_3d/test/summary.tex}', r'\end{table}']
    for row in baseline:
        objective = row['objective']
        if objective['n']:
            lines.append(f"Terrain {row['terrain_seed']}, baseline: {row['successes']}/{row['runs']} khả thi, "
                         f"median $F={objective['median']:.2f}$, IQR ${objective['iqr']:.2f}$; "
                         f"median chiều dài {row['length']['median']:.2f}. ")
    lines.extend([r'\subsection{Ablation và độ nhạy}',
                  'Hai so sánh ghép cặp theo optimizer seed trên từng terrain: bỏ khởi tạo hỗn hợp '
                  '(uniform init) và giảm quán tính từ 0.729 xuống 0.4. '
                  'Dùng Wilcoxon hai phía; hiệu chỉnh Holm trên toàn bộ so sánh có đủ cặp. '
                  'Kiểm định chỉ xét cặp mà cả hai lần chạy thành công; tỷ lệ thành công báo riêng.',
                  r'\begin{table}[H]\centering\small',
                  r'\caption{Hiệu $F_{baseline}-F_{variant}$ âm nghiêng về baseline. '
                  r'$p_H$ là p-value đã hiệu chỉnh Holm.}',
                  r'\begin{tabular}{llrrr}\toprule',
                  r'Terrain & Variant & Cặp & Median hiệu $F$ & $p_H$ ' + r'\\', r'\midrule'])
    for row in comparisons:
        p = row.get('holm_p')
        diff = row['median_F_baseline_minus_variant']
        ptext = '--' if p is None else f'{p:.4f}'
        dtext = '--' if diff is None else f'{diff:.2f}'
        lines.append(f"{row['terrain_seed']} & {escape(row['variant'])} & {row['paired_successes']} & "
                     f"{dtext} & {ptext} " + r'\\')
    lines.extend([r'\bottomrule\end{tabular}\end{table}'])
    significant = [r for r in comparisons if r.get('holm_p', 1) < .05]
    lines.append(f'Có {len(significant)}/{len(comparisons)} so sánh có $p_H<0.05$. '
                 'Không có cơ sở suy rộng một cấu hình tốt hơn trên mọi địa hình. '
                 'Độ nhạy này mô tả các cấu hình đã thử với cùng 1.220 lần đánh giá; '
                 'không phải tìm kiếm toàn bộ không gian tham số.')
    lines.extend([r'\subsection{Môi trường đo}',
                 f"CPU: {escape(env['cpu'])}. Python {escape(env['python'].split()[0])}; "
                 + ', '.join(f"{escape(k)} {escape(v)}" for k, v in env['packages'].items()) + '.',
                 f"Git revision nguồn test: \\texttt{{{env['git_revision'][:12]}}}; "
                 f"trạng thái tracked files khi bắt đầu: {'có sửa đổi' if env['git_dirty'] else 'sạch'}. "
                 'Các lượt chạy tuần tự trên CPU. Thời gian có overhead của tracemalloc; '
                 'bộ nhớ trong JSON/CSV là đỉnh cấp phát Python (MiB), không phải RSS.'])
    (ROOT/'report/uav3d/generated.tex').write_text('\n\n'.join(line.rstrip() for line in lines)+'\n', encoding='utf-8')
    top_views(folder, manifest)
    print(f'Generated report/uav3d/generated.tex from {n} saved test runs.')


def top_views(folder, manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig, axes = plt.subplots(1, len(manifest['terrain_seeds']), figsize=(13, 4))
    for ax, terrain in zip(np.atleast_1d(axes), manifest['terrain_seeds']):
        env = Terrain3DEnv.create_synthetic_terrain(seed=terrain, **manifest['config']['terrain'])
        ax.imshow(env.dem_matrix, extent=[0, env.max_x, 0, env.max_y], origin='lower', cmap='terrain')
        for threat in env.threats:
            r = threat.radius+env.uav_diameter
            ax.add_patch(Circle((threat.center_x, threat.center_y), r, fc='#ef4444', ec='#b91c1c', alpha=.55))
            ax.add_patch(Circle((threat.center_x, threat.center_y), r+env.danger_distance,
                                fill=False, ec='#f59e0b', ls='--'))
        representative = folder/f'representative_{terrain}.json'
        if representative.exists():
            record = json.loads(representative.read_text())
            p = np.array(record['result']['path'])
            ax.plot(p[:, 0], p[:, 1], 'o-', ms=3, color='#2563eb')
            ax.scatter(*p[0, :2], c='#16a34a', s=60, zorder=5)
            ax.scatter(*p[-1, :2], c='gold', marker='*', s=100, edgecolors='black', zorder=5)
            ax.set_title(f'Terrain {terrain} / seed {record["optimizer_seed"]}')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(folder/'top_views.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
