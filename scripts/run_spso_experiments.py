#!/usr/bin/env python3
"""Fixed-seed UAV study, independent of the unfinished 2D benchmark pipeline."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/topic4-mpl')

import numpy as np
import yaml
from scipy.stats import wilcoxon

from src.core.types import PlanResult
from src.env.terrain_3d import Terrain3DEnv
from src.planners.spso_uav3d import SPSOUAV3DPlanner
from src.utils.result_io import json_safe
from src.utils.visualizer import plot_3d_uav_result


def write_json(path, data):
    Path(path).write_text(json.dumps(json_safe(data), ensure_ascii=False, indent=2,
                                     allow_nan=False) + '\n', encoding='utf-8')


def summary(values):
    if not values:
        return dict(n=0, median=None, q25=None, q75=None, iqr=None)
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return dict(n=len(values), median=float(median), q25=float(q25),
                q75=float(q75), iqr=float(q75-q25))


def holm(pvalues):
    """Holm-adjust p-values in the order supplied."""
    order = np.argsort(pvalues)
    adjusted = np.zeros(len(pvalues))
    previous = 0.
    for rank, index in enumerate(order):
        previous = max(previous, min(1., (len(pvalues)-rank)*pvalues[index]))
        adjusted[index] = previous
    return adjusted.tolist()


def environment_info():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    cpu = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    return dict(python=sys.version, platform=platform.platform(), cpu=cpu,
                logical_cpus=os.cpu_count(), git_revision=git('rev-parse', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                packages={name: importlib.metadata.version(name) for name in
                          ['numpy', 'scipy', 'matplotlib', 'pyyaml', 'pytest']},
                timing='BasePlanner.plan wall time including tracemalloc overhead',
                memory='tracemalloc Python peak MiB; not process peak RSS',
                execution='Sequential CPU runs; no parallel benchmark workers')


def run(args):
    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seeds = cfg[f'{args.phase}_terrain_seeds']
    optimizer_seeds = cfg[f'{args.phase}_optimizer_seeds']
    if args.runs:
        optimizer_seeds = optimizer_seeds[:args.runs]
    manifest = dict(phase=args.phase, config=cfg,
                    config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    environment=environment_info(), optimizer_seeds=optimizer_seeds,
                    terrain_seeds=seeds, instances={})
    write_json(output / 'manifest.json', manifest)
    records = []
    for terrain_seed in seeds:
        options = dict(cfg['terrain'])
        env = Terrain3DEnv.create_synthetic_terrain(seed=terrain_seed, **options)
        height = (env.h_min+env.h_max)/2
        start = (.1*env.max_x, .1*env.max_y, env.get_elevation(.1*env.max_x, .1*env.max_y)+height)
        goal = (.9*env.max_x, .9*env.max_y, env.get_elevation(.9*env.max_x, .9*env.max_y)+height)
        np.save(output / f'dem_{terrain_seed}.npy', env.dem_matrix)
        manifest['instances'][str(terrain_seed)] = dict(start=start, goal=goal,
                dem_sha256=hashlib.sha256(env.dem_matrix.tobytes()).hexdigest(),
                threats=[asdict(t) for t in env.threats])
        for variant, overrides in cfg['variants'].items():
            planner_cfg = dict(cfg['planner'], **overrides)
            for seed in optimizer_seeds:
                result = SPSOUAV3DPlanner(env, config=planner_cfg).plan(start, goal, seed=seed)
                if result.success:
                    assert all(env.is_collision_free(a, b) for a, b in zip(result.path[:-1], result.path[1:]))
                record = dict(terrain_seed=terrain_seed, variant=variant, optimizer_seed=seed,
                              result=asdict(result))
                records.append(json_safe(record))
                # Flush every run, including failures, so an interruption loses no completed run.
                with (output / 'runs.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False)+'\n')
            succeeded = sum(r['result']['success'] for r in records
                            if r['terrain_seed'] == terrain_seed and r['variant'] == variant)
            print(f'{args.phase}: terrain={terrain_seed}, {variant}: {succeeded}/{len(optimizer_seeds)} feasible', flush=True)
    write_json(output / 'manifest.json', manifest)
    analyze(output, records, manifest)


def analyze(output, records, manifest):
    groups = defaultdict(list)
    for record in records:
        groups[(record['terrain_seed'], record['variant'])].append(record)
    summaries = []
    for (terrain, variant), runs in groups.items():
        success = [r for r in runs if r['result']['success']]
        item = dict(terrain_seed=terrain, variant=variant, runs=len(runs), successes=len(success),
                    success_rate=len(success)/len(runs),
                    objective=summary([r['result']['cost'] for r in success]),
                    length=summary([r['result']['metadata']['components']['length'] for r in success]),
                    runtime_sec=summary([r['result']['runtime_sec'] for r in runs]),
                    python_peak_mib=summary([r['result']['peak_memory_mb'] for r in runs]),
                    function_evals=sorted(set(r['result']['function_evals'] for r in runs)))
        summaries.append(item)
    write_json(output / 'summary.json', summaries)
    with (output / 'summary.csv').open('w', newline='') as stream:
        fields = ['terrain_seed', 'variant', 'runs', 'successes', 'success_rate', 'F_median', 'F_iqr',
                  'length_median', 'runtime_median_sec', 'runtime_iqr_sec', 'python_peak_mib_median']
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in summaries:
            writer.writerow(dict(terrain_seed=row['terrain_seed'], variant=row['variant'], runs=row['runs'],
                successes=row['successes'], success_rate=row['success_rate'],
                F_median=row['objective']['median'], F_iqr=row['objective']['iqr'],
                length_median=row['length']['median'], runtime_median_sec=row['runtime_sec']['median'],
                runtime_iqr_sec=row['runtime_sec']['iqr'], python_peak_mib_median=row['python_peak_mib']['median']))
    comparisons = []
    for terrain in manifest['terrain_seeds']:
        baseline = {r['optimizer_seed']: r for r in groups[(terrain, 'baseline')]}
        for variant in manifest['config']['variants']:
            if variant == 'baseline':
                continue
            pairs = [(baseline[r['optimizer_seed']]['result']['cost'], r['result']['cost'])
                     for r in groups[(terrain, variant)] if r['result']['success']
                     and baseline[r['optimizer_seed']]['result']['success']]
            differences = np.array([a-b for a, b in pairs])
            pvalue = None
            if len(pairs) >= 2:
                pvalue = 1. if np.all(differences == 0) else float(wilcoxon(differences, alternative='two-sided',
                                                                         method='auto').pvalue)
            comparisons.append(dict(terrain_seed=terrain, baseline='baseline', variant=variant,
                paired_successes=len(pairs), wilcoxon_two_sided_p=pvalue,
                median_F_baseline_minus_variant=float(np.median(differences)) if len(pairs) else None,
                scope='Conditional on both runs succeeding; failure rates reported separately.'))
    valid = [r for r in comparisons if r['wilcoxon_two_sided_p'] is not None]
    for row, adjusted in zip(valid, holm([r['wilcoxon_two_sided_p'] for r in valid])):
        row['holm_p'] = adjusted
    write_json(output / 'comparisons.json', comparisons)
    render(output, groups, summaries, manifest)


def render(output, groups, summaries, manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(manifest['terrain_seeds']), figsize=(15, 4), squeeze=False)
    for ax, terrain in zip(axes[0], manifest['terrain_seeds']):
        for variant in manifest['config']['variants']:
            histories = np.array([[np.nan if v is None else v for v in r['result']['convergence_history']]
                                  for r in groups[(terrain, variant)]])
            # Only plot an iteration when all runs have become feasible; don't hide failures in a median.
            complete = np.isfinite(histories).all(axis=0)
            if complete.any():
                q25, median, q75 = np.percentile(histories[:, complete], [25, 50, 75], axis=0)
                xs = np.arange(histories.shape[1])[complete]
                ax.plot(xs, median, label=variant)
                ax.fill_between(xs, q25, q75, alpha=.15)
        ax.set_title(f'Terrain {terrain}')
        ax.set_xlabel('Iteration (0 = initialization)')
        ax.set_ylabel('Feasible objective F (median / IQR)')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'convergence.png', dpi=300)
    plt.close(fig)
    for terrain in manifest['terrain_seeds']:
        runs = [r for r in groups[(terrain, 'baseline')] if r['result']['success']]
        if not runs:
            continue
        # Representative is nearest median F, not the best run.
        median = np.median([r['result']['cost'] for r in runs])
        chosen = min(runs, key=lambda r: (abs(r['result']['cost']-median), r['optimizer_seed']))
        inst = manifest['instances'][str(terrain)]
        env = Terrain3DEnv.create_synthetic_terrain(seed=terrain, **manifest['config']['terrain'])
        result_data = dict(chosen['result'])
        result = PlanResult(**result_data)
        plot_3d_uav_result(env, result, tuple(inst['start']), tuple(inst['goal']),
                           save_path=output / f'path_{terrain}.png', show=False)
        write_json(output / f'representative_{terrain}.json', chosen)
    # Generated LaTeX table, consumed by the standalone TV5 chapter.
    lines = [r'\begin{tabular}{llrrrr}', r'\toprule',
             r'Terrain & Variant & Success & Median $F$ & IQR $F$ & Time (s) \\', r'\midrule']
    for row in summaries:
        fmt = lambda v: '--' if v is None else f'{v:.2f}'
        variant = row['variant'].replace('_', r'\_')
        lines.append(f"{row['terrain_seed']} & {variant} & {row['successes']}/{row['runs']} & "
                     f"{fmt(row['objective']['median'])} & {fmt(row['objective']['iqr'])} & "
                     f"{fmt(row['runtime_sec']['median'])} " + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (output / 'summary.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/spso_experiments.yaml'))
    parser.add_argument('--phase', choices=['tuning', 'test'], default='test')
    parser.add_argument('--output', required=True)
    parser.add_argument('--runs', type=int, help='Optional smoke subset; official test requires 30.')
    parser.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    if args.render_only:
        records = [json.loads(line) for line in (output / 'runs.jsonl').read_text().splitlines()]
        analyze(output, records, json.loads((output / 'manifest.json').read_text()))
    else:
        if (output / 'runs.jsonl').exists():
            parser.error('Output contains runs.jsonl; choose a new directory to avoid overwriting evidence.')
        if args.runs is not None and args.runs < 1:
            parser.error('--runs must be positive.')
        run(args)


if __name__ == '__main__':
    main()
