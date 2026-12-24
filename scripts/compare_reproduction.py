#!/usr/bin/env python3
"""Compare fresh runs with the results saved in this repository, run by run.

Paths and costs of seeded planners are expected to match; runtimes are not.
"""
import argparse
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.result_io import json_safe


def spso_frame(folder):
    rows = [json.loads(line) for line in (Path(folder)/'runs.jsonl').read_text().splitlines()]
    return pd.DataFrame([dict(terrain=str(r['terrain_seed']), algorithm=r['variant'], seed=r['optimizer_seed'],
                              success=r['result']['success'], cost=r['result']['cost'],
                              path=r['result']['path'], runtime_ms=1000*r['result']['runtime_sec'])
                         for r in rows]), ['terrain', 'algorithm', 'seed']


def grid_frame(folder, name):
    """Read a 2D result that report_output.py may have moved into run_data.zip."""
    folder = Path(folder)
    if (folder/name).exists():
        frame = pd.read_csv(folder/name)
    else:
        with zipfile.ZipFile(folder/'run_data.zip') as bundle:
            frame = pd.read_csv(io.BytesIO(bundle.read(name)))
    frame['path'] = frame['path'].map(json.loads)
    return frame, ['instance_id', 'algorithm', 'seed'] + [k for k in ('alpha', 'beta', 'rho') if k in frame]


def same_path(a, b, tolerance):
    return len(a) == len(b) and (not a or bool(np.allclose(a, b, rtol=0, atol=tolerance)))


def compare(saved, fresh, keys, tolerance=1e-6):
    """Match runs by key; report agreement and per-algorithm runtime medians."""
    merged = saved.merge(fresh, on=keys, suffixes=('_saved', '_fresh'), validate='one_to_one')
    both = merged[merged.success_saved & merged.success_fresh]
    gap = ((both.cost_fresh-both.cost_saved).abs()/both.cost_saved.abs()).astype(float)
    paths = [same_path(a, b, tolerance) for a, b in zip(merged.path_saved, merged.path_fresh)]
    runtime = {name: dict(saved=float(g.runtime_ms_saved.median()), fresh=float(g.runtime_ms_fresh.median()))
               for name, g in merged.groupby('algorithm')}
    return dict(saved_runs=len(saved), fresh_runs=len(fresh), matched_runs=len(merged),
                same_success=int((merged.success_saved == merged.success_fresh).sum()),
                same_path=int(sum(paths)), both_successful=len(both),
                max_relative_cost_difference=float(gap.max()) if len(gap) else math.nan,
                runtime_ms_median=runtime)


def is_reproduced(row, tolerance=1e-9):
    return bool(row['saved_runs'] == row['fresh_runs'] == row['matched_runs'] == row['same_success'] == row['same_path']
                and not row['max_relative_cost_difference'] > tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spso', nargs=2, action='append', default=[], metavar=('SAVED', 'FRESH'))
    parser.add_argument('--grid', nargs=2, action='append', default=[], metavar=('SAVED', 'FRESH'),
                        help='Output folders of the 2D pipeline.')
    parser.add_argument('--output', help='Optional JSON report.')
    args = parser.parse_args()
    report = {}
    for saved, fresh in args.spso:
        (a, keys), (b, _) = spso_frame(saved), spso_frame(fresh)
        report[f'spso/{Path(saved).name}'] = compare(a, b, keys)
    for saved, fresh in args.grid:
        for name in ('benchmark_raw.csv', 'ablation_results.csv'):
            (a, keys), (b, _) = grid_frame(saved, name), grid_frame(fresh, name)
            report[f'2d/{name.split("_")[0]}'] = compare(a, b, keys)
    for name, row in report.items():
        row['reproduced'] = is_reproduced(row)
        print(f"{name}: {row['same_path']}/{row['saved_runs']} identical paths, "
              f"{row['same_success']}/{row['saved_runs']} identical success flags, "
              f"max relative cost difference {row['max_relative_cost_difference']:.2e}"
              f" -> {'REPRODUCED' if row['reproduced'] else 'DIFFERENT'}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(json_safe(report), indent=2, allow_nan=False)+'\n')
    raise SystemExit(0 if report and all(r['reproduced'] for r in report.values()) else 1)


if __name__ == '__main__':
    main()
