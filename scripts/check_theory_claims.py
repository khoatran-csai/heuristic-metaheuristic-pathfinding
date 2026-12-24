#!/usr/bin/env python3
"""Independent check of the A* and Theta* claims in Chapter 4 with this repository's planners.

The scripts behind that chapter (verify_tv1_theory.py, run_thetastar_report.py) are not in the
repository. This re-tests what can be checked without them: the 5x5 Theta* counterexample, and
on the eight MovingAI maps that A* matches the .scen lengths and Theta* is never longer than A*.
Queries: evenly spaced buckets and one seeded random scenario per bucket.
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.grid_map import GridMap2D
from src.planners.astar import AStarPlanner
from src.planners.thetastar import ThetaStarPlanner

MAPS = [f'room/{n}room_000' for n in (8, 16, 32, 64)]+[f'random/random512-{n}-0' for n in (10, 20, 30, 40)]


def counterexample():
    grid = np.array([[c == '@' for c in row] for row in ('...@.', '..@..', '.....', '....@', '.@...')])
    env, start, goal = GridMap2D(grid), (0, 1), (4, 2)
    result = ThetaStarPlanner(env).plan(start, goal)
    return dict(theta_path=result.path, theta_length=result.cost, straight_line=math.dist(start, goal),
                straight_line_is_visible=env.is_collision_free(start, goal),
                gap_pct=100*(result.cost/math.dist(start, goal)-1))


def check_map(job):
    name, per_map, seed = job
    path = ROOT/'data/movingai'/f'{name}.map'
    env = GridMap2D.from_movingai_file(path)
    entries = [e for e in env.load_movingai_scenarios(str(path)+'.scen') if e.optimal_length > 0]
    buckets = sorted({e.bucket for e in entries})
    rng, rows = np.random.default_rng(seed), []
    for index in np.linspace(0, len(buckets)-1, per_map).round().astype(int):
        group = [e for e in entries if e.bucket == buckets[index]]
        entry = group[rng.integers(len(group))]
        a, t = (cls(env, config=dict(record_visited=False))._solve(entry.start, entry.goal)  # plan() adds tracemalloc
                for cls in (AStarPlanner, ThetaStarPlanner))
        assert a.success and t.success
        # .scen files keep six significant digits, hence the tolerance used in Chapter 4.
        matches = abs(a.cost-entry.optimal_length) <= 5e-6*entry.optimal_length+1e-9
        rows.append((matches, 100*(t.cost/a.cost-1), a.expanded_nodes, t.expanded_nodes))
    matches, gap, expanded_a, expanded_t = np.array(rows).T
    return dict(map=name, scenarios=len(rows), astar_matches_reference=int(matches.sum()),
                theta_gap_mean_pct=float(gap.mean()), theta_gap_median_pct=float(np.median(gap)),
                theta_longer=int((gap > 1e-9).sum()), expanded_astar_mean=float(expanded_a.mean()),
                expanded_theta_mean=float(expanded_t.mean()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--per-map', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output')
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        maps = list(pool.map(check_map, [(name, args.per_map, args.seed) for name in MAPS]))
    report = dict(counterexample=counterexample(), seed=args.seed, maps=maps)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text+'\n')
