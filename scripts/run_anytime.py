"""Time to first solution and cost-time curves (report section "sec:m4-anytime").

Default: replay every test run stored in output/run_data.zip (same cropped grid,
query, seed and parameters), timestamp each new best solution and write a new
anytime.csv plus figure under outputs/anytime/. Planners are only observed
through subclasses, and every replayed cost is checked against the saved one.

--render-only: rebuild the table and figure from the committed
output/anytime/anytime.csv without timing anything.

This script was written after that CSV was recorded and reads and writes the
same columns. Timings from a new run depend on the machine.
"""
import argparse
import csv
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.env.grid_map import GridMap2D
from src.planners.aco import ACOPlanner, HybridAStarACOPlanner
from src.planners.astar import AStarPlanner
from src.planners.thetastar import ThetaStarPlanner

ALGORITHMS = ["A*", "Theta*", "ACO", "Hybrid"]
FAMILIES = [("room", "Room"), ("random", "Random")]
COLUMNS = ["instance_id", "map_family", "algorithm", "run_id", "seed", "success", "cost",
           "reference_astar_cost", "first_ms", "total_ms", "events", "match"]
DETERMINISTIC_REPEATS = 5  # A* and Theta*: keep the median-time run
TIME_POINTS = 60


def timed(cls):
    """Record (elapsed seconds, cost) after each improving ant; the RNG is untouched."""
    class Timed(cls):
        def _solve(self, start, goal, seed=None):
            self.events, self._t0 = [], time.perf_counter()
            return super()._solve(start, goal, seed=seed)

        def _construct_ant_path(self, *args):
            path, cost = super()._construct_ant_path(*args)
            if path and (not self.events or cost < self.events[-1][1]):
                self.events.append((time.perf_counter() - self._t0, cost))
            return path, cost
    return Timed


PLANNERS = {"A*": AStarPlanner, "Theta*": ThetaStarPlanner,
            "ACO": timed(ACOPlanner), "Hybrid": timed(HybridAStarACOPlanner)}


def replay(row, grid):
    algorithm, params = row["algorithm"], json.loads(row["params"])
    start, goal = tuple(json.loads(row["start"])), tuple(json.loads(row["goal"]))
    deterministic = algorithm in ("A*", "Theta*")
    runs = []
    for _ in range(DETERMINISTIC_REPEATS if deterministic else 1):
        planner = PLANNERS[algorithm](GridMap2D(grid), config=params)
        result = planner.plan(start, goal, seed=int(row["seed"]))
        if deterministic:
            events = [(result.runtime_sec, result.cost)] if result.success else []
        else:
            events = planner.events
        runs.append((result.runtime_sec, result, events))
    runs.sort(key=lambda x: x[0])
    return runs[len(runs) // 2]


def measure(data, out_csv):
    with zipfile.ZipFile(data) as archive:
        text = archive.read("benchmark_raw.csv").decode("utf-8")
        rows = [r for r in csv.DictReader(io.StringIO(text)) if r["split"] == "test"]
        grids = {i: np.load(io.BytesIO(archive.read(f"inputs/{i}.npy")))
                 for i in {r["instance_id"] for r in rows}}
    reference = {r["instance_id"]: float(r["cost"]) for r in rows if r["algorithm"] == "A*"}

    for row in rows[:8]:  # warm up imports and caches
        replay(row, grids[row["instance_id"]])

    records = []
    for index, row in enumerate(rows, 1):
        total, result, events = replay(row, grids[row["instance_id"]])
        saved = row["success"] == "True"
        match = saved == result.success and (
            not saved or math.isclose(float(row["cost"]), result.cost, rel_tol=1e-7, abs_tol=1e-7))
        events = [[round(s * 1000, 4), c] for s, c in events]
        records.append(dict(
            instance_id=row["instance_id"], map_family=row["map_family"],
            algorithm=row["algorithm"], run_id=row["run_id"], seed=row["seed"],
            success=result.success, cost=result.cost if result.success else "",
            reference_astar_cost=reference[row["instance_id"]],
            first_ms=events[0][0] if events else "", total_ms=round(total * 1000, 4),
            events=json.dumps(events), match=match))
        if index % 200 == 0:
            print(f"{index}/{len(rows)}", flush=True)

    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [dict(r, events=json.loads(r["events"])) for r in csv.DictReader(stream)]


def summarize(records):
    print("family algorithm solved first_median [Q1, Q3] total_median solved_by_100ms")
    for family, _ in FAMILIES:
        for algorithm in ALGORITHMS:
            runs = [r for r in records if r["map_family"] == family and r["algorithm"] == algorithm]
            first = [r["events"][0][0] for r in runs if r["events"]]
            q1, median, q3 = np.percentile(first, [25, 50, 75])
            total = np.median([float(r["total_ms"]) for r in runs])
            print(f"{family} {algorithm} {len(first)}/{len(runs)} {median:.2f} "
                  f"[{q1:.2f}, {q3:.2f}] {total:.2f} {sum(t <= 100 for t in first)}")
    mismatches = sum(str(r["match"]) != "True" for r in records)
    print(f"runs={len(records)} mismatches={mismatches}")


def plot(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    earliest = min(r["events"][0][0] for r in records if r["events"])
    latest = max(float(r["total_ms"]) for r in records)
    times = np.geomspace(earliest, latest, TIME_POINTS)
    times[-1] = latest

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey="row")
    for column, (family, title) in enumerate(FAMILIES):
        for algorithm, style in zip(ALGORITHMS, ["-", "--", "-", "-."]):
            runs = [r for r in records if r["map_family"] == family and r["algorithm"] == algorithm]
            share, gap = [], []
            for t in times:
                gaps = []
                for run in runs:
                    done = [cost for ms, cost in run["events"] if ms <= t]
                    if done:
                        reference = float(run["reference_astar_cost"])
                        gaps.append(100 * (done[-1] - reference) / reference)
                share.append(100 * len(gaps) / len(runs))
                gap.append(np.median(gaps) if gaps else np.nan)
            axes[0, column].plot(times, share, style, label=algorithm)
            axes[1, column].plot(times, gap, style, label=algorithm)
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel("Thời gian (ms)")
    axes[0, 0].set_ylabel("Lượt đã có lời giải (%)")
    axes[1, 0].set_ylabel("Median gap so với A* (%)")
    for axis in axes.flat:
        axis.set_xscale("log")
        axis.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "output" / "run_data.zip")
    parser.add_argument("--csv", type=Path, help="CSV to write, or to read with --render-only")
    parser.add_argument("--figure", type=Path, help="figure to write")
    parser.add_argument("--render-only", action="store_true",
                        help="rebuild the table and figure from a saved CSV without timing again")
    args = parser.parse_args()
    fresh = ROOT / "outputs" / "anytime"
    if args.render_only:
        source = args.csv or ROOT / "output" / "anytime" / "anytime.csv"
        figure = args.figure or ROOT / "report" / "images" / "anytime_cost_time.png"
    else:
        source = args.csv or fresh / "anytime.csv"
        figure = args.figure or fresh / "anytime_cost_time.png"
        source.parent.mkdir(parents=True, exist_ok=True)
        measure(args.data, source)
    records = load(source)
    summarize(records)
    plot(records, figure)
    print(f"figure: {figure}")


if __name__ == "__main__":
    main()
