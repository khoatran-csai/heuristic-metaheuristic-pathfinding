"""Shared experiment infrastructure; planner implementations remain untouched."""
import csv
import os
import hashlib
import importlib
import inspect
import itertools
import json
import multiprocessing as mp
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "matplotlib"))
import numpy as np
import pandas as pd
import psutil
import yaml
from src.env.grid_map import GridMap2D
from src.utils.metrics import (compute_path_length, compute_path_smoothness,
    compute_min_clearance, compute_optimality_gap, validate_path)
from src.utils.stats import summarize, format_mean_ci, format_median_iqr, run_wilcoxon_test, holm_correction
from report_output import restore_output, compact_output

SPECS = {
    "A*": ("astar", "AStarPlanner"),
    "Theta*": ("thetastar", "ThetaStarPlanner"),
    "ACO": ("aco", "ACOPlanner"),
    "Hybrid": ("aco", "HybridAStarACOPlanner"),
}
METRICS = ["cost", "optimality_gap_pct", "runtime_ms", "peak_memory_mb",
           "expanded_nodes_or_function_evals", "smoothness", "min_clearance"]


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def planner_class(algorithm):
    module, name = SPECS[algorithm]
    return getattr(importlib.import_module("src.planners."+module), name)


def available():
    names, notes = [], []
    for name in SPECS:
        try:
            cls = planner_class(name)
            # Inspect executable source rather than TODO comments.
            import ast
            tree = ast.parse(inspect.getsource(cls))
            if any(isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call)
                   and isinstance(n.exc.func, ast.Name) and n.exc.func.id == "NotImplementedError"
                   for n in ast.walk(tree)):
                raise ImportError("implementation still contains NotImplementedError")
            names.append(name)
            if name == "Hybrid" and "return super()._compute_heuristic_visibility(goal)" in inspect.getsource(cls):
                notes.append("Hybrid uses exactly the same Euclidean visibility as ACO; no implemented A*-guided ablation switch.")
        except (ImportError, AttributeError) as exc:
            notes.append(f"Skipping {name}: {exc}")
    for note in notes:
        warnings.warn(note)
    return names, notes


def _worker(conn):
    conn.send("ready")
    while True:
        job = conn.recv()
        if job is None:
            break
        try:
            env = GridMap2D(np.load(job["grid_file"]))
            planner = planner_class(job["algorithm"])(env, config=job["params"])
            start, goal = tuple(job["start"]), tuple(job["goal"])
            if job.get("profile"):
                import cProfile
                import pstats
                profiler = cProfile.Profile()
                profiler.enable()
            result = planner.plan(start, goal, seed=job["seed"])
            profile = []
            if job.get("profile"):
                profiler.disable()
                items = list(pstats.Stats(profiler).stats.items())
                for order, index in [("cumulative", 3), ("total", 2)]:
                    for (filename, line, function), values in sorted(items, key=lambda x: x[1][index], reverse=True)[:5]:
                        profile.append(dict(order=order, function=f"{Path(filename).name}:{line}:{function}",
                                            calls=values[1], total_sec=values[2], cumulative_sec=values[3]))
            valid = bool(result.success and result.path and tuple(result.path[0]) == start
                         and tuple(result.path[-1]) == goal
                         and validate_path(env, result.path, any_angle=job["algorithm"] == "Theta*"))
            length = compute_path_length(result.path) if valid else float("nan")
            valid = valid and np.isclose(length, result.cost, rtol=1e-7, atol=1e-7)
            conn.send(dict(success=bool(valid), cost=length if valid else float("nan"),
                runtime_ms=result.runtime_sec*1000, peak_memory_mb=result.peak_memory_mb,
                expanded_nodes_or_function_evals=result.function_evals or result.expanded_nodes,
                smoothness=compute_path_smoothness(result.path) if valid else float("nan"),
                min_clearance=compute_min_clearance(env, result.path) if valid else float("nan"),
                path=json.dumps(result.path), convergence_history=json.dumps(result.convergence_history),
                error="" if valid else "No valid endpoint-reaching path or inconsistent cost",
                profile=profile))
        except Exception as exc:
            conn.send(dict(success=False, error=f"{type(exc).__name__}: {exc}"))


class Runner:
    """Persistent isolated process; kill and recreate it on timeout."""
    def __init__(self, timeout, startup_timeout=60):
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.process = None

    def close(self):
        if self.process is not None:
            process = self.process
            self.process = None
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join()
            self.conn.close()

    def run(self, instance, algorithm, params, seed, profile=False):
        try:
            if self.process is not None and not self.process.is_alive():
                self.close()
            if self.process is None:
                parent, child = mp.get_context("spawn").Pipe()
                self.conn = parent
                self.process = mp.get_context("spawn").Process(target=_worker, args=(child,), daemon=True)
                try:
                    self.process.start()
                finally:
                    child.close()
                if not parent.poll(self.startup_timeout):
                    self.close()
                    return dict(success=False, error="Worker startup timeout")
                parent.recv()
            self.conn.send(dict(instance, algorithm=algorithm, params=params, seed=seed, profile=profile))
            if not self.conn.poll(self.timeout):
                self.close()
                return dict(success=False, runtime_ms=self.timeout*1000, error="Timeout (censored runtime)")
            return self.conn.recv()
        except (EOFError, OSError) as exc:
            self.close()
            return dict(success=False, error=f"Worker exited: {exc}")


def grid_digest(grid):
    """Fingerprint the actual planner grid, including dimensions."""
    grid = np.asarray(grid, dtype=bool)
    return hashlib.sha256(str(grid.shape).encode() + grid.tobytes()).hexdigest()


def write_map(grid, path, verify_existing=False):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and verify_existing:
        if grid_digest(np.load(path)) != grid_digest(grid):
            raise ValueError(f"Input grid changed: {path}; use a new output directory.")
        return str(path)
    np.save(path, grid)
    return str(path)


def portable(items):
    """Scenario identity without machine paths; write_map already checks grid contents."""
    return [dict({k:v for k,v in x.items() if k not in ("grid_file","grid_sha256")},
                 source_map=x["source_map"].replace("\\","/")) for x in items]


def discover(config, out, quick=False, verify_existing=False):
    """Index parity defines the split before sampling; crop without rescaling."""
    out = Path(out)
    candidates = []
    cap = config["max_map_size"]
    issues = []
    margin = config.get("crop_margin", 4)
    for family in config["families"]:
        family_path = ROOT/config["data_root"]/family
        configured = config.get("maps", {}).get(family)
        paths = [family_path/name for name in configured] if configured else sorted(family_path.rglob("*.map"))
        for map_path in paths:
            if not map_path.exists():
                issues.append(f"Missing map: {map_path}")
                continue
            scen = Path(str(map_path)+".scen")
            if not scen.exists():
                issues.append(f"Missing scenario: {scen}")
                continue
            env = GridMap2D.from_movingai_file(map_path)
            for idx, entry in enumerate(env.load_movingai_scenarios(scen)):
                if entry.optimal_length > config["max_reference_length"]:
                    continue
                a, b = entry.start, entry.goal
                if max(abs(a[d]-b[d]) for d in (0,1)) >= cap:
                    continue
                if not env.is_valid(a) or not env.is_valid(b) or a == b:
                    continue
                offset = [min(max(min(a[d], b[d])-margin, max(a[d], b[d])-cap+1, 0), max(0, env.grid.shape[d]-cap)) for d in (0,1)]
                crop = env.grid[offset[0]:offset[0]+cap, offset[1]:offset[1]+cap]
                from scipy.ndimage import label
                components, _ = label(~crop)
                local_a = tuple(a[d]-offset[d] for d in (0,1))
                local_b = tuple(b[d]-offset[d] for d in (0,1))
                if components[local_a] != components[local_b]:
                    continue
                candidates.append(dict(map_family=family, map_name=map_path.name, scen_idx=idx,
                    source_map=str(map_path.relative_to(ROOT)) if map_path.is_relative_to(ROOT) else str(map_path), offset=offset,
                    start=[a[d]-offset[d] for d in (0,1)], goal=[b[d]-offset[d] for d in (0,1)],
                    movingai_reference=entry.optimal_length, split="tune" if idx % 2 == 0 else "test",
                    _grid=crop))
    chosen = []
    for family in config["families"]:
        for split in ("tune", "test"):
            pool = [x for x in candidates if x["map_family"] == family and x["split"] == split]
            count = (config["tuning_instances_per_family"] if split == "tune" else
                     config["quick"]["instances_per_family"] if quick else config["instances_per_family"])
            pool.sort(key=lambda x: (x["movingai_reference"], x["map_name"], x["scen_idx"]))
            if not pool:
                issues.append(f"No eligible MovingAI pairs for {family}; using labelled synthetic fallback.")
                for i in range(count):
                    grid = np.random.default_rng(config["seed"]+i+(0 if split == "tune" else 10000)).random((32,32)) < .2
                    grid[1,:] = False
                    grid[:,30] = False
                    pool.append(dict(map_family=family, map_name="SYNTHETIC_fallback", scen_idx=i,
                        source_map="synthetic", offset=[0,0], start=[1,1], goal=[30,30],
                        movingai_reference=None, split=split, _grid=grid))
            for i in np.unique(np.linspace(0, len(pool)-1, min(count,len(pool)), dtype=int)):
                item = dict(pool[i])
                identity = f'{family}_{item["map_name"]}_{item["scen_idx"]}_{split}'
                item["instance_id"] = identity
                grid = item.pop("_grid")
                item["grid_sha256"] = grid_digest(grid)
                item["grid_file"] = write_map(grid, out/"inputs"/(identity+".npy"), verify_existing)
                chosen.append(item)
    split_path = out/"scenario_split.json"
    if verify_existing and split_path.exists():
        previous = json.loads(split_path.read_text())
        if portable(previous) != portable(chosen):
            raise ValueError("Selected scenarios changed; use a new output directory.")
    split_path.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    for issue in issues:
        warnings.warn(issue)
    (out/"data_discovery.json").write_text(json.dumps(dict(issues=issues),indent=2),encoding="utf-8")
    return chosen


def metadata(config, out, names, notes):
    import scipy
    import matplotlib
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    info = dict(OS=platform.platform(), CPU=cpu, cores=psutil.cpu_count(), RAM_GB=psutil.virtual_memory().total/1024**3,
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
        matplotlib=matplotlib.__version__, git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        timestamp=datetime.now(timezone.utc).isoformat(), seeds=list(range(config["seed"],config["seed"]+config["runs"])),
        config=config, available_planners=names, notes=notes,
        data_discovery=json.loads((Path(out)/"data_discovery.json").read_text()) if (Path(out)/"data_discovery.json").exists() else {},
        measurement="Planner runtime includes tracemalloc; excludes worker startup, map loading and posthoc metrics. Memory is Python allocation peak, not RSS.")
    (Path(out)/"environment_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def append_row(path, row):
    path = Path(path)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def run_row(runner, instance, algorithm, params, seed, run_id, reference, result=None):
    if result is None:
        result = runner.run(instance, algorithm, params, seed)
    row = {k:instance[k] for k in ("instance_id","map_family","map_name","scen_idx","start","goal","split")}
    row.update(algorithm=algorithm, run_id=run_id, seed=seed, params=json.dumps(params,sort_keys=True),
               success=False, **dict.fromkeys(METRICS, float("nan")), path="[]", convergence_history="[]", error="")
    result.pop("profile", None)
    row.update(result)
    row["optimality_gap_pct"] = compute_optimality_gap(row["cost"],reference) if row["success"] else float("nan")
    return row


def params_for(config, name):
    return dict(config.get("aco", {})) if name not in ("A*","Theta*") else {"record_visited":False}


def summarize_csv(out):
    out = Path(out)
    raw = pd.read_csv(out/"benchmark_raw.csv")
    summaries = []
    for (family, algorithm), group in raw.groupby(["map_family","algorithm"]):
        row = dict(map_family=family, algorithm=algorithm, runs=len(group),
                   success_rate_pct=100*group.success.mean())
        for metric in METRICS:
            # Runtime, memory and work include failed runs; geometry only successes.
            sample = group[metric]
            s = summarize(sample)
            row.update({metric+"_"+k:v for k,v in s.items()})
            row[metric+"_median_iqr"] = format_median_iqr(s)
            row[metric+"_mean_ci"] = format_mean_ci(s)
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(out/"benchmark_summary.csv",index=False)
    tests = []
    # Each pair is an instance median; never duplicate deterministic baselines 30 times.
    for family, group in raw.groupby("map_family"):
        for metric in ("cost","runtime_ms"):
            completed = group.error.fillna("").eq("") | group.error.fillna("").str.startswith("No valid endpoint")
            source = group[group.success] if metric == "cost" else group[completed & group.runtime_ms.notna()]
            medians = source.pivot_table(index="instance_id",columns="algorithm",values=metric,aggfunc="median")
            for a,b in itertools.combinations(medians.columns,2):
                paired = medians[[a,b]].dropna()
                tests.append(dict(map_family=family, metric=metric, algorithm_a=a,algorithm_b=b,
                    pairing="matched per-instance medians; successful cost / all completed uncensored runtimes",
                    **run_wilcoxon_test(paired[a],paired[b])))
    columns = ["map_family","metric","algorithm_a","algorithm_b","pairing","statistic","p_value","test","n","note"]
    tests = pd.DataFrame(tests,columns=columns)
    tests["p_holm"] = holm_correction(tests.p_value)
    tests.to_csv(out/"wilcoxon_pvalues.csv",index=False)
    return raw



def same_run_config(previous, current):
    """Ignore the unused optional GA block from older Member 4 run configs."""
    return ({k: v for k, v in previous.items() if k != "ga"} ==
            {k: v for k, v in current.items() if k != "ga"})


def guard_dataset(out, label, config, quick):
    """Reject automatic ablation/scaling resume with different settings."""
    path = Path(out)/(label+"_manifest.json")
    settings = dict(config=config, quick_mode=quick)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("quick_mode") != quick or not same_run_config(previous["config"], config):
            raise ValueError(f"{label} configuration mismatch; choose a fresh output directory.")
    path.write_text(json.dumps(settings,indent=2),encoding="utf-8")
