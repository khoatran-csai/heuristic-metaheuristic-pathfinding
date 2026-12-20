# Topic 4: Metaheuristics vs. Heuristic Search

Benchmarking framework for **CO5115 — Advanced Algorithms (HK261, HCMUT), Topic 4 — Group A\***, comparing deterministic graph search (`A*`, `Theta*`) against nature-inspired metaheuristics (`ACO`, `Hybrid A*-ACO`) on 2D MovingAI grids, with a 3D UAV trajectory planning extension (`SPSO-3D`) on Digital Elevation Models (DEM).

---

## 1. Environment Setup

### Option A — Conda (Recommended)
```bash
conda env create -f environment.yml
conda activate topic4_planning
```

### Option B — Python `venv`
```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If Matplotlib reports a read-only cache directory, set `MPLCONFIGDIR=/tmp/topic4-mpl`.

---

## 2. Benchmark Data Layout

All 2D benchmark maps used in the report are already bundled in this repository:

| Directory | Contents | Source |
| :--- | :--- | :--- |
| `data/movingai/sample/` | 32×32 `sample_room.map` + `.map.scen` | Bundled sample |
| `data/movingai/room/` | `8room_000`, `16room_000`, `32room_000`, `64room_000` (512×512 `.map` + `.map.scen`) | [movingai.com/benchmarks/grids](https://movingai.com/benchmarks/grids.html) |
| `data/movingai/random/` | `random512-{10,20,30,40}-0` (512×512 `.map` + `.map.scen`) | [movingai.com/benchmarks/grids](https://movingai.com/benchmarks/grids.html) |
| `data/dem_3d/` | Optional custom `.npy` DEM files (`Terrain3DEnv` also generates seeded synthetic DEMs) | [github.com/duongpm/SPSO](https://github.com/duongpm/SPSO) *(reference)* |

> **Coordinate convention:** MovingAI `.scen` files store `(col, row)` (`x, y`). `ScenarioEntry.start` and `ScenarioEntry.goal` convert these automatically to internal `(row, col)` indexing. Diagonal corner cutting is disabled by default (`allow_corner_cutting: false`).

---

## 3. Quickstart & Reproducibility

### 3.1. Run Full Unit Test Suite
```bash
pytest -v
```
Expected result on `main`: **45 passed, 0 skipped** (covering `GridMap2D`, `A*`, Bresenham LOS, `Theta*`, `ACO`, `Hybrid A*-ACO`, `Terrain3DEnv`, `SPSOUAV3DPlanner`, JSON export, and experiment statistics).

### 3.2. Run 2D Planners via CLI
```bash
# A* baseline (terminal metrics + ASCII preview)
python main.py --planner astar --scen data/movingai/sample/sample_room.map.scen --scen-idx 3 --ascii

# Any-angle Theta* with saved plot
python main.py --planner thetastar --scen data/movingai/sample/sample_room.map.scen --scen-idx 3 \
  --save-plot outputs/thetastar_sample.png

# ACO and Hybrid A*-ACO (deterministic with fixed --seed)
python main.py --planner aco --scen data/movingai/sample/sample_room.map.scen --scen-idx 0 --seed 42
python main.py --planner hybrid_aco --scen data/movingai/sample/sample_room.map.scen --scen-idx 0 --seed 42
```
Add `--visualize` for an interactive Matplotlib window, or `--allow-corner-cutting` to toggle diagonal corner cutting.

### 3.3. 2D Benchmark, Scaling, Profiling & Ablation (Member 4)
See [HowToRun.md](HowToRun.md) for full details and options. From the repository root:
```bash
python scripts/run_scaling_ablation.py --config configs/exp_config.yaml --phase ablation
python scripts/run_benchmarks.py --config configs/exp_config.yaml --runs 30 --resume
python scripts/run_scaling_ablation.py --config configs/exp_config.yaml --phase scaling
python scripts/run_scaling_ablation.py --config configs/exp_config.yaml --phase profiling
python scripts/plot_results.py
```
Pre-computed results and figures are stored in `output/` (`benchmark_summary.csv`, `wilcoxon_pvalues.csv`, `figures/`, and `run_data.zip`). Use a fresh `--out` directory if rerunning from scratch without `--resume`.

### 3.4. SPSO / UAV 3D Extension (Member 5)
The implementation and modeling differences from the reference paper are described in [docs/spso-model.md](docs/spso-model.md). It uses absolute altitude, bilinear DEM collision checks, and hard flight angle limits. A feasible result has finite `F`; an unsuccessful search exits with code `2`. This is a geometric path planner.

```bash
python main.py --planner spso_3d --terrain-seed 42 --seed 3 \
  --save-result outputs/spso/run.json --save-plot outputs/spso/path.png
pytest tests/test_terrain_3d.py tests/test_spso_uav3d.py -v
```

`--terrain-seed` fixes the problem instance; `--seed` controls only the optimizer. Use `--terrain-size`, `--dem data/dem_3d/example.npy`, `--start-3d X Y Z`, and `--goal-3d X Y Z` to change the terrain/query. A `.npy` DEM uses resolution `1` and has no threat cylinders unless supplied through the Python environment API. `h_min`, `h_max`, `uav_diameter`, and `danger_distance` come from the `spso_3d` configuration. JSON stores nonfinite values as `null`; always check `success`. 3D figures show the inflated collision radius `R+D` and the danger boundary `R+D+S`; infinite cylinders are truncated only for display.

#### Independent SPSO Experiment Pipeline
`configs/spso_experiments.yaml` fixes three test terrains (101–103), 30 optimizer seeds (0–29), and three variants (`baseline`, `uniform_init`, `low_inertia`). Each variant uses `20 particles × (60 iterations + initialization) = 1,220` objective evaluations per run. The separate tuning terrains are `901` and `902`. No configuration is selected using held-out test results.

```bash
python scripts/run_spso_experiments.py --phase tuning --output outputs/spso_tuning
python scripts/run_spso_experiments.py --phase test --output outputs/spso_test
# Regenerate tables/plots from saved runs without rerunning the optimizer:
python scripts/run_spso_experiments.py --output outputs/spso_test --render-only
```

Use a new output directory for a new study; existing raw runs are never overwritten. For exact package versions used for the TV5 experiment (Python 3.10), install `configs/requirements-spso-lock.txt` in a fresh virtual environment. Runtime includes `tracemalloc` overhead; reported memory is Python allocation peak, not process RSS.

The measured TV5 study is saved in [results/spso_3d](results/spso_3d/README.md). Audit it and build the standalone chapter with:
```bash
python scripts/validate_spso_results.py results/spso_3d/test
python scripts/validate_spso_results.py results/spso_3d/tuning
python scripts/build_spso_report.py
cd report/uav3d
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```
See [report/README.md](report/README.md) for LaTeX assets and [docs/spso-video-script.md](docs/spso-video-script.md) for the TV5 video outline.

---

## 4. Repository Structure

```text
.
├── configs/
│   ├── default_config.yaml         # Fixed seeds & default planner hyperparameters
│   ├── exp_config.yaml             # 2D benchmark, scaling, profiling & ablation config
│   ├── spso_experiments.yaml       # 3D SPSO tuning/test study config
│   └── requirements-spso-lock.txt  # Exact versions used in the TV5 experiment
├── data/
│   ├── movingai/{sample,room,random}/  # Bundled MovingAI .map and .map.scen files
│   └── dem_3d/                     # Optional custom 3D DEM files (.npy, .mat)
├── docs/                           # SPSO model spec & TV5 video outline
├── output/                         # 2D benchmark CSVs, 300 DPI figures & run_data.zip
├── results/spso_3d/                # Saved 3D SPSO tuning/test runs, manifests & plots
├── report/                         # LaTeX templates & standalone drafts (thetastar/, uav3d/)
├── scripts/
│   ├── experiment_common.py        # Shared 2D benchmark runner, metrics & stats helpers
│   ├── run_benchmarks.py           # 30-run MovingAI test benchmark
│   ├── run_scaling_ablation.py     # log-log scaling, cProfile & parameter ablation
│   ├── plot_results.py             # Regenerate 2D benchmark figures
│   ├── report_output.py            # Archive/restore supporting run_data.zip
│   ├── run_spso_experiments.py     # 3D SPSO tuning/test pipeline
│   ├── validate_spso_results.py    # Audit saved 3D runs, hashes & costs
│   └── build_spso_report.py        # Generate TV5 LaTeX tables from results
├── src/
│   ├── core/
│   │   ├── base_env.py             # Abstract BaseEnvironment
│   │   ├── base_planner.py         # Abstract BasePlanner (validation, runtime & peak memory)
│   │   └── types.py                # PlanResult dataclass & state aliases
│   ├── env/
│   │   ├── grid_map.py             # [Ready] 8-connected MovingAI parser & Octile heuristic
│   │   ├── line_of_sight.py        # [Ready] Bresenham LOS with strict corner check
│   │   └── terrain_3d.py           # [Ready] Bilinear DEM & cylinder threat checks
│   ├── planners/
│   │   ├── astar.py                # [Ready] 8-connected A* baseline
│   │   ├── thetastar.py            # [Ready] Any-angle Theta* (subclasses AStarPlanner)
│   │   ├── aco.py                  # [Ready] ACO (MMAS/ACS + backtracking) & Hybrid A*-ACO
│   │   ├── spso_uav3d.py           # [Ready] Constrained spherical PSO for 3D UAV
│   │   └── ga.py                   # [Optional] Unimplemented GA stub
│   └── utils/
│       ├── metrics.py              # [Ready] Length, gap, smoothness, clearance, validator
│       ├── stats.py                # [Ready] Summaries (median/IQR/CI), Wilcoxon & Holm
│       ├── result_io.py            # [Ready] Strict JSON result exporter
│       └── visualizer.py           # [Ready] ASCII, 2D Matplotlib & 3D DEM plotters
├── tests/                          # 45 pytest unit & validation tests (all passing)
├── HowToRun.md                     # Member 4 benchmark reproduction guide
└── main.py                         # Unified CLI entrypoint
```

### Planner Interface
Every planner inherits from `BasePlanner` (or `AStarPlanner` for `Theta*`) and implements `_solve(start, goal, seed=None) -> PlanResult`. Calling `planner.plan(start, goal, seed)` validates endpoints and populates `runtime_sec` (`time.perf_counter`) and `peak_memory_mb` (`tracemalloc`).

---

## 5. Team & Attribution

| Member | Role & Implemented Modules |
| :--- | :--- |
| **TV1 — Trần Minh Khoa** (2670311) | Core framework (`src/core/`), `grid_map.py`, `astar.py`, `main.py`, MovingAI data, problem formulation & `A*` proofs |
| **TV2 — Nguyễn Trung Nghĩa** (2670334) | `line_of_sight.py`, `thetastar.py`, LOS rational checks, `Theta*` tests & geometric counterexample |
| **TV3 — Đặng Đăng Khánh** (2670305) | `aco.py` (`ACOPlanner` & `HybridAStarACOPlanner`), seed/edge-case tests, ACO complexity & convergence/NFL |
| **TV4 — Trần Đăng Khoa** (2670312) | `metrics.py`, `stats.py`, `scripts/run_benchmarks.py`, `scripts/run_scaling_ablation.py`, `HowToRun.md` & `output/` |
| **TV5 — Nguyễn Võ Thái Triều** (2470577) | `terrain_3d.py`, `spso_uav3d.py`, `result_io.py`, 3D plotters, `results/spso_3d/`, `report/uav3d/` & clean reproducibility audit |

### External References & Originality Statement
All core planner implementations in `src/` are written from scratch in Python on the unified `BasePlanner` interface. Mathematical definitions and benchmarks reference:
- MovingAI 2D Pathfinding Benchmarks — Sturtevant, *IEEE TCIAIG* 2012 ([movingai.com](https://movingai.com/benchmarks/grids.html)).
- `A*` — Hart, Nilsson & Raphael, *IEEE Trans. SSC* 1968.
- `Theta*` — Nash, Daniel, Koenig & Felner, *AAAI* 2007; Daniel et al., *JAIR* 2010; Bresenham, *IBM Systems Journal* 1965.
- `ACO` / MMAS — Stützle & Dorigo, *IEEE TEC* 2002; Wolpert & Macready (No Free Lunch), *IEEE TEC* 1997.
- `SPSO` (UAV 3D) — Phung & Ha, *Applied Soft Computing* 107:107376, 2021; reference MATLAB repo [github.com/duongpm/SPSO](https://github.com/duongpm/SPSO) (commit `30bcef2`, reference only; modeling differences documented in [docs/spso-model.md](docs/spso-model.md)).

---

## 6. Git Workflow

1. Commit using your own Git identity on a feature branch (`feat/<name>`); never push directly to `main`.
2. Run `pytest -v` and verify all tests pass before opening a Pull Request.
3. Merge into `main` via PR review (`git merge --no-ff`).
