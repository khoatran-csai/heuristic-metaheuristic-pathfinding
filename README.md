# Topic 4: Metaheuristics vs. Heuristic Search

Benchmarking framework for **Advanced Algorithms — Topic 4**, comparing deterministic graph search (`A*`, `Theta*`) against nature-inspired metaheuristics (`ACO`, `Hybrid A*-ACO`, `GA`) on 2D MovingAI grids, with a 3D UAV extension (`SPSO`) on Digital Elevation Models (DEM).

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
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Benchmark Data Layout

A sample 32×32 room map and scenario file are pre-bundled in `data/movingai/sample/`. Place downloaded benchmark files in the directories below:

| Directory | Contents | Source |
| :--- | :--- | :--- |
| `data/movingai/room/` | MovingAI room maps (`.map`, `.map.scen`) | [movingai.com/benchmarks/grids](https://movingai.com/benchmarks/grids.html) |
| `data/movingai/random/` | MovingAI random / city / game maps | [movingai.com/benchmarks/grids](https://movingai.com/benchmarks/grids.html) |
| `data/dem_3d/` | 3D terrain DEM files (`.npy`, `.mat`) | [github.com/duongpm/SPSO](https://github.com/duongpm/SPSO) |

> **Coordinate convention:** MovingAI `.scen` files store `(col, row)` (`x, y`). `ScenarioEntry.start` and `ScenarioEntry.goal` convert these automatically to internal `(row, col)` indexing. Diagonal corner cutting is disabled by default (`allow_corner_cutting: false`).

---

## 3. Quickstart

### Run `A*` Baseline (Terminal + Visualization)
```bash
# Terminal metrics + ASCII grid preview
python main.py --planner astar --ascii

# Terminal metrics + interactive matplotlib window
python main.py --planner astar --visualize

# Run a MovingAI scenario entry and save plot headlessly
python main.py --planner astar --scen data/movingai/sample/sample_room.map.scen --scen-idx 3 --ascii --save-plot outputs/astar_sample.png
```

### Run Unit Tests
```bash
pytest tests/test_core.py -v
```

### SPSO / UAV 3D (Member 5)

The implementation and modeling differences from the reference paper are described
in [docs/spso-model.md](docs/spso-model.md). It uses absolute altitude, bilinear DEM
collision checks and hard flight angle limits. A feasible result has finite `F`;
an unsuccessful search exits with code 2. This is a geometric path planner.

```bash
python main.py --planner spso_3d --terrain-seed 42 --seed 3 \
  --save-result outputs/spso/run.json --save-plot outputs/spso/path.png
pytest tests/test_terrain_3d.py tests/test_spso_uav3d.py -v
```

`--terrain-seed` fixes the problem instance; `--seed` controls only the optimizer.
Use `--terrain-size`, `--dem data/dem_3d/example.npy`, `--start-3d X Y Z` and
`--goal-3d X Y Z` to change the terrain/query. A `.npy` DEM uses resolution 1 and
has no threat cylinders unless supplied through the Python environment API.
`h_min`, `h_max`, `uav_diameter` and `danger_distance` come from the `spso_3d`
configuration. JSON stores nonfinite values as `null`; always check `success`.
3D figures show the inflated collision radius `R+D` and the danger boundary
`R+D+S`; infinite cylinders are truncated only for display.

Use a virtual environment as above to avoid mixing system and user Matplotlib
installations. In a restricted environment, set `MPLCONFIGDIR=/tmp/topic4-mpl`
to keep the Matplotlib cache writable.

#### Independent SPSO experiment pipeline

`configs/spso_experiments.yaml` fixes three test terrains, 30 optimizer seeds and
three variants: baseline, uniform initialization ablation and lower inertia.
Each variant uses 20 particles × (60 iterations + initialization) = 1,220
objective evaluations per run. The separate tuning terrains are 901 and 902.
No configuration is selected using held-out test results.

```bash
python scripts/run_spso_experiments.py --phase tuning --output outputs/spso_tuning
python scripts/run_spso_experiments.py --phase test --output outputs/spso_test
# Regenerate tables/plots from saved runs without rerunning the optimizer:
python scripts/run_spso_experiments.py --output outputs/spso_test --render-only
```

Use a new output directory for a new study; existing raw runs are never overwritten.
`--runs 1` is a smoke check, not a 30-run evaluation. The pipeline saves a manifest,
DEMs, every run (including failures), objective components, paths, convergence,
CSV/JSON/LaTeX summaries and figures at 300 DPI. `comparisons.json` contains
two-sided paired Wilcoxon tests with Holm adjustment across available comparisons;
these tests use only seeds where both variants succeed, alongside separate success
rates. The convergence median/IQR is plotted only after all 30 runs of that variant
have feasible incumbents. Representative paths are selected nearest median F.

For the exact package versions used for the TV5 experiment (Python 3.10), install
`configs/requirements-spso-lock.txt` in a fresh virtual environment. Runtime includes
`tracemalloc` overhead; reported memory is Python allocation peak, not process RSS.
These experiments do not establish a comparison with A*/ACO or reproduce the
paper's real DEM benchmark.

The measured TV5 study is saved in [results/spso_3d](results/spso_3d/README.md).
Audit it and build the standalone chapter with:

```bash
python scripts/validate_spso_results.py results/spso_3d/test
python scripts/validate_spso_results.py results/spso_3d/tuning
python scripts/build_spso_report.py
cd report/uav3d
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

See [report/README.md](report/README.md) for integration into the group report and
[docs/spso-video-script.md](docs/spso-video-script.md) for the five-minute outline.

---

## 4. Architecture Overview

```text
src_code/
├── configs/default_config.yaml   # Seeds & algorithm hyperparameters
├── data/                         # MovingAI (.map, .scen) & 3D DEM maps
├── main.py                       # Unified CLI entrypoint
├── src/
│   ├── core/
│   │   ├── base_env.py           # Abstract BaseEnvironment (is_valid, is_collision_free, distance)
│   │   ├── base_planner.py       # Abstract BasePlanner (validates endpoints, profiles time & peak RAM)
│   │   └── types.py              # PlanResult dataclass & state aliases
│   ├── env/
│   │   ├── grid_map.py           # [Ready] 8-connected MovingAI parser & Octile heuristic
│   │   ├── line_of_sight.py      # [Ready] Bresenham visibility check
│   │   └── terrain_3d.py         # [Ready] Bilinear DEM & cylinder segment checks
│   ├── planners/
│   │   ├── astar.py              # [Ready] 8-connected A* baseline
│   │   ├── thetastar.py          # [Ready] Any-angle Theta* (subclasses AStarPlanner)
│   │   ├── aco.py                # [TODO]  ACO & Hybrid A*-ACO
│   │   ├── ga.py                 # [TODO]  Genetic Algorithm (2D grid)
│   │   └── spso_uav3d.py         # [Ready] Constrained spherical PSO for 3D UAV
│   └── utils/
│       ├── metrics.py            # Path length, optimality gap, [TODO] smoothness & clearance
│       ├── stats.py              # Summary statistics (median/IQR/CI), [TODO] Wilcoxon test
│       └── visualizer.py         # Terminal ASCII, 2D matplotlib, and 3D DEM plotters
└── tests/test_core.py            # Unit tests for core contracts, A*, LOS and Theta*
```

### Implementing a New Planner
Every planner inherits from `BasePlanner` (or `AStarPlanner` for `Theta*`) and implements `_solve(start, goal, seed=None) -> PlanResult`. Calling `planner.plan(start, goal, seed)` automatically validates `start`/`goal` and populates `runtime_sec` and `peak_memory_mb`.

---

## 5. Implementation Checklist (`TODO` Targets)

| Module | Owner | Task |
| :--- | :--- | :--- |
| `src/env/grid_map.py`, `src/planners/astar.py` | Member 1 | Core infra & `A*` baseline *(Implemented)* |
| `src/env/line_of_sight.py`, `src/planners/thetastar.py` | Member 2 | Bresenham LOS & `Theta*` Path 2 relaxation *(Implemented)* |
| `src/planners/aco.py` | Member 3 | `ACOPlanner` (MMAS/ACS) & `HybridAStarACOPlanner` |
| `src/planners/ga.py` | Member 3 / 4 | Optional `GAPlanner` baseline on 2D grids |
| `src/utils/metrics.py`, `src/utils/stats.py` | Member 4 | Path smoothness, clearance & Wilcoxon/Mann-Whitney tests |
| `src/env/terrain_3d.py`, `src/planners/spso_uav3d.py` | Member 5 | 3D DEM segment checks & Spherical PSO (`SPSO-3D`) |

---

## 6. Git Workflow (Team Collaboration)

> Each member **must commit using their own Git account** (commit history is verified against the contribution table). Never push directly to `main`.

### 1. Clone & Configure Identity
```bash
git clone https://github.com/khoatran-csai/heuristic-metaheuristic-pathfinding.git
cd heuristic-metaheuristic-pathfinding
git config user.name "Your Name"
git config user.email "your_email@example.com"
```

### 2. Create a Feature Branch
```bash
git checkout main
git pull origin main
git checkout -b feat/thetastar   # e.g., feat/aco, feat/spso-3d, feat/metrics
```

### 3. Develop, Test & Commit
```bash
pytest tests/test_core.py -v
git status
git add <modified_files>
git commit -m "feat(thetastar): implement Bresenham line-of-sight and Path 2"
git push -u origin feat/thetastar
```

### 4. Merge into `main`
- **Recommended (GitHub / GitLab):** Open a Pull Request from `feat/<name>` → `main`, review, and merge.
- **Local merge (if merging manually):**
  ```bash
  git checkout main
  git pull origin main
  git merge --no-ff feat/thetastar
  git push origin main
  ```
