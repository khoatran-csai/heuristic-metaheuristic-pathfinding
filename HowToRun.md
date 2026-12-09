## 1. Activate the existing environment
Requires the MovingAI maps and the team planners, including Member 3's ACO implementation. Run from the repository root in PowerShell. Use the existing .venv; create it with an installed Python only if it is missing.
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
## 2. Full run
Run each command after the previous one finishes.
```powershell
python scripts/run_scaling_ablation.py --config configs/exp_config.yaml --phase ablation
python scripts/run_benchmarks.py --config configs/exp_config.yaml --runs 30 --resume
python scripts/run_scaling_ablation.py --config configs/exp_config.yaml --phase scaling
python scripts/run_scaling_ablation.py --config configs/exp_config.yaml --phase profiling
```
Results are saved in `output/`:
- `figures/`: images for the report.
- `benchmark_summary.csv` and `wilcoxon_pvalues.csv`: benchmark tables.
- `run_data.zip`: raw data and intermediate files, restored automatically.
## 3. Resume a benchmark
Use unchanged inputs and settings.
```powershell
python scripts/run_benchmarks.py --config configs/exp_config.yaml --runs 30 --resume
```
## 4. Recreate figures
```powershell
python scripts/plot_results.py
```

## 5. Tests
```powershell
python -m pytest -q
```

## 6. Script files

| File | Purpose |
|---|---|
| `experiment_common.py` | Shared map discovery, planner execution, metrics, statistics, and CSV helpers. |
| `run_benchmarks.py` | Runs seeded benchmarks and produces summary tables and statistical comparisons. |
| `run_scaling_ablation.py` | Runs parameter ablation, scaling experiments, and runtime profiling. |
| `plot_results.py` | Creates figures from saved benchmark data. |
| `report_output.py` | Packs supporting files into `run_data.zip` and restores them for resume or plotting. |

