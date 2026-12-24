#!/usr/bin/env python3
"""Rerun the README of this project from scratch and record the outcome.

Fresh results go to --work (never over the saved ones), are compared run by run with the
results in this repository, and are summarised in --record together with the environment.
Steps that do not affect reported runtimes run in parallel; 2D measurements run alone.
"""
import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_output import restore_output
from scripts.run_spso_experiments import cpu_name

PACKAGES = ['numpy', 'scipy', 'matplotlib', 'pyyaml', 'pytest', 'pandas', 'psutil', 'pillow']
SCENARIO = 'data/movingai/sample/sample_room.map.scen'


def output_of(*command):
    try:
        return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    import psutil
    system = platform.platform()
    if sys.platform == 'darwin':
        system = f'macOS {platform.mac_ver()[0]} ({platform.machine()})'
    latex = output_of('pdflatex', '--version')
    return dict(recorded_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                os=system, kernel=f'{platform.system()} {platform.release()}', cpu=cpu_name(),
                physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(),
                ram_gib=round(psutil.virtual_memory().total/1024**3, 1),
                python=platform.python_version(), python_build=platform.python_compiler(),
                packages={name: importlib.metadata.version(name) for name in PACKAGES},
                latex=latex.splitlines()[0] if latex else None,
                git_revision=output_of('git', 'rev-parse', 'HEAD'),
                git_clean=output_of('git', 'status', '--porcelain', '--untracked-files=no') == '',
                gpu='not used')


def steps(work, workers):
    py = sys.executable
    cli = [py, 'main.py', '--planner']
    study = [py, 'scripts/run_spso_experiments.py', '--workers', str(workers)]
    scaling = [py, 'scripts/run_scaling_ablation.py', '--config', 'configs/exp_config.yaml',
               '--out', f'{work}/grid', '--phase']
    independent = {
        'pytest': [py, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
        'cli_astar': cli+['astar', '--scen', SCENARIO, '--scen-idx', '3', '--ascii'],
        'cli_thetastar': cli+['thetastar', '--scen', SCENARIO, '--scen-idx', '3',
                              '--save-plot', f'{work}/thetastar_sample.png'],
        'cli_aco': cli+['aco', '--scen', SCENARIO, '--scen-idx', '0', '--seed', '42'],
        'cli_hybrid_aco': cli+['hybrid_aco', '--scen', SCENARIO, '--scen-idx', '0', '--seed', '42'],
        'cli_spso': cli+['spso_3d', '--terrain-seed', '42', '--seed', '3', '--save-result', f'{work}/uav.json',
                         '--save-plot', f'{work}/uav.png'],
        **{f'validate_spso_{name}': [py, 'scripts/validate_spso_results.py', f'results/spso_3d/{name}']
           for name in ('test', 'tuning', 'encoding', 'paper')},
        'spso_test': study+['--phase', 'test', '--output', f'{work}/spso/test'],
        'spso_tuning': study+['--phase', 'tuning', '--output', f'{work}/spso/tuning'],
        'spso_encoding': study+['--config', 'configs/spso_encoding.yaml', '--output', f'{work}/spso/encoding'],
        'theory_claims': [py, 'scripts/check_theory_claims.py', '--output', f'{work}/theory_check.json'],
        'grid_ablation': scaling+['ablation'],
    }
    measured = {
        'grid_benchmark': [py, 'scripts/run_benchmarks.py', '--config', 'configs/exp_config.yaml',
                           '--runs', '30', '--resume', '--out', f'{work}/grid'],
        'grid_scaling': scaling+['scaling'],
        'grid_profiling': scaling+['profiling'],
        'grid_figures': [py, 'scripts/plot_results.py', '--out', f'{work}/grid'],
        # The saved 2D results must also be resumable; use a copy because this rewrites the folder.
        'grid_resume_saved': [py, 'scripts/run_benchmarks.py', '--config', 'configs/exp_config.yaml',
                              '--runs', '30', '--resume', '--out', f'{work}/grid_saved_copy'],
        'compare': [py, 'scripts/compare_reproduction.py', '--grid', 'output', f'{work}/grid',
                    *(arg for name in ('test', 'tuning', 'encoding')
                      for arg in ('--spso', f'results/spso_3d/{name}', f'{work}/spso/{name}')),
                    '--output', f'{work}/comparison.json'],
    }
    return independent, measured


def pin_parameters(grid, saved_zip):
    """Benchmark with the saved ACO parameters and report what the fresh ablation chose.

    run_scaling_ablation.py breaks ties by median runtime, so equal-quality settings can
    swap between runs; comparing paths is only meaningful with the same parameters.
    """
    with zipfile.ZipFile(saved_zip) as bundle:
        saved = bundle.read('chosen_parameters.json').decode()
    restore_output(grid)  # The ablation step archives its files.
    chosen = grid/'chosen_parameters.json'
    fresh = json.loads(chosen.read_text())['parameters']
    runs = pd.read_csv(grid/'ablation_results.csv')
    ranked = runs[runs.algorithm == 'ACO'].groupby(['alpha', 'beta', 'rho']).agg(
        success=('success', 'mean'), cost=('cost', 'median')).round(9)
    best = ranked[ranked.success == ranked.success.max()]
    chosen.write_text(saved)
    return dict(saved=json.loads(saved)['parameters'], fresh=fresh, settings=len(ranked),
                tied_best=int((best.cost == best.cost.min()).sum()))


def run_step(name, command, logs):
    start = time.perf_counter()
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=str(ROOT))
    with (logs/f'{name}.log').open('w') as stream:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    row = dict(step=name, command=' '.join(['python', *command[1:]]), exit_code=code,
               seconds=round(time.perf_counter()-start, 1))
    print(f"{'ok ' if code == 0 else 'EXIT '+str(code)} {name} ({row['seconds']} s)", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', default='outputs/reproduction', help='New folder for fresh results (repo-relative).')
    parser.add_argument('--record', default='outputs/reproduction_record')
    parser.add_argument('--jobs', type=int, default=4, help='Parallel steps that report no runtimes.')
    args = parser.parse_args()
    work = ROOT/args.work
    if work.exists():
        parser.error(f'{args.work} exists; choose a new --work folder.')
    logs = work/'logs'
    logs.mkdir(parents=True)
    shutil.copytree(ROOT/'output', work/'grid_saved_copy')
    record = ROOT/args.record
    record.mkdir(parents=True, exist_ok=True)
    (record/'environment.json').write_text(json.dumps(environment(), indent=2, ensure_ascii=False)+'\n')
    independent, measured = steps(args.work, 2)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda item: run_step(*item, logs), independent.items()))
    if all(r['exit_code'] == 0 for r in rows if r['step'] == 'grid_ablation'):
        selection = pin_parameters(work/'grid', ROOT/'output/run_data.zip')
        (record/'parameter_selection.json').write_text(json.dumps(selection, indent=2)+'\n')
    rows += [run_step(name, command, logs) for name, command in measured.items()]
    (record/'steps.json').write_text(json.dumps(rows, indent=2)+'\n')
    for name in ('comparison.json', 'theory_check.json'):
        if (work/name).exists():
            shutil.copy(work/name, record/name)
    for name in ('summary.json', 'comparisons.json'):
        if (work/'spso/test'/name).exists():
            (record/'spso_test').mkdir(exist_ok=True)
            shutil.copy(work/'spso/test'/name, record/'spso_test'/name)
    # compare exits with 1 when any seeded path differs; that is a finding, not a broken step.
    failed = [r['step'] for r in rows if r['exit_code'] and r['step'] != 'compare']
    print((logs/'compare.log').read_text())
    print(f'Failed steps: {failed}' if failed else f'All {len(rows)-1} steps passed; see {args.record}.')
    raise SystemExit(bool(failed))


if __name__ == '__main__':
    main()
