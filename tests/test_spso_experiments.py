import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

import scripts.run_spso_experiments as study
from scripts.compare_reproduction import compare, is_reproduced, spso_frame
from scripts.validate_spso_results import validate
from src.env.terrain_3d import Terrain3DEnv
from src.planners.spso_uav3d import SPSOUAV3DPlanner


def test_statistics_keep_failures_out_of_cost_but_in_success_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'render', lambda *args: None)
    def record(variant, seed, success, cost):
        return dict(terrain_seed=101, variant=variant, optimizer_seed=seed, result=dict(
            success=success, cost=cost, runtime_sec=1, peak_memory_mb=.1, function_evals=1220,
            metadata=dict(components=dict(length=cost/5 if success else 0))))
    rows = [record('baseline', 0, True, 10), record('baseline', 1, True, 20),
            record('uniform_init', 0, True, 12), record('uniform_init', 1, False, None)]
    manifest = dict(terrain_seeds=[101], config=dict(variants=dict(baseline={}, uniform_init={})))
    study.analyze(tmp_path, rows, manifest)
    result = json.loads((tmp_path/'summary.json').read_text())
    assert result[1]['success_rate'] == .5
    assert result[1]['objective']['n'] == 1
    assert result[1]['objective']['median'] == 12
    comparison = json.loads((tmp_path/'comparisons.json').read_text())[0]
    assert comparison['paired_successes'] == 1
    assert comparison['wilcoxon_two_sided_p'] is None


def test_holm_controls_multiple_comparisons():
    assert study.holm([.04, .01, .03]) == pytest.approx([.06, .03, .06])
    assert study.holm([]) == []


def test_uniform_ablation_respects_budget_and_is_reproducible():
    env = Terrain3DEnv(np.zeros((11, 11)), h_min=0, h_max=20)
    planner = SPSOUAV3DPlanner(env, config=dict(n_particles=5, n_iterations=2,
                                               n_waypoints=2, initialization='uniform'))
    a = planner.plan((1, 1, 10), (9, 9, 10), seed=7)
    b = planner.plan((1, 1, 10), (9, 9, 10), seed=7)
    assert a.function_evals == b.function_evals == 15
    assert a.success == b.success and a.path == b.path
    assert a.convergence_history == b.convergence_history


def test_paper_scenario_uses_the_published_model():
    cfg = yaml.safe_load((study.ROOT/'configs/spso_paper.yaml').read_text())
    env, start, goal = study.build_instance(cfg, 'christmas_s3')
    assert env.dem_matrix.shape == (879, 1045) and len(env.threats) == 6
    # MATLAB indexes the grid from one: start (200, 100), goal (800, 800), 150 above ground.
    assert start[:2] == (199, 99) and goal[:2] == (799, 799)
    assert start[2]-env.dem_matrix[99, 199] == pytest.approx(150)
    assert env.is_valid(start) and env.is_valid(goal)


def test_worker_processes_do_not_change_results(tmp_path):
    cfg = yaml.safe_load((study.ROOT/'configs/spso_encoding.yaml').read_text())
    cfg['planner'].update(n_particles=6, n_iterations=3)
    config = tmp_path/'study.yaml'
    config.write_text(yaml.safe_dump(cfg))
    frames = []
    for workers in ('1', '2'):
        folder = tmp_path/workers
        subprocess.run([sys.executable, str(study.ROOT/'scripts/run_spso_experiments.py'), '--config', str(config),
                        '--runs', '2', '--workers', workers, '--output', str(folder)], check=True)
        validate(folder)
        frames.append(spso_frame(folder))
    (a, keys), (b, _) = frames
    assert is_reproduced(compare(a, b, keys))


def test_reproduction_report_detects_a_changed_path():
    saved = pd.DataFrame([dict(seed=0, algorithm='x', success=True, cost=2., path=[[0, 0], [2, 0]], runtime_ms=1.),
                          dict(seed=1, algorithm='x', success=False, cost=None, path=[], runtime_ms=1.)])
    assert is_reproduced(compare(saved, saved, ['seed', 'algorithm']))
    fresh = saved.copy()
    fresh.at[0, 'path'] = [[0, 0], [2, .1]]
    row = compare(saved, fresh, ['seed', 'algorithm'])
    assert row['same_path'] == 1 and not is_reproduced(row)
    # A missing run must not pass silently.
    assert not is_reproduced(compare(saved, saved.iloc[:1], ['seed', 'algorithm']))
