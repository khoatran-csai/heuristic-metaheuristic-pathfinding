import json

import numpy as np
import pytest

import scripts.run_spso_experiments as study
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
