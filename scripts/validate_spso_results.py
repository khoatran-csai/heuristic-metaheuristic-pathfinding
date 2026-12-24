#!/usr/bin/env python3
"""Audit saved SPSO paths/costs/seeds independently of the experiment loop."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_spso_experiments import build_instance
from src.planners.spso_uav3d import SPSOUAV3DPlanner


def validate(directory):
    folder = Path(directory)
    manifest = json.loads((folder/'manifest.json').read_text())
    cfg = manifest['config']
    records = [json.loads(line) for line in (folder/'runs.jsonl').read_text().splitlines()]
    expected = {(t, v, s) for t in manifest['terrain_seeds'] for v in cfg['variants']
                for s in manifest['optimizer_seeds']}
    counts = Counter((r['terrain_seed'], r['variant'], r['optimizer_seed']) for r in records)
    assert set(counts) == expected and all(n == 1 for n in counts.values()), 'Missing/duplicate runs'
    envs = {}
    for t in manifest['terrain_seeds']:
        env = build_instance(cfg, t)[0]
        if isinstance(t, int):
            # exp() may differ in the last bits between platforms, so the regenerated
            # terrain is compared with a tolerance and the stored bytes by hash.
            stored = np.load(folder/f'dem_{t}.npy', allow_pickle=False)
            np.testing.assert_allclose(env.dem_matrix, stored, rtol=1e-12, atol=1e-12)
            env.dem_matrix = stored
        digest = hashlib.sha256(env.dem_matrix.tobytes()).hexdigest()
        assert digest == manifest['instances'][str(t)]['dem_sha256'], 'DEM differs from the one measured'
        envs[t] = env
    successes = 0
    for record in records:
        t, variant, seed = record['terrain_seed'], record['variant'], record['optimizer_seed']
        result, inst = record['result'], manifest['instances'][str(t)]
        settings = dict(cfg['planner'], **cfg['variants'][variant])
        planner = SPSOUAV3DPlanner(envs[t], config=settings)
        assert result['metadata']['seed'] == seed
        assert result['function_evals'] == settings['n_particles']*(settings['n_iterations']+1)
        history = [math.inf if v is None else v for v in result['convergence_history']]
        assert len(history) == settings['n_iterations']+1
        assert all(b <= a for a, b in zip(history, history[1:])), 'Nonmonotone incumbent'
        assert result['runtime_sec'] > 0 and result['peak_memory_mb'] >= 0
        if result['success']:
            path = result['path']
            assert path[0] == inst['start'] and path[-1] == inst['goal']
            assert all(envs[t].is_collision_free(a, b) for a, b in zip(path[:-1], path[1:]))
            assessment = planner.evaluate_path(path)
            assert assessment['feasible'] and math.isfinite(result['cost'])
            assert math.isclose(assessment['cost'], result['cost'], rel_tol=1e-12)
            for key, value in assessment['components'].items():
                assert math.isclose(value, result['metadata']['components'][key], rel_tol=1e-12)
            assert history[-1] == result['cost']
            assert result['cost'] >= settings['weights']['length']*math.dist(inst['start'], inst['goal'])-1e-8
            successes += 1
        else:
            assert result['path'] == [] and result['cost'] is None and history[-1] == math.inf
    print(f'Audited {len(records)} runs: {successes} feasible, {len(records)-successes} failed; '
          'seeds, DEM hashes, budgets, geometry, costs and histories verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    validate(parser.parse_args().directory)
