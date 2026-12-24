import math

import numpy as np
import pytest

from src.env.terrain_3d import Terrain3DEnv, ThreatZone
from src.planners.spso_uav3d import SPSOUAV3DPlanner


def flat(**kwargs):
    return Terrain3DEnv(np.zeros((41, 41)), h_min=10, h_max=30, **kwargs)


def test_spherical_axes_and_fixed_goal():
    vec = np.array([[2, 0, 0], [3, 0, math.pi/2], [4, math.pi/2, 0]])
    path = SPSOUAV3DPlanner.spherical_to_cartesian((1, 1, 20), (10, 10, 30), vec)
    np.testing.assert_allclose(path, [(1, 1, 20), (3, 1, 20), (3, 4, 20), (3, 4, 24), (10, 10, 30)])
    with pytest.raises(ValueError):
        SPSOUAV3DPlanner.spherical_to_cartesian((0, 0, 0), (1, 1, 1), np.array([[-1, 0, 0]]))


def test_cost_components_match_hand_calculation():
    planner = SPSOUAV3DPlanner(flat())
    result = planner.evaluate_path([(0, 0, 20), (10, 0, 20), (20, 0, 20)])
    assert result['feasible']
    assert result['components'] == dict(length=20, threat=0, altitude=0, smoothness=0)
    assert result['cost'] == 100
    turn = planner.evaluate_path([(0, 0, 20), (10, 0, 20), (20, 10, 20)])
    assert turn['components']['smoothness'] == pytest.approx(math.pi/4)
    assert turn['cost'] == pytest.approx(5*(10+math.sqrt(200))+math.pi/4)


def test_final_goal_leg_and_hard_constraints_cannot_be_disabled_by_weights():
    planner = SPSOUAV3DPlanner(flat(threats=[ThreatZone(20, 20, 2)]), config={
        'weights': dict(threat=0, altitude=0, smoothness=0)})
    assert math.isinf(planner._evaluate_cost([(0, 20, 20), (10, 20, 20), (40, 20, 20)]))
    assert math.isinf(planner._evaluate_cost([(0, 0, 20), (20, 0, 20), (0, 1, 20)]))
    assert math.isinf(planner._evaluate_cost([(0, 0, 20), (1, 0, 29)]))
    assert math.isinf(planner._evaluate_cost([(0, 0, 20), (41, 0, 20)]))
    assert math.isinf(planner._evaluate_cost([(0, 0, 20), (0, 0, 20)]))


def test_seed_endpoints_feasibility_and_evaluation_budget():
    planner = SPSOUAV3DPlanner(flat(threats=[ThreatZone(20, 20, 2)]), config={
        'n_particles': 12, 'n_iterations': 8, 'n_waypoints': 5})
    a = planner.plan((2., 2., 20.), (38., 38., 20.), seed=12)
    b = planner.plan((2., 2., 20.), (38., 38., 20.), seed=12)
    assert a.success and b.success
    assert a.path == b.path
    assert a.cost == b.cost and a.convergence_history == b.convergence_history
    assert a.path[0] == (2, 2, 20) and a.path[-1] == (38, 38, 20)
    assert all(planner.env.is_collision_free(u, v) for u, v in zip(a.path[:-1], a.path[1:]))
    assert planner._evaluate_cost(a.path) == a.cost
    assert a.function_evals == 12*9 and len(a.convergence_history) == 9
    assert all(b <= a for a, b in zip(a.convergence_history, a.convergence_history[1:]))
    assert a.runtime_sec > 0 and a.peak_memory_mb > 0


def test_bounded_failure_and_invalid_endpoints():
    dem = np.zeros((11, 11))
    dem[:, 5] = 100
    planner = SPSOUAV3DPlanner(Terrain3DEnv(dem, h_min=10, h_max=20), config={
        'n_particles': 4, 'n_iterations': 3, 'n_waypoints': 3, 'psi_max_deg': 5})
    result = planner.plan((0., 5., 15.), (10., 5., 15.), seed=2)
    assert not result.success and result.path == [] and math.isinf(result.cost)
    assert result.function_evals == 16 and len(result.convergence_history) == 4
    assert 'candidate_path' in result.metadata
    invalid = planner.plan((-1, 0, 15), (10, 5, 15), seed=2)
    assert not invalid.success and invalid.function_evals == 0


def test_stationary_and_westward_queries():
    planner = SPSOUAV3DPlanner(flat(), config={'n_particles': 4, 'n_iterations': 1, 'n_waypoints': 3})
    stationary = planner.plan((2., 2., 20.), (2., 2., 20.), seed=1)
    assert stationary.success and stationary.path == [(2, 2, 20)] and stationary.cost == 0
    west = planner.plan((38., 20., 20.), (2., 20., 20.), seed=1)
    assert west.success and west.cost == pytest.approx(180)


def test_reported_budget_counts_every_candidate_evaluation(monkeypatch):
    planner = SPSOUAV3DPlanner(flat(), config=dict(n_particles=4, n_iterations=2, n_waypoints=3))
    evaluate = planner.evaluate_swarm
    calls = []
    def counted(paths):
        calls.extend(paths)
        return evaluate(paths)
    monkeypatch.setattr(planner, 'evaluate_swarm', counted)
    result = planner.plan((1, 1, 20), (30, 30, 20), seed=1)
    assert result.function_evals == len(calls) == 12


@pytest.mark.parametrize('config', [{'n_particles': 0}, {'n_iterations': -1},
                                   {'psi_max_deg': 90}, {'weights': {'length': 0}},
                                   {'w': math.nan}])
def test_invalid_planner_config(config):
    with pytest.raises(ValueError):
        SPSOUAV3DPlanner(flat(), config=config)


def test_swarm_evaluation_matches_single_path_evaluation():
    rng = np.random.default_rng(5)
    env = Terrain3DEnv(rng.uniform(0, 8, (41, 41)), h_min=2, h_max=60, resolution=1.5,
                       threats=[ThreatZone(20, 20, 4), ThreatZone(40, 30, 5, height=25)], danger_distance=6)
    planner = SPSOUAV3DPlanner(env)
    paths = np.cumsum(rng.uniform([-3, -3, -2], [12, 12, 4], (40, 7, 3)), axis=1) + [3, 3, 20]
    swarm = planner.evaluate_swarm(paths)
    for i, path in enumerate(paths):
        assert planner._assessment(swarm, i) == planner.evaluate_path(path)
        # The hard feasibility flag must agree with the environment's own segment check.
        legs_free = all(env.is_collision_free(a, b) for a, b in zip(path[:-1], path[1:]))
        assert not planner.evaluate_path(path)['feasible'] or legs_free


@pytest.mark.parametrize('encoding', ['spherical', 'cartesian'])
@pytest.mark.parametrize('frame', ['absolute', 'terrain'])
def test_encodings_and_altitude_frames_return_audited_absolute_paths(encoding, frame):
    x, y = np.meshgrid(np.arange(41), np.arange(41))
    env = Terrain3DEnv(10*np.exp(-((x-20)**2+(y-20)**2)/60), h_min=5, h_max=40,
                       threats=[ThreatZone(20, 20, 3)], danger_distance=2)
    planner = SPSOUAV3DPlanner(env, config=dict(n_particles=20, n_iterations=15, n_waypoints=4,
                                               encoding=encoding, altitude_frame=frame))
    start, goal = (2., 2., 22.), (38., 38., 22.)
    a, b = planner.plan(start, goal, seed=3), planner.plan(start, goal, seed=3)
    assert a.success and a.path == b.path and a.path[0] == start and a.path[-1] == goal
    assert planner.evaluate_path(a.path)['cost'] == a.cost
    assert all(env.is_collision_free(p, q) for p, q in zip(a.path[:-1], a.path[1:]))
    assert a.function_evals == 20*16


def test_terrain_frame_searches_height_above_ground():
    env = Terrain3DEnv(np.tile(np.arange(11.)*2, (11, 1)), h_min=0, h_max=50)
    planner = SPSOUAV3DPlanner(env, config=dict(n_waypoints=1, encoding='cartesian', altitude_frame='terrain'))
    path = planner._decode((0., 5., 20.), (10., 5., 40.), np.array([[[4., 5., 20.]]]))[0]
    np.testing.assert_allclose(path, [(0, 5, 20), (4, 5, 28), (10, 5, 40)])
    lower, upper = planner._bounds((0., 5., 20.), (10., 5., 20.))
    assert lower.tolist() == [0, 0, 0] and upper.tolist() == [10, 10, 50]


@pytest.mark.parametrize('config', [{'encoding': 'polar'}, {'altitude_frame': 'sea'}])
def test_unknown_search_space_is_rejected(config):
    with pytest.raises(ValueError):
        SPSOUAV3DPlanner(flat(), config=config)
