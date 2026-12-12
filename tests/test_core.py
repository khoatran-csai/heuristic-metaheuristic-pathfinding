import math
from pathlib import Path

import numpy as np
import pytest

from src.env.grid_map import GridMap2D
from src.planners import ACOPlanner, AStarPlanner, HybridAStarACOPlanner, ThetaStarPlanner

SAMPLE_MAP = Path("data/movingai/sample/sample_room.map")
SAMPLE_SCEN = Path("data/movingai/sample/sample_room.map.scen")


def test_octile_heuristic_admissible_and_consistent() -> None:
    """Verify Octile distance satisfies admissibility and triangle inequality."""
    a, b, c = (2, 3), (10, 7), (15, 20)
    h_ac = GridMap2D.octile_distance(a, c)
    h_ab = GridMap2D.octile_distance(a, b)
    h_bc = GridMap2D.octile_distance(b, c)

    # Triangle inequality (consistency)
    assert h_ac <= h_ab + h_bc + 1e-9
    # Admissible lower bound relative to 8-connected step costs on open grid
    open_grid = GridMap2D(np.zeros((25, 25), dtype=bool), allow_corner_cutting=False)
    res = AStarPlanner(open_grid).plan(a, c)
    assert res.success
    assert h_ac <= res.cost + 1e-9
    assert math.isclose(res.cost, h_ac, rel_tol=1e-9)


def test_strict_no_corner_cutting() -> None:
    """Diagonal moves adjacent to obstacle corners must be blocked when disabled."""
    grid = np.array(
        [
            [False, True, False],
            [False, False, False],
            [False, False, False],
        ],
        dtype=bool,
    )
    strict_env = GridMap2D(grid, allow_corner_cutting=False)
    assert (1, 1) not in {coord for coord, _ in strict_env.get_neighbors((0, 0))}
    assert (0, 2) not in {coord for coord, _ in strict_env.get_neighbors((1, 1))}

    permissive_env = GridMap2D(grid, allow_corner_cutting=True)
    assert (1, 1) in {coord for coord, _ in permissive_env.get_neighbors((0, 0))}
    assert (0, 2) in {coord for coord, _ in permissive_env.get_neighbors((1, 1))}


def test_astar_on_sample_movingai_map() -> None:
    """Verify A* finds an obstacle-free optimal path on the bundled MovingAI map."""
    grid_map = GridMap2D.from_movingai_file(SAMPLE_MAP, allow_corner_cutting=False)
    planner = AStarPlanner(grid_map)
    start, goal = (2, 2), (29, 29)
    res = planner.plan(start, goal)

    assert res.success is True
    assert res.path[0] == start
    assert res.path[-1] == goal
    assert res.expanded_nodes > 0
    assert res.runtime_sec >= 0.0
    assert all(grid_map.is_valid(cell) for cell in res.path)

    # Verify each consecutive step is a valid 8-connected neighbor transition
    for u, v in zip(res.path[:-1], res.path[1:]):
        neighbors = dict(grid_map.get_neighbors(u))
        assert v in neighbors


def test_astar_matches_sample_scenarios() -> None:
    """Verify A* matches recorded optimal lengths in sample_room.map.scen."""
    grid_map = GridMap2D.from_movingai_file(SAMPLE_MAP, allow_corner_cutting=False)
    scenarios = GridMap2D.load_movingai_scenarios(SAMPLE_SCEN)
    planner = AStarPlanner(grid_map)

    for entry in scenarios:
        res = planner.plan(entry.start, entry.goal)
        assert res.success
        assert math.isclose(res.cost, entry.optimal_length, rel_tol=1e-4, abs_tol=1e-4)


@pytest.mark.skip(reason="TODO (Member 2): Enable after implementing Theta* & line-of-sight.")
def test_thetastar_shorter_or_equal_than_astar() -> None:
    grid_map = GridMap2D.from_movingai_file(SAMPLE_MAP, allow_corner_cutting=False)
    astar_res = AStarPlanner(grid_map).plan((2, 2), (29, 29))
    theta_res = ThetaStarPlanner(grid_map).plan((2, 2), (29, 29))
    assert theta_res.success
    assert theta_res.cost <= astar_res.cost + 1e-9


def test_aco_reproducibility_with_seed() -> None:
    grid_map = GridMap2D.from_movingai_file(SAMPLE_MAP, allow_corner_cutting=False)
    res1 = ACOPlanner(grid_map).plan((2, 2), (12, 12), seed=42)
    res2 = ACOPlanner(grid_map).plan((2, 2), (12, 12), seed=42)
    assert res1.success and res2.success
    assert math.isclose(res1.cost, res2.cost, rel_tol=1e-9)
    assert res1.function_evals == 3000
    assert res1.expanded_nodes > 0
    assert all(grid_map.is_valid(cell) for cell in res1.visited_nodes)
    assert res1.path[0] == (2, 2)
    assert res1.path[-1] == (12, 12)
    for u, v in zip(res1.path[:-1], res1.path[1:]):
        assert v in dict(grid_map.get_neighbors(u))


def test_aco_start_equal_goal() -> None:
    grid_map = GridMap2D(np.zeros((3, 3), dtype=bool))
    res = ACOPlanner(grid_map).plan((1, 1), (1, 1), seed=42)

    assert res.success
    assert res.path == [(1, 1)]
    assert res.cost == 0.0
    assert res.function_evals == 0


def test_aco_pheromone_update_preserves_blocked_cells() -> None:
    grid_map = GridMap2D(
        np.array(
            [
                [False, False],
                [False, True],
            ],
            dtype=bool,
        )
    )
    planner = ACOPlanner(grid_map)
    pheromone = planner._init_pheromone_grid()
    planner._update_pheromones(
        pheromone,
        [(0, 0), (0, 1)],
        1.0,
        [(0, 0), (0, 1)],
        1.0,
    )

    assert pheromone[1, 1] == 0.0
    assert pheromone[0, 0] >= planner.tau_min
    assert pheromone[0, 0] <= planner.tau_max


def test_hybrid_aco_uses_obstacle_aware_distances() -> None:
    grid_map = GridMap2D(
        np.array(
            [
                [False, True, False],
                [False, False, False],
                [False, False, False],
            ],
            dtype=bool,
        )
    )
    planner = HybridAStarACOPlanner(grid_map)
    eta = planner._compute_heuristic_visibility((2, 2))

    assert eta[0, 1] == 0.0
    assert eta[2, 2] == 1.0
    assert eta[1, 1] > 0.0
