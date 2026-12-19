import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from src.core.types import GridCoord
from src.env.grid_map import GridMap2D
from src.env.line_of_sight import has_line_of_sight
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


def test_thetastar_shorter_or_equal_than_astar() -> None:
    grid_map = GridMap2D.from_movingai_file(SAMPLE_MAP, allow_corner_cutting=False)
    astar_res = AStarPlanner(grid_map).plan((2, 2), (29, 29))
    theta_res = ThetaStarPlanner(grid_map).plan((2, 2), (29, 29))
    assert theta_res.success
    assert theta_res.cost <= astar_res.cost + 1e-9

def test_line_of_sight_open_wall_and_squeeze() -> None:
    """LOS is clear on open grids, blocked by walls and by diagonal corner squeezes."""
    open_grid = GridMap2D(np.zeros((10, 10), dtype=bool))
    assert has_line_of_sight(open_grid, (0, 0), (3, 7))

    wall = np.zeros((3, 4), dtype=bool)
    wall[1, 1] = True
    assert not has_line_of_sight(GridMap2D(wall), (1, 0), (1, 3))

    squeeze = np.array([[False, True], [True, False]], dtype=bool)
    assert not has_line_of_sight(GridMap2D(squeeze), (0, 0), (1, 1))
    assert has_line_of_sight(
        GridMap2D(squeeze, allow_corner_cutting=True), (0, 0), (1, 1)
    )


def _segment_enters_cell(a: GridCoord, b: GridCoord, cell: GridCoord) -> bool:
    """Exact test: does the open segment a-b pass through the interior of cell?"""
    t0, t1 = Fraction(0), Fraction(1)
    for p0, d, k in ((a[0], b[0] - a[0], cell[0]), (a[1], b[1] - a[1], cell[1])):
        lo, hi = Fraction(2 * k - 1, 2), Fraction(2 * k + 1, 2)
        if d == 0:
            if not lo < p0 < hi:
                return False
            continue
        ta, tb = sorted(((lo - p0) / d, (hi - p0) / d))
        t0, t1 = max(t0, ta), min(t1, tb)
    return t0 < t1


@pytest.mark.parametrize("seed", range(5))
def test_line_of_sight_never_crosses_a_wall(seed: int) -> None:
    """Every accepted LOS segment avoids the interior of every blocked cell."""
    grid = np.random.default_rng(seed).random((8, 8)) < 0.25
    grid_map = GridMap2D(grid)
    free = [(int(r), int(c)) for r, c in np.argwhere(~grid)]
    blocked = [(int(r), int(c)) for r, c in np.argwhere(grid)]
    for a in free:
        for b in free:
            if a == b or not has_line_of_sight(grid_map, a, b):
                continue
            assert not any(_segment_enters_cell(a, b, cell) for cell in blocked)


def test_thetastar_straight_line_on_open_grid() -> None:
    """On an open grid Theta* returns the single straight segment."""
    open_grid = GridMap2D(np.zeros((10, 10), dtype=bool))
    res = ThetaStarPlanner(open_grid).plan((0, 0), (3, 7))
    assert res.success
    assert res.path == [(0, 0), (3, 7)]
    assert math.isclose(res.cost, math.sqrt(58))


def test_thetastar_on_sample_scenarios() -> None:
    """Theta* is never longer than A*, its cost equals its path length, and every leg is visible."""
    grid_map = GridMap2D.from_movingai_file(SAMPLE_MAP, allow_corner_cutting=False)
    astar = AStarPlanner(grid_map)
    theta = ThetaStarPlanner(grid_map)

    for entry in GridMap2D.load_movingai_scenarios(SAMPLE_SCEN):
        astar_res = astar.plan(entry.start, entry.goal)
        theta_res = theta.plan(entry.start, entry.goal)
        assert theta_res.success
        assert theta_res.path[0] == entry.start
        assert theta_res.path[-1] == entry.goal
        assert theta_res.cost <= astar_res.cost + 1e-9
        legs = list(zip(theta_res.path[:-1], theta_res.path[1:]))
        assert all(has_line_of_sight(grid_map, u, v) for u, v in legs)
        length = sum(grid_map.distance(u, v) for u, v in legs)
        assert math.isclose(theta_res.cost, length, rel_tol=1e-9)


def test_thetastar_blocked_by_corner_squeeze() -> None:
    """Theta* finds no path when the only route squeezes between two corners."""
    squeeze = np.array([[False, True], [True, False]], dtype=bool)
    res = ThetaStarPlanner(GridMap2D(squeeze)).plan((0, 0), (1, 1))
    assert not res.success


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
