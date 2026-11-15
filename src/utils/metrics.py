import math
from typing import Sequence

from src.core.types import GridCoord
from src.env.grid_map import GridMap2D


def compute_path_length(path: Sequence[Sequence[float]]) -> float:
    """Compute total Euclidean length along a sequence of 2D or 3D waypoints."""
    if len(path) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        total += math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))
    return total


def compute_optimality_gap(cost: float, optimal_cost: float) -> float:
    """Compute percentage optimality gap relative to A* / optimal baseline."""
    if math.isinf(cost) or optimal_cost <= 0.0 or math.isinf(optimal_cost):
        return float("inf")
    return ((cost - optimal_cost) / optimal_cost) * 100.0


def compute_path_smoothness(path: Sequence[Sequence[float]]) -> float:
    """Compute cumulative turning angle (radians) along consecutive path segments."""
    # TODO (Member 4 - Metrics): Sum angles arccos(dot(v1, v2) / (||v1|| * ||v2||))
    #   across consecutive non-zero segments to compare A* zigzag vs Theta* smoothness.
    del path
    raise NotImplementedError("TODO (Member 4): Implement compute_path_smoothness().")


def compute_min_clearance(
    grid_map: GridMap2D, path: Sequence[GridCoord]
) -> float:
    """Compute minimum Euclidean distance from any path waypoint to nearest obstacle."""
    # TODO (Member 4 - Metrics): Use scipy.ndimage.distance_transform_edt(~grid_map.grid)
    #   to compute clearance of every path cell in O(H * W).
    del grid_map, path
    raise NotImplementedError("TODO (Member 4): Implement compute_min_clearance().")
