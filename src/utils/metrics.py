"""Geometry and allocation metrics for grid and any-angle planners."""
import math
import tracemalloc
import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_path_length(path):
    """Return Euclidean length in any coordinate dimension."""
    return float(sum(math.dist(a, b) for a, b in zip(path, path[1:])))


def compute_path_smoothness(path, *, degrees=False):
    """Sum unsigned turning angles, ignoring duplicate waypoints."""
    vectors = [np.asarray(b, float) - np.asarray(a, float)
               for a, b in zip(path, path[1:])]
    vectors = [v / np.linalg.norm(v) for v in vectors if np.linalg.norm(v) > 0]
    angle = sum(math.acos(float(np.clip(np.dot(a, b), -1, 1)))
                for a, b in zip(vectors, vectors[1:]))
    return math.degrees(angle) if degrees else float(angle)


def segment_cells(a, b):
    """Rasterize the segment with the repository's Bresenham convention."""
    r, c = map(int, a)
    r1, c1 = map(int, b)
    dr, dc = abs(r1-r), abs(c1-c)
    sr, sc = (1 if r < r1 else -1), (1 if c < c1 else -1)
    err = dc-dr
    yield r, c
    while (r, c) != (r1, c1):
        e2 = 2*err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
        yield r, c


def compute_min_clearance(grid_map, path):
    """Minimum obstacle-center EDT over rasterized segments; no obstacles => inf.

    Empty/invalid paths return NaN. Map borders are not implicit obstacles.
    Uses the same raster model as the repository visibility routine.
    """
    if not path:
        return float("nan")
    cells = [tuple(path[0])]
    for a, b in zip(path, path[1:]):
        cells.extend(segment_cells(a, b))
    if any(not grid_map.in_bounds(p) for p in cells):
        return float("nan")
    if not grid_map.grid.any():
        return float("inf")
    distances = distance_transform_edt(~grid_map.grid)
    return float(min(distances[p] for p in cells))


def compute_optimality_gap(cost, optimal_cost):
    """Percentage relative to A*; undefined references yield NaN."""
    if cost is None or optimal_cost is None or not math.isfinite(optimal_cost):
        return float("nan")
    if optimal_cost == 0:
        return 0.0 if cost == 0 else float("inf")
    if optimal_cost < 0:
        return float("nan")
    return (cost-optimal_cost)/optimal_cost*100


def measure_peak_memory(fn, *args, **kwargs):
    """Return (result, Python allocation peak in MiB), cleaning up on errors."""
    owned = not tracemalloc.is_tracing()
    if owned:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        result = fn(*args, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]/1024**2
        return result, peak
    finally:
        if owned:
            tracemalloc.stop()


def validate_path(grid_map, path, *, any_angle=False):
    """Check free integer cells, adjacency/visibility and strict corner policy.

    Endpoint equality to the requested start/goal is checked by the caller.
    """
    if not path:
        return False
    try:
        if any(len(p) != 2 or any(not float(x).is_integer() for x in p)
               or not grid_map.is_valid(tuple(map(int, p))) for p in path):
            return False
        for a, b in zip(path, path[1:]):
            a, b = tuple(map(int, a)), tuple(map(int, b))
            if not any_angle and (a == b or max(abs(a[0]-b[0]), abs(a[1]-b[1])) != 1):
                return False
            if not grid_map.is_collision_free(a, b):
                return False
        return True
    except (ValueError, TypeError, IndexError, OverflowError):
        return False
