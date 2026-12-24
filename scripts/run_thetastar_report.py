"""Theta* checks quoted in the report: visibility-graph gap, LOS geometry, 5x5 counterexample.

Self-contained: carries its own A*, Theta* and line-of-sight code, so it does not import src/.
Usage: python scripts/run_thetastar_report.py [--out results/thetastar]
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import statistics
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.ndimage import label

Cell = tuple[int, int]
SEED = 20260
DENSITY = 0.2
MARGIN = 0.02


SQRT2 = math.sqrt(2.0)


_STEPS = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, SQRT2),
    (-1, 1, SQRT2),
    (1, -1, SQRT2),
    (1, 1, SQRT2),
)


class GridMap:
    """2D occupancy grid; cell (r, c) is a vertex with up to 8 neighbours."""

    def __init__(self, blocked: np.ndarray) -> None:
        self.blocked = np.asarray(blocked, dtype=bool)
        self.height, self.width = self.blocked.shape

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width

    def is_free(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width and not self.blocked[r, c]

    def neighbors(self, r: int, c: int) -> Iterator[tuple[Cell, float]]:
        """Yield free 8-neighbours with move cost; diagonals never cut corners."""
        for dr, dc, cost in _STEPS:
            nr, nc = r + dr, c + dc
            if not self.is_free(nr, nc):
                continue
            if dr and dc and not (self.is_free(r + dr, c) and self.is_free(r, c + dc)):
                continue
            yield (nr, nc), cost


def line_of_sight(grid: GridMap, a: Cell, b: Cell) -> bool:
    """True if the Bresenham line a to b is free and never squeezes a diagonal."""
    r0, c0 = a
    r1, c1 = b
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dc - dr
    is_free = grid.is_free
    r, c = r0, c0
    if not is_free(r, c):
        return False
    while r != r1 or c != c1:
        e2 = 2 * err
        pr, pc = r, c
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
        if not is_free(r, c):
            return False
        if r != pr and c != pc and not (is_free(pr, c) and is_free(r, pc)):
            return False
    return True


def octile(a: Cell, b: Cell) -> float:
    """Octile distance: dmax + (sqrt2 - 1) * dmin."""
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (SQRT2 - 1.0) * min(dr, dc)


@dataclass
class SearchResult:
    path: list[Cell] = field(default_factory=list)
    length: float = math.inf
    expanded: int = 0
    runtime_s: float = 0.0

    @property
    def found(self) -> bool:
        return bool(self.path)


class AStar:
    """A* on an 8-connected grid with a min-heap OPEN list and a CLOSED set."""

    def __init__(self, grid: GridMap) -> None:
        self.grid = grid
        self.g: dict[Cell, float] = {}
        self.parent: dict[Cell, Cell] = {}
        self._open: list[tuple[float, float, int, float, Cell]] = []
        self._counter = 0

    def heuristic(self, a: Cell, b: Cell) -> float:
        return octile(a, b)

    def cost(self, a: Cell, b: Cell) -> float:
        """Euclidean distance between cell centres."""
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def search(self, start: Cell, goal: Cell) -> SearchResult:
        t0 = time.perf_counter()
        if not (self.grid.is_free(*start) and self.grid.is_free(*goal)):
            return SearchResult(runtime_s=time.perf_counter() - t0)
        self.g = {start: 0.0}
        self.parent = {start: start}
        self._open = []
        self._counter = 0
        self._push(start, goal)
        closed: set[Cell] = set()
        expanded = 0
        while self._open:
            _, _, _, g_pushed, s = heapq.heappop(self._open)
            if s in closed or g_pushed > self.g[s]:
                continue
            if s == goal:
                path = self._reconstruct(goal)
                return SearchResult(
                    path, self._path_cost(path), expanded, time.perf_counter() - t0
                )
            closed.add(s)
            expanded += 1
            for s2, _ in self.grid.neighbors(*s):
                if s2 not in closed:
                    self.update_vertex(s, s2, goal)
        return SearchResult(expanded=expanded, runtime_s=time.perf_counter() - t0)

    def update_vertex(self, s: Cell, s2: Cell, goal: Cell) -> None:
        """Standard A* relaxation: the parent of s2 is the expanded vertex s."""
        self._relax(s, s2, goal)

    def _relax(self, via: Cell, s2: Cell, goal: Cell) -> None:
        new_g = self.g[via] + self.cost(via, s2)
        if new_g < self.g.get(s2, math.inf):
            self.g[s2] = new_g
            self.parent[s2] = via
            self._push(s2, goal)

    def _push(self, node: Cell, goal: Cell) -> None:
        h = self.heuristic(node, goal)
        self._counter += 1
        g = self.g[node]
        heapq.heappush(self._open, (g + h, h, self._counter, g, node))

    def _reconstruct(self, goal: Cell) -> list[Cell]:
        path = [goal]
        while self.parent[path[-1]] != path[-1]:
            path.append(self.parent[path[-1]])
        path.reverse()
        return path

    def _path_cost(self, path: list[Cell]) -> float:
        return sum(self.cost(a, b) for a, b in zip(path, path[1:]))


class ThetaStar(AStar):
    """Basic Theta* (Nash et al., AAAI 2007): A* plus a line-of-sight shortcut."""

    def heuristic(self, a: Cell, b: Cell) -> float:
        # Octile overestimates any-angle distances, so use straight-line distance.
        return self.cost(a, b)

    def update_vertex(self, s: Cell, s2: Cell, goal: Cell) -> None:
        p = self.parent[s]
        if p != s and line_of_sight(self.grid, p, s2):
            self._relax(p, s2, goal)
        else:
            self._relax(s, s2, goal)


def random_map(n: int, rng: np.random.Generator, density: float = DENSITY) -> GridMap:
    return GridMap(rng.random((n, n)) < density)


def room_map(n: int, rng: np.random.Generator) -> GridMap:
    """Grid of rooms: wall lines every n/4 cells, one 2-cell door per wall segment."""
    step = max(8, n // 4)
    cuts = list(range(step, n - 3, step))
    bounds = [0, *cuts, n]
    blocked = np.zeros((n, n), dtype=bool)
    for k in cuts:
        blocked[k, :] = True
        blocked[:, k] = True
    door = 2
    for k in cuts:
        for a, b in zip(bounds, bounds[1:]):
            lo = a + 1 if a in cuts else 0
            hi = b - 1 if b in cuts else n - 1
            d = int(rng.integers(lo, hi - door + 2))
            blocked[d : d + door, k] = False
            blocked[k, d : d + door] = False
    return GridMap(blocked)


FAMILIES = {"random": random_map, "rooms": room_map}


def sample_pairs(
    grid: GridMap, rng: np.random.Generator, count: int, min_dist: float
) -> list[tuple[Cell, Cell]]:
    """Random start/goal pairs on free cells of the same connected component."""
    comp, _ = label(~grid.blocked)
    free = np.argwhere(~grid.blocked)
    pairs: list[tuple[Cell, Cell]] = []
    for _ in range(count * 300):
        if len(pairs) == count or len(free) < 2:
            break
        a, b = free[rng.integers(len(free), size=2)]
        s, g = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
        if comp[s] == comp[g] and octile(s, g) >= min_dist:
            pairs.append((s, g))
    return pairs


def visibility_graph(grid: GridMap) -> tuple[list[Cell], list[list[tuple[int, float]]]]:
    cells = [(int(r), int(c)) for r, c in np.argwhere(~grid.blocked)]
    adj: list[list[tuple[int, float]]] = [[] for _ in cells]
    for i, a in enumerate(cells):
        for j, b in enumerate(cells):
            if i != j and line_of_sight(grid, a, b):
                adj[i].append((j, math.dist(a, b)))
    return cells, adj


def vis_shortest(
    cells: list[Cell], adj: list[list[tuple[int, float]]], s: Cell, g: Cell
) -> tuple[float, list[Cell]]:
    index = {c: i for i, c in enumerate(cells)}
    src, dst = index[s], index[g]
    dist = {src: 0.0}
    prev: dict[int, int] = {}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for v, w in adj[u]:
            if d + w < dist.get(v, math.inf):
                dist[v] = d + w
                prev[v] = u
                heapq.heappush(heap, (d + w, v))
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return dist[dst], [cells[i] for i in reversed(path)]


def segment_enters_cell(a: Cell, b: Cell, r: int, c: int) -> bool:
    """Exact test: does the segment between cell centres a, b meet the open square of (r, c)?"""
    t0, t1 = Fraction(0), Fraction(1)
    for p0, d, k in ((a[0], b[0] - a[0], r), (a[1], b[1] - a[1], c)):
        lo, hi = Fraction(2 * k - 1, 2), Fraction(2 * k + 1, 2)
        if d == 0:
            if not lo < p0 < hi:
                return False
            continue
        ta, tb = sorted(((lo - p0) / d, (hi - p0) / d))
        t0, t1 = max(t0, ta), min(t1, tb)
    return t0 < t1


def segment_is_free(grid: GridMap, a: Cell, b: Cell) -> bool:
    for r in range(min(a[0], b[0]), max(a[0], b[0]) + 1):
        for c in range(min(a[1], b[1]), max(a[1], b[1]) + 1):
            if grid.blocked[r, c] and segment_enters_cell(a, b, r, c):
                return False
    return True


def find_counterexample() -> dict:
    for n in range(5, 11):
        hits = []
        for density in (0.15, 0.2, 0.25, 0.3):
            for seed in range(80):
                rng = np.random.default_rng([SEED, 3, n, int(density * 100), seed])
                grid = random_map(n, rng, density)
                cells, adj = visibility_graph(grid)
                for s, g in sample_pairs(grid, rng, 12, 3):
                    planner = ThetaStar(grid)
                    result = planner.search(s, g)
                    opt, opt_path = vis_shortest(cells, adj, s, g)
                    if result.length > opt * (1 + MARGIN):
                        hits.append(
                            {"n": n, "density": density, "seed": seed, "grid": grid,
                             "start": s, "goal": g, "theta_len": result.length,
                             "opt_len": opt, "theta_path": result.path, "opt_path": opt_path,
                             "parent": dict(planner.parent),
                             "gap_pct": optimality_gap(result.length, opt),
                             "obstacles": int(grid.blocked.sum())}
                        )
        if hits:
            hits.sort(key=lambda h: (-h["gap_pct"]))
            hits[0]["n_hits"] = len(hits)
            return hits[0]
    raise RuntimeError("no counterexample found")


def optimality_gap(length: float, reference: float) -> float:
    return (length - reference) / reference * 100


def visibility_gap(out: Path) -> dict:
    rows = []
    for fi, (family, make) in enumerate(FAMILIES.items()):
        for n in (16, 24):
            rng = np.random.default_rng([SEED, 2, fi, n])
            for map_id in range(10):
                grid = make(n, rng)
                cells, adj = visibility_graph(grid)
                for s, g in sample_pairs(grid, rng, 5, n / 3):
                    opt, _ = vis_shortest(cells, adj, s, g)
                    a = AStar(grid).search(s, g).length
                    t = ThetaStar(grid).search(s, g).length
                    assert t >= opt - 1e-9
                    rows.append({"family": family, "n": n, "map": map_id, "start": s, "goal": g,
                                 "opt": opt, "astar": a, "theta": t,
                                 "theta_gap_pct": optimality_gap(t, opt),
                                 "astar_gap_pct": optimality_gap(a, opt)})
    with (out / "visibility_instances.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def summary(sel: list[dict]) -> dict:
        tg = [r["theta_gap_pct"] for r in sel]
        ag = [r["astar_gap_pct"] for r in sel]
        return {"pairs": len(sel), "theta_mean": round(statistics.fmean(tg), 3),
                "theta_median": round(statistics.median(tg), 3), "theta_max": round(max(tg), 3),
                "theta_positive": sum(g > 1e-9 for g in tg),
                "astar_mean": round(statistics.fmean(ag), 3),
                "astar_positive": sum(g > 1e-9 for g in ag)}

    result = {f"{f}_{n}": summary([r for r in rows if r["family"] == f and r["n"] == n])
              for f in FAMILIES for n in (16, 24)}
    return {**result, "all": summary(rows)}


def los_geometry() -> dict:
    pairs = unsafe = rejected_free = asym = 0
    for seed in range(100):
        grid = random_map(10, np.random.default_rng([SEED, 5, seed]), 0.25)
        free = [(int(r), int(c)) for r, c in np.argwhere(~grid.blocked)]
        for a in free:
            for b in free:
                if a == b:
                    continue
                pairs += 1
                los = line_of_sight(grid, a, b)
                exact = segment_is_free(grid, a, b)
                unsafe += los and not exact
                rejected_free += exact and not los
                asym += los != line_of_sight(grid, b, a)
    return {"pairs": pairs, "accepted_but_blocked": unsafe,
            "rejected_but_clear": rejected_free, "asymmetric": asym}


def counterexample() -> dict:
    cex = find_counterexample()
    return {"rows": ["".join("@" if b else "." for b in row) for row in cex["grid"].blocked],
            "start": cex["start"], "goal": cex["goal"], "theta_path": cex["theta_path"],
            "theta_length": round(cex["theta_len"], 4), "optimal_length": round(cex["opt_len"], 4),
            "gap_pct": round(cex["gap_pct"], 2), "hits": cex["n_hits"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/thetastar"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": SEED, "visibility": visibility_gap(out), "los_geometry": los_geometry(),
               "counterexample": counterexample()}
    text = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
