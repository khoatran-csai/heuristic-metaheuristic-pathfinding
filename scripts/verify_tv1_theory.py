"""Empirical checks backing the TV1 theory document (A* on MovingAI grids).

Run from anywhere:  python scripts/verify_tv1_theory.py
"""
import heapq
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.env.grid_map import GridMap2D, SQRT2  # noqa: E402
from src.planners.astar import AStarPlanner  # noqa: E402

EPS = 1e-9
DIRS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]


def dijkstra_all(gm: GridMap2D, src):
    dist = {src: 0.0}
    pq = [(0.0, src)]
    done = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        for v, c in gm.get_neighbors(u):
            nd = d + c
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def check_lemma1_exact_on_empty_grid(n=25):
    gm = GridMap2D(np.zeros((n, n), dtype=bool), allow_corner_cutting=False)
    goal = (n // 3, n // 2)
    dist = dijkstra_all(gm, goal)
    worst = max(abs(dist[(r, c)] - GridMap2D.octile_distance((r, c), goal))
                for r in range(n) for c in range(n))
    print(f"[L1] empty {n}x{n}: max |dijkstra - octile| = {worst:.2e}")


def octile_array(h, w, goal):
    rr, cc = np.indices((h, w))
    dr = np.abs(rr - goal[0])
    dc = np.abs(cc - goal[1])
    return np.maximum(dr, dc) + (SQRT2 - 1.0) * np.minimum(dr, dc)


def check_lemma2_consistency(gm: GridMap2D, goals):
    free = ~gm.grid
    H, W = free.shape
    n_edges = 0
    worst = -math.inf
    for goal in goals:
        h = octile_array(H, W, goal)
        for dr, dc, c in DIRS:
            # u = (r, c), v = (r+dr, c+dc); build valid-edge mask over u.
            r0, r1 = max(0, -dr), H - max(0, dr)
            c0, c1 = max(0, -dc), W - max(0, dc)
            fu = free[r0:r1, c0:c1]
            fv = free[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            mask = fu & fv
            if dr != 0 and dc != 0:  # no corner cutting
                mask &= free[r0 + dr:r1 + dr, c0:c1] & free[r0:r1, c0 + dc:c1 + dc]
            hu = h[r0:r1, c0:c1][mask]
            hv = h[r0 + dr:r1 + dr, c0 + dc:c1 + dc][mask]
            if hu.size:
                worst = max(worst, float(np.max(hu - (c + hv))))
                n_edges += hu.size
    return n_edges, worst


class ZeroHeuristicAStar(AStarPlanner):
    """h = 0 -> Dijkstra (baseline for heuristic effect)."""

    def _heuristic(self, u, goal):
        return 0.0


def main():
    check_lemma1_exact_on_empty_grid()
    maps = sorted((REPO_ROOT / "data" / "movingai" / "room").glob("*.map")) + \
        sorted((REPO_ROOT / "data" / "movingai" / "random").glob("*.map"))
    rng = np.random.default_rng(42)
    print("\nmap | |V| | arcs | cons.edges checked | max(h(u)-c-h(v)) | "
          "scen ok/total | max|A*-ref| | f-monotone | dup-exp | A* exp | Dijkstra exp")
    for mf in maps:
        gm = GridMap2D.from_movingai_file(mf, allow_corner_cutting=False)
        scens = GridMap2D.load_movingai_scenarios(mf.with_name(mf.name + ".scen"))
        n_free = int((~gm.grid).sum())
        n_arcs = sum(len(gm.get_neighbors((r, c)))
                     for r in range(gm.height) for c in range(gm.width)
                     if not gm.grid[r, c])

        # Lemma 2 on 3 random goals from scenarios.
        goals = [scens[i].goal for i in rng.choice(len(scens), 3, replace=False)]
        n_edges, worst_cons = check_lemma2_consistency(gm, goals)

        # Theorem: optimal cost on 50 scenarios spread over buckets.
        idxs = np.linspace(0, len(scens) - 1, 50).astype(int)
        astar = AStarPlanner(gm)
        ok = 0
        worst_ref = 0.0
        adm_viol = 0
        for i in idxs:
            e = scens[i]
            res = astar.plan(e.start, e.goal)
            if res.success:
                worst_ref = max(worst_ref, abs(res.cost - e.optimal_length))
                # MovingAI .scen files round optimal lengths to 6 significant digits.
                tol = 5e-6 * e.optimal_length + EPS
                ok += abs(res.cost - e.optimal_length) <= tol
                if GridMap2D.octile_distance(e.start, e.goal) > res.cost + EPS:
                    adm_viol += 1

        # Corollary: g = g* at expansion and popped f non-decreasing (1 long query).
        e = scens[int(idxs[-5])]
        res = astar.plan(e.start, e.goal)
        gstar = dijkstra_all(gm, e.start)
        fseq = [gstar[v] + GridMap2D.octile_distance(v, e.goal) for v in res.visited_nodes]
        monotone = all(b >= a - EPS for a, b in zip(fseq, fseq[1:]))
        dup = len(res.visited_nodes) - len(set(res.visited_nodes))
        dij = ZeroHeuristicAStar(gm, name="Dijkstra").plan(e.start, e.goal)

        print(f"{mf.name} | {n_free} | {n_arcs} | {n_edges} | {worst_cons:+.2e} | "
              f"{ok}/{len(idxs)} (adm.viol={adm_viol}) | {worst_ref:.1e} | {monotone} | {dup} | "
              f"{res.expanded_nodes} | {dij.expanded_nodes} (cost diff {abs(dij.cost - res.cost):.1e})")


if __name__ == "__main__":
    t = time.perf_counter()
    main()
    print(f"\nTotal: {time.perf_counter() - t:.1f}s")
