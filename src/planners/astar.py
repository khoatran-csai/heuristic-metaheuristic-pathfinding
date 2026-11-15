import heapq
from itertools import count
from typing import Any, Dict, List, Optional, Set, Tuple

from src.core.base_planner import BasePlanner
from src.core.types import GridCoord, PlanResult
from src.env.grid_map import GridMap2D


class AStarPlanner(BasePlanner):
    """8-connected A* planner using the admissible & consistent Octile heuristic."""

    def __init__(
        self,
        env: GridMap2D,
        name: str = "A*",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(env, GridMap2D):
            raise TypeError("AStarPlanner requires a GridMap2D environment.")
        super().__init__(env=env, name=name, config=config)

    def _heuristic(self, u: GridCoord, goal: GridCoord) -> float:
        """Octile distance heuristic for 8-connected grid movement."""
        return GridMap2D.octile_distance(u, goal)

    def _update_vertex(
        self,
        u: GridCoord,
        v: GridCoord,
        step_cost: float,
        goal: GridCoord,
        g_score: Dict[GridCoord, float],
        parent: Dict[GridCoord, Optional[GridCoord]],
        open_heap: List[Tuple[float, float, int, GridCoord]],
        counter: count,
    ) -> None:
        """Relax edge (u, v) and push improved f-score to the min-heap."""
        tentative_g = g_score[u] + step_cost
        if tentative_g < g_score.get(v, float("inf")):
            g_score[v] = tentative_g
            parent[v] = u
            h_val = self._heuristic(v, goal)
            # Break f-ties in favor of lower h_val (closer to goal).
            heapq.heappush(open_heap, (tentative_g + h_val, h_val, next(counter), v))

    @staticmethod
    def _reconstruct_path(
        parent: Dict[GridCoord, Optional[GridCoord]], goal: GridCoord
    ) -> List[GridCoord]:
        path: List[GridCoord] = []
        curr: Optional[GridCoord] = goal
        while curr is not None:
            path.append(curr)
            curr = parent[curr]
        path.reverse()
        return path

    def _solve(
        self, start: GridCoord, goal: GridCoord, seed: Optional[int] = None
    ) -> PlanResult:
        del seed  # Deterministic graph search.
        assert isinstance(self.env, GridMap2D)
        record_visited = bool(self.config.get("record_visited", True))

        if start == goal:
            return PlanResult(
                planner_name=self.name,
                success=True,
                path=[start],
                cost=0.0,
                expanded_nodes=0,
                visited_nodes=[start] if record_visited else [],
            )

        counter = count()
        h_start = self._heuristic(start, goal)
        open_heap: List[Tuple[float, float, int, GridCoord]] = [
            (h_start, h_start, next(counter), start)
        ]
        g_score: Dict[GridCoord, float] = {start: 0.0}
        parent: Dict[GridCoord, Optional[GridCoord]] = {start: None}
        closed: Set[GridCoord] = set()
        visited_nodes: List[GridCoord] = []

        while open_heap:
            _, _, _, u = heapq.heappop(open_heap)
            # Skip stale heap entries (consistent heuristic guarantees <= 1 expansion).
            if u in closed:
                continue

            closed.add(u)
            if record_visited:
                visited_nodes.append(u)

            if u == goal:
                path = self._reconstruct_path(parent, goal)
                return PlanResult(
                    planner_name=self.name,
                    success=True,
                    path=path,
                    cost=g_score[goal],
                    expanded_nodes=len(closed),
                    visited_nodes=visited_nodes,
                )

            for v, step_cost in self.env.get_neighbors(u):
                if v in closed:
                    continue
                self._update_vertex(
                    u, v, step_cost, goal, g_score, parent, open_heap, counter
                )

        return PlanResult(
            planner_name=self.name,
            success=False,
            expanded_nodes=len(closed),
            visited_nodes=visited_nodes,
        )
