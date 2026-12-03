import heapq
from itertools import count
from typing import Any, Dict, List, Optional, Tuple

from src.core.types import GridCoord
from src.env.grid_map import GridMap2D
from src.env.line_of_sight import has_line_of_sight

from .astar import AStarPlanner


class ThetaStarPlanner(AStarPlanner):
    """Any-angle Theta* planner extending A* with parent Line-of-Sight checks."""

    def __init__(
        self,
        env: GridMap2D,
        name: str = "Theta*",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(env=env, name=name, config=config)

    def _heuristic(self, u: GridCoord, goal: GridCoord) -> float:
        """Euclidean distance heuristic (admissible for any-angle paths)."""
        return self.env.distance(u, goal)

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
        """Relax vertex v via parent[u] if visible (Path 2), else via u (Path 1)."""
        parent_u = parent[u]
        if parent_u is not None and has_line_of_sight(self.env, parent_u, v):
            tentative_g = g_score[parent_u] + self.env.distance(parent_u, v)
            candidate_parent = parent_u
        else:
            tentative_g = g_score[u] + step_cost
            candidate_parent = u

        if tentative_g < g_score.get(v, float("inf")):
            g_score[v] = tentative_g
            parent[v] = candidate_parent
            h_val = self._heuristic(v, goal)
            heapq.heappush(open_heap, (tentative_g + h_val, h_val, next(counter), v))
