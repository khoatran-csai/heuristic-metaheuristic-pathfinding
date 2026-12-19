import heapq
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.core.base_planner import BasePlanner
from src.core.types import GridCoord, PlanResult
from src.env.grid_map import GridMap2D


class ACOPlanner(BasePlanner):
    """Ant Colony Optimization (MMAS / ACS style) planner on a 2D occupancy grid."""

    def __init__(
        self,
        env: GridMap2D,
        name: str = "ACO",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(env, GridMap2D):
            raise TypeError("ACOPlanner requires a GridMap2D environment.")
        super().__init__(env=env, name=name, config=config)

        self.n_ants = int(self.config.get("n_ants", 30))
        self.n_iterations = int(self.config.get("n_iterations", 100))
        self.max_steps = int(self.config.get("max_steps", 500))
        self.alpha = float(self.config.get("alpha", 1.0))
        self.beta = float(self.config.get("beta", 2.0))
        self.rho = float(self.config.get("rho", 0.1))
        self.tau_min = float(self.config.get("tau_min", 0.01))
        self.tau_max = float(self.config.get("tau_max", 10.0))
        self.q0 = float(self.config.get("q0", 0.2))

    def _init_pheromone_grid(self) -> np.ndarray:
        """Initialize uniform pheromone intensity tau_max across free cells."""
        assert isinstance(self.env, GridMap2D)
        pheromone = np.full((self.env.height, self.env.width), self.tau_max, dtype=float)
        pheromone[self.env.grid] = 0.0
        return pheromone

    def _compute_heuristic_visibility(self, goal: GridCoord) -> np.ndarray:
        """Compute static heuristic attractiveness eta(cell) = 1 / (dist(cell, goal) + eps)."""
        assert isinstance(self.env, GridMap2D)
        rows, cols = np.indices((self.env.height, self.env.width))
        dist = np.maximum(np.abs(rows - goal[0]), np.abs(cols - goal[1])) + (
            np.sqrt(2.0) - 1.0
        ) * np.minimum(np.abs(rows - goal[0]), np.abs(cols - goal[1]))
        eta = 1.0 / (dist + 1.0)
        eta[self.env.grid] = 0.0
        return eta

    def _select_next_node(
        self,
        current: GridCoord,
        neighbors: List[Tuple[GridCoord, float]],
        pheromone: np.ndarray,
        eta: np.ndarray,
        rng: np.random.Generator,
    ) -> GridCoord:
        """Select next grid neighbor using ACS pseudo-random proportional rule."""
        w = []
        for neighbor, cost in neighbors:
            desirability = (pheromone[neighbor] ** self.alpha) * ((eta[neighbor] / cost) ** self.beta)
            w.append(desirability)

        w = np.asarray(w, dtype=float)
        total = float(np.sum(w))
        if not np.isfinite(total) or total <= 0.0:
            return neighbors[int(rng.integers(len(neighbors)))][0]

        if rng.random() < self.q0:
            next_index = np.argmax(w)
        else:
            probabilities = w / total
            next_index = rng.choice(len(neighbors), p=probabilities)

        return neighbors[next_index][0]

    def _construct_ant_path(
        self,
        start: GridCoord,
        goal: GridCoord,
        pheromone: np.ndarray,
        eta: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[List[GridCoord], float]:
        """Walk one ant and backtrack when a tabu branch becomes a dead end."""
        if start == goal:
            return [start], 0.0

        path = [start]
        stack: List[Tuple[GridCoord, float]] = [(start, 0.0)]
        visited = {start}
        total_cost = 0.0

        for _ in range(self.max_steps):
            current = stack[-1][0]
            if current == goal:
                return path.copy(), total_cost

            valid_neighbors = [
                (neighbor, cost)
                for neighbor, cost in self.env.get_neighbors(current)
                if neighbor not in visited
            ]

            if valid_neighbors:
                next_node = self._select_next_node(
                    current, valid_neighbors, pheromone, eta, rng
                )
                step_cost = dict(valid_neighbors)[next_node]
                total_cost += step_cost
                stack.append((next_node, step_cost))
                path.append(next_node)
                visited.add(next_node)
                continue

            if len(stack) == 1:
                break

            _, backtracked_cost = stack.pop()
            visited.remove(path.pop())
            total_cost -= backtracked_cost

        return [], float("inf")

    def _update_pheromones(
        self,
        pheromone: np.ndarray,
        best_iter_path: List[GridCoord],
        best_iter_cost: float,
        global_best_path: List[GridCoord],
        global_best_cost: float,
    ) -> None:
        """Evaporate pheromone by (1 - rho), deposit along best path, and clamp [tau_min, tau_max]."""
        assert isinstance(self.env, GridMap2D)
        free_mask = ~self.env.grid

        pheromone[free_mask] *= (1.0 - self.rho)

        # MMAS-style best-so-far reinforcement is less prone to losing a good
        # route than replacing pheromone evidence with the latest iteration path.
        deposit_path = global_best_path if global_best_cost < float("inf") else best_iter_path
        deposit_cost = global_best_cost if global_best_cost < float("inf") else best_iter_cost
        if deposit_cost > 0.0 and deposit_cost < float("inf"):
            delta_tau = 1.0 / deposit_cost
            for cell in deposit_path:
                if self.env.is_valid(cell):
                    pheromone[cell] += delta_tau

        np.clip(
            pheromone,
            self.tau_min,
            self.tau_max,
            out=pheromone,
            where=free_mask,
        )

    def _solve(
        self, start: GridCoord, goal: GridCoord, seed: Optional[int] = None
    ) -> PlanResult:
        assert isinstance(self.env, GridMap2D)
        if start == goal:
            return PlanResult(
                planner_name=self.name,
                success=True,
                path=[start],
                cost=0.0,
                function_evals=0,
                convergence_history=[0.0],
            )

        rng = np.random.default_rng(seed)
        pheromone = self._init_pheromone_grid()
        eta = self._compute_heuristic_visibility(goal)

        global_best_path: List[GridCoord] = []
        global_best_cost = float("inf")
        convergence_history: List[float] = []
        function_evals = 0
        visited_seen = set()
        visited_nodes: List[GridCoord] = []

        for _ in range(self.n_iterations):
            best_iter_path: List[GridCoord] = []
            best_iter_cost = float("inf")

            for _ in range(self.n_ants):
                path, cost = self._construct_ant_path(start, goal, pheromone, eta, rng)
                function_evals += 1
                if path:
                    for cell in path:
                        if cell not in visited_seen:
                            visited_seen.add(cell)
                            visited_nodes.append(cell)

                if cost < best_iter_cost:
                    best_iter_cost = cost
                    best_iter_path = path

                if cost < global_best_cost:
                    global_best_cost = cost
                    global_best_path = path

            convergence_history.append(global_best_cost)
            self._update_pheromones(pheromone, best_iter_path, best_iter_cost, global_best_path, global_best_cost)

        return PlanResult(
            planner_name=self.name,
            success=global_best_cost < float("inf"),
            path=global_best_path,
            cost=global_best_cost,
            convergence_history=convergence_history,
            function_evals=function_evals,
            expanded_nodes=len(visited_nodes),
            visited_nodes=visited_nodes,
        )


class HybridAStarACOPlanner(ACOPlanner):
    """Extension: ACO guided by an A* distance potential / warm-start pheromone trail."""

    def __init__(
        self,
        env: GridMap2D,
        name: str = "Hybrid-A*-ACO",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(env=env, name=name, config=config)

    def _compute_heuristic_visibility(self, goal: GridCoord) -> np.ndarray:
        """Compute A*-informed visibility (or Dijkstra distance-to-goal map) to avoid traps."""
        assert isinstance(self.env, GridMap2D)
        distances = np.full(
            (self.env.height, self.env.width),
            float("inf"),
            dtype=float,
        )
        distances[goal] = 0.0
        open_heap: List[Tuple[float, GridCoord]] = [(0.0, goal)]

        while open_heap:
            distance, current = heapq.heappop(open_heap)
            if distance != distances[current]:
                continue

            for neighbor, step_cost in self.env.get_neighbors(current):
                tentative = distance + step_cost
                if tentative < distances[neighbor]:
                    distances[neighbor] = tentative
                    heapq.heappush(open_heap, (tentative, neighbor))

        eta = np.zeros((self.env.height, self.env.width), dtype=float)
        reachable = np.isfinite(distances)
        eta[reachable] = 1.0 / (distances[reachable] + 1.0)
        eta[self.env.grid] = 0.0
        return eta
