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
        dist = np.hypot(rows - goal[0], cols - goal[1])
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
        # TODO (Member 3 - ACO): Compute transition desirability
        #   w(v) = (pheromone[v] ** self.alpha) * ((eta[v] / step_cost) ** self.beta)
        #   With probability q0 choose argmax w(v), else sample proportionally to w(v) / sum(w).
        w = []
        for neighbor, cost in neighbors:
            desirability = (pheromone[neighbor] ** self.alpha) * ((eta[neighbor] / cost) ** self.beta)
            w.append(desirability)

        w = np.array(w)

        if rng.random() < self.q0:
            next_index = np.argmax(w)
        else:
            probabilities = w / np.sum(w)
            next_index = rng.choice(len(neighbors), p=probabilities)

        return neighbors[next_index][0]
        # raise NotImplementedError("TODO (Member 3): Implement _select_next_node().")

    def _construct_ant_path(
        self,
        start: GridCoord,
        goal: GridCoord,
        pheromone: np.ndarray,
        eta: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[List[GridCoord], float]:
        """Walk one ant from start toward goal up to self.max_steps with tabu loop avoidance."""
        # TODO (Member 3 - ACO): Track visited cells (tabu set) to avoid cycles.
        #   If an ant gets trapped in a dead end, either backtrack or terminate early with inf cost.
        #   Return (path, total_cost) if goal is reached, else ([], float('inf')).
        path = [start]
        total_cost = 0.0
        current = start
        tabu_set = set()

        for step in range(self.max_steps):
            if current == goal:
                return path, total_cost

            neighbors = self.env.get_neighbors(current)
            valid_neighbors = [(neighbor, cost) for neighbor, cost in neighbors if neighbor not in tabu_set]

            if not valid_neighbors:
                return [], float("inf")

            next_node = self._select_next_node(current, valid_neighbors, pheromone, eta, rng)

            for neighbor, cost in valid_neighbors:
                if neighbor == next_node:
                    total_cost += cost
                    break

            path.append(next_node)
            tabu_set.add(next_node)
            current = next_node

        return [], float("inf")
        # raise NotImplementedError("TODO (Member 3): Implement _construct_ant_path().")

    def _update_pheromones(
        self,
        pheromone: np.ndarray,
        best_iter_path: List[GridCoord],
        best_iter_cost: float,
        global_best_path: List[GridCoord],
        global_best_cost: float,
    ) -> None:
        """Evaporate pheromone by (1 - rho), deposit along best path, and clamp [tau_min, tau_max]."""
        # TODO (Member 3 - ACO): Apply MMAS update (Stuetzle & Dorigo, IEEE TEC 2002):
        #   1. pheromone *= (1.0 - self.rho)
        #   2. Deposit delta_tau = 1.0 / best_cost along cells of best path
        #   3. Clamp free cells to [self.tau_min, self.tau_max] to guarantee convergence.
        pheromone *= (1.0 - self.rho)
        if best_iter_cost < float("inf"):
            delta_tau = 1.0 / best_iter_cost
            for cell in best_iter_path:
                pheromone[cell] += delta_tau

        np.clip(pheromone, self.tau_min, self.tau_max, out=pheromone)
        # raise NotImplementedError("TODO (Member 3): Implement _update_pheromones().")

    def _solve(
        self, start: GridCoord, goal: GridCoord, seed: Optional[int] = None
    ) -> PlanResult:
        rng = np.random.default_rng(seed)
        pheromone = self._init_pheromone_grid()
        eta = self._compute_heuristic_visibility(goal)

        global_best_path: List[GridCoord] = []
        global_best_cost = float("inf")
        convergence_history: List[float] = []
        function_evals = 0

        # TODO (Member 3 - ACO): Complete the iteration loop:
        #   For each iteration in range(self.n_iterations):
        #     - Construct self.n_ants paths via _construct_ant_path(...)
        #     - Track function_evals += 1 per ant evaluation
        #     - Update global_best_path / global_best_cost and convergence_history
        #     - Call _update_pheromones(...)
        for iteration in range(self.n_iterations):
            best_iter_path: List[GridCoord] = []
            best_iter_cost = float("inf")

            for ant in range(self.n_ants):
                path, cost = self._construct_ant_path(start, goal, pheromone, eta, rng)
                function_evals += 1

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
        )
        # raise NotImplementedError(
        #     "TODO (Member 3): Implement ACO main iteration loop in ACOPlanner._solve()."
        # )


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
        # TODO (Member 3 - Extension): Replace naive Euclidean visibility with obstacle-aware
        #   shortest-path potential from goal (or boost initial pheromone along A* path)
        #   so ants escape concave rooms/mazes much faster.
        return super()._compute_heuristic_visibility(goal)
        # raise NotImplementedError(
        #     "TODO (Member 3): Implement A*-guided heuristic visibility in HybridAStarACOPlanner."
        # )
