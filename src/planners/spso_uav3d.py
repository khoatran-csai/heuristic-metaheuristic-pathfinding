from typing import Any, Dict, List, Optional

import numpy as np

from src.core.base_planner import BasePlanner
from src.core.types import PlanResult, Point3D
from src.env.terrain_3d import Terrain3DEnv


class SPSOUAV3DPlanner(BasePlanner):
    """Spherical Vector-based PSO for 3D UAV path planning (Phung & Ha, ASOC 2021)."""

    def __init__(
        self,
        env: Terrain3DEnv,
        name: str = "SPSO-3D",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(env, Terrain3DEnv):
            raise TypeError("SPSOUAV3DPlanner requires a Terrain3DEnv environment.")
        super().__init__(env=env, name=name, config=config)

        self.n_particles = int(self.config.get("n_particles", 50))
        self.n_iterations = int(self.config.get("n_iterations", 200))
        self.n_waypoints = int(self.config.get("n_waypoints", 10))
        self.w = float(self.config.get("w", 0.729))
        self.c1 = float(self.config.get("c1", 1.494))
        self.c2 = float(self.config.get("c2", 1.494))
        self.phi_max_rad = np.deg2rad(float(self.config.get("phi_max_deg", 45.0)))
        self.psi_max_rad = np.deg2rad(float(self.config.get("psi_max_deg", 45.0)))
        self.weights = dict(
            self.config.get(
                "weights",
                {"length": 5.0, "threat": 100.0, "altitude": 10.0, "smoothness": 1.0},
            )
        )

    @staticmethod
    def spherical_to_cartesian(
        start: Point3D, goal: Point3D, spherical_vec: np.ndarray
    ) -> List[Point3D]:
        """Convert N spherical segments (rho_i, psi_i, phi_i) to 3D Cartesian waypoints."""
        # TODO (Member 5 - SPSO 3D): Follow Eqs. (13)-(14) in Phung & Ha (ASOC 2021):
        #   Given spherical_vec of shape (N, 3) = [rho, elevation psi, azimuth phi]:
        #   dx_i = rho_i * cos(psi_i) * cos(phi_i)
        #   dy_i = rho_i * cos(psi_i) * sin(phi_i)
        #   dz_i = rho_i * sin(psi_i)
        #   Accumulate from start and append goal as the final waypoint.
        raise NotImplementedError("TODO (Member 5): Implement spherical_to_cartesian().")

    def _evaluate_cost(self, path: List[Point3D]) -> float:
        """Multi-component UAV objective: F = b1*F1(len) + b2*F2(threat) + b3*F3(alt) + b4*F4(smooth)."""
        # TODO (Member 5 - SPSO 3D): Combine the 4 cost terms from Phung & Ha (2021):
        #   F1: total Euclidean path length
        #   F2: threat & terrain collision penalty via env.compute_segment_threat_cost()
        #   F3: altitude deviation cost keeping relative height within [h_min, h_max]
        #   F4: smoothness cost penalizing turning angle Delta_phi and climbing angle Delta_psi
        raise NotImplementedError("TODO (Member 5): Implement multi-component _evaluate_cost().")

    def _solve(
        self, start: Point3D, goal: Point3D, seed: Optional[int] = None
    ) -> PlanResult:
        rng = np.random.default_rng(seed)
        # TODO (Member 5 - SPSO 3D): Implement standard PSO loop in spherical space:
        #   1. Initialize particle positions X in [rho_min..rho_max, -psi_max..psi_max, -phi_max..phi_max]
        #      and velocities V = 0.
        #   2. Evaluate each particle's Cartesian path via _evaluate_cost(), track pbest and gbest.
        #   3. Update V = w*V + c1*r1*(pbest - X) + c2*r2*(gbest - X), clamp X to bounds.
        #   4. Return PlanResult with gbest Cartesian path, function_evals, and convergence_history.
        del start, goal, rng
        raise NotImplementedError(
            "TODO (Member 5): Implement SPSO 3D swarm optimization in SPSOUAV3DPlanner._solve()."
        )
