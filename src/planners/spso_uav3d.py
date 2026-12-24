"""Independent spherical PSO implementation; assumptions: docs/spso-model.md."""
import math
from typing import Any, Dict, List, Optional

import numpy as np

from src.core.base_planner import BasePlanner
from src.core.types import PlanResult, Point3D
from src.env.terrain_3d import Terrain3DEnv


class SPSOUAV3DPlanner(BasePlanner):
    def __init__(self, env: Terrain3DEnv, name: str = "SPSO-3D",
                 config: Optional[Dict[str, Any]] = None) -> None:
        if not isinstance(env, Terrain3DEnv):
            raise TypeError("SPSOUAV3DPlanner requires Terrain3DEnv.")
        super().__init__(env, name, config)
        self.n_particles = int(self.config.get('n_particles', 50))
        self.n_iterations = int(self.config.get('n_iterations', 200))
        self.n_waypoints = int(self.config.get('n_waypoints', 10))
        self.w = float(self.config.get('w', .729))
        self.w_damp = float(self.config.get('w_damp', 1.))
        self.c1 = float(self.config.get('c1', 1.494))
        self.c2 = float(self.config.get('c2', 1.494))
        self.velocity_fraction = float(self.config.get('velocity_fraction', .2))
        self.phi_max_rad = np.deg2rad(float(self.config.get('phi_max_deg', 45)))
        self.psi_max_rad = np.deg2rad(float(self.config.get('psi_max_deg', 45)))
        self.climb_change_max_rad = np.deg2rad(float(self.config.get('climb_change_max_deg', 45)))
        self.weights = {'length': 5., 'threat': 100., 'altitude': 10., 'smoothness': 1.}
        self.weights.update(self.config.get('weights', {}))
        self.initialization = self.config.get('initialization', 'mixed')
        if self.initialization not in ('mixed', 'uniform'):
            raise ValueError('initialization must be mixed or uniform.')
        # Cartesian encoding is the plain-PSO baseline of the paper: same swarm
        # update, objective and budget, only the decision variables change.
        self.encoding = self.config.get('encoding', 'spherical')
        if self.encoding not in ('spherical', 'cartesian'):
            raise ValueError('encoding must be spherical or cartesian.')
        # 'terrain': the third coordinate is searched as height above ground, as
        # in the reference MATLAB code; paths are still returned in absolute z.
        self.altitude_frame = self.config.get('altitude_frame', 'absolute')
        if self.altitude_frame not in ('absolute', 'terrain'):
            raise ValueError('altitude_frame must be absolute or terrain.')
        numbers = [self.w, self.w_damp, self.c1, self.c2, self.velocity_fraction,
                   self.phi_max_rad, self.psi_max_rad, self.climb_change_max_rad, *self.weights.values()]
        if not all(np.isfinite(numbers)) or min(numbers) < 0:
            raise ValueError('PSO parameters must be finite and nonnegative.')
        if min(self.n_particles, self.n_waypoints) < 1 or self.n_iterations < 0:
            raise ValueError('Need particles/waypoints >= 1 and iterations >= 0.')
        if not 0 < self.psi_max_rad < math.pi/2 or not 0 < self.phi_max_rad <= math.pi:
            raise ValueError('Invalid climb or turn angle limit.')
        if not 0 < self.climb_change_max_rad <= math.pi or not 0 < self.velocity_fraction <= 1:
            raise ValueError('Invalid climb change or velocity fraction.')
        if self.weights['length'] <= 0:
            raise ValueError('Length weight must be positive.')

    @staticmethod
    def spherical_to_cartesian(start: Point3D, goal: Point3D,
                               spherical_vec: np.ndarray) -> List[Point3D]:
        """Elevation from XY, azimuth from +X; append the fixed goal without clipping."""
        vec = np.asarray(spherical_vec, dtype=float)
        if vec.ndim != 2 or vec.shape[1] != 3 or not np.isfinite(vec).all() or np.any(vec[:, 0] < 0):
            raise ValueError('Expected finite (N,3) spherical vectors with rho >= 0.')
        points = np.vstack((start, SPSOUAV3DPlanner._waypoints(start, vec), goal))
        return [tuple(map(float, p)) for p in points]

    @staticmethod
    def _waypoints(start: Point3D, vec: np.ndarray) -> np.ndarray:
        """Accumulate (..., N, 3) spherical vectors from start."""
        rho, psi, phi = np.moveaxis(vec, -1, 0)
        delta = np.stack((rho*np.cos(psi)*np.cos(phi),
                          rho*np.cos(psi)*np.sin(phi), rho*np.sin(psi)), axis=-1)
        return np.asarray(start) + np.cumsum(delta, axis=-2)

    def evaluate_path(self, path: List[Point3D]) -> Dict[str, Any]:
        """Return objective components, hard feasibility and normalized search violation.

        Violations guide infeasible particles only. `cost` is infinite whenever
        the flight is invalid, regardless of the configured objective weights.
        """
        p = np.asarray(path, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0 or not np.isfinite(p).all():
            return dict(feasible=False, violation=math.inf, cost=math.inf, components={})
        return self._assessment(self.evaluate_swarm(p[None]), 0)

    def evaluate_swarm(self, paths: np.ndarray) -> Dict[str, Any]:
        """Assess M finite paths of K points at once; every value is an array over paths."""
        p, env = np.asarray(paths, dtype=float), self.env
        m, k = p.shape[:2]
        h = p[..., 2] - env.elevations(p[..., 0], p[..., 1])
        f3 = np.abs(h - (env.h_min + env.h_max)/2).sum(axis=1)
        delta = np.diff(p, axis=1)
        lengths = np.linalg.norm(delta, axis=2)
        horizontal = np.linalg.norm(delta[..., :2], axis=2)
        scale = max(env.max_x, env.max_y, env.h_max, 1.)

        def total(values):
            return values.reshape(m, -1).sum(axis=1)

        violation = (total(np.maximum(-p[..., :2], 0)) + np.maximum(p[..., 0]-env.max_x, 0).sum(axis=1)
                     + np.maximum(p[..., 1]-env.max_y, 0).sum(axis=1)) / scale
        # A single point is checked as a zero-length leg.
        legs = p if k > 1 else np.repeat(p, 2, axis=1)
        a, b = legs[:, :-1].reshape(-1, 3), legs[:, 1:].reshape(-1, 3)
        low, high = env.leg_clearances(a, b-a)
        violation += (total(np.maximum(env.h_min-low-1e-9, 0)) + total(np.maximum(high-env.h_max-1e-9, 0))) / scale
        f2 = np.zeros(m)
        for threat in env.threats:
            d = env.leg_threat_distances(a, b, threat)
            collision = threat.radius + env.uav_diameter
            violation += total(np.where(d <= collision, (collision-d+1e-6)/scale, 0))
            f2 += total(np.maximum(collision+env.danger_distance-d, 0))
        pitch = np.arctan2(delta[..., 2], horizontal)
        u, v = delta[:, :-1, :2], delta[:, 1:, :2]
        turn = np.arctan2(np.abs(u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]), np.sum(u*v, axis=2))
        climb_change = np.abs(np.diff(pitch, axis=1))
        violation += (np.maximum(np.abs(pitch)-self.psi_max_rad-1e-10, 0).sum(axis=1)
                      + np.maximum(turn-self.phi_max_rad-1e-10, 0).sum(axis=1)
                      + np.maximum(climb_change-self.climb_change_max_rad-1e-10, 0).sum(axis=1)
                      + np.count_nonzero(horizontal <= 1e-10, axis=1))
        components = dict(length=lengths.sum(axis=1), threat=f2, altitude=f3,
                          smoothness=turn.sum(axis=1)+climb_change.sum(axis=1))
        weighted = sum(self.weights[name]*value for name, value in components.items())
        return dict(violation=violation, weighted=weighted, components=components,
                    cost=np.where(violation == 0., weighted, math.inf),
                    max_turn_deg=np.rad2deg(turn.max(axis=1, initial=0.)),
                    max_climb_deg=np.rad2deg(np.abs(pitch).max(axis=1, initial=0.)))

    @staticmethod
    def _assessment(swarm: Dict[str, Any], i: int) -> Dict[str, Any]:
        """Plain-Python view of one path of evaluate_swarm."""
        return dict(feasible=bool(swarm['violation'][i] == 0.), violation=float(swarm['violation'][i]),
                    cost=float(swarm['cost'][i]),
                    components={name: float(value[i]) for name, value in swarm['components'].items()},
                    max_turn_deg=float(swarm['max_turn_deg'][i]), max_climb_deg=float(swarm['max_climb_deg'][i]))

    def _evaluate_cost(self, path: List[Point3D]) -> float:
        return self.evaluate_path(path)['cost']

    def _to_frame(self, point: Point3D) -> Point3D:
        """Express an absolute point in the coordinates used by the search."""
        if self.altitude_frame == 'absolute':
            return point
        return (point[0], point[1], point[2]-self.env.get_elevation(point[0], point[1]))

    def _decode(self, start: Point3D, goal: Point3D, positions: np.ndarray) -> np.ndarray:
        """Map (M, N, 3) particles to (M, N+2, 3) absolute paths with exact endpoints."""
        inner = (self._waypoints(self._to_frame(start), positions) if self.encoding == 'spherical'
                 else positions.copy())
        if self.altitude_frame == 'terrain':
            inner[..., 2] += self.env.elevations(inner[..., 0], inner[..., 1])
        ends = np.broadcast_to(np.array([start, goal], dtype=float)[:, None, None], (2, len(positions), 1, 3))
        return np.concatenate((ends[0], inner, ends[1]), axis=1)

    def _bounds(self, start: Point3D, goal: Point3D):
        if self.encoding == 'cartesian':
            env = self.env
            low, high = ((0., 0.) if self.altitude_frame == 'terrain' else
                         (float(env.dem_matrix.min()), float(env.dem_matrix.max())))
            return (np.array([0., 0., low+env.h_min]), np.array([env.max_x, env.max_y, high+env.h_max]))
        direction = np.asarray(goal) - start
        heading = math.atan2(direction[1], direction[0])
        rho_max = float(self.config.get('rho_max', 2*math.dist(start, goal)/self.n_waypoints))
        if not math.isfinite(rho_max) or rho_max <= 1e-6:
            raise ValueError('rho_max must be finite and > 1e-6.')
        return (np.array([1e-6, -self.psi_max_rad, heading-self.phi_max_rad]),
                np.array([rho_max, self.psi_max_rad, heading+self.phi_max_rad]))

    def _initialize(self, start, goal, lower, upper, rng):
        positions = rng.uniform(lower, upper, (self.n_particles, self.n_waypoints, 3))
        if self.initialization == 'uniform':
            return positions
        # Half of the swarm uses random smooth bows about the direct route.
        # This is a documented initialization bias; no other planner is called.
        a, b = np.asarray(start), np.asarray(goal)
        direction = b-a
        lateral = np.array([-direction[1], direction[0], 0.])
        lateral /= max(np.linalg.norm(lateral), 1e-12)
        t = np.arange(1, self.n_waypoints+1) / (self.n_waypoints+1)
        for i in range(max(1, self.n_particles//2)):
            offset = np.zeros(3) if i == 0 else (lateral*rng.uniform(-.25, .25)*np.linalg.norm(direction)
                                               + [0, 0, rng.uniform(-10, 10)])
            guide = a + t[:, None]*direction + np.sin(np.pi*t)[:, None]*offset
            if self.encoding == 'cartesian':
                positions[i] = np.clip(guide, lower, upper)
                continue
            delta = np.diff(np.vstack((a, guide)), axis=0)
            rho = np.linalg.norm(delta, axis=1)
            psi = np.arctan2(delta[:, 2], np.linalg.norm(delta[:, :2], axis=1))
            phi = np.arctan2(delta[:, 1], delta[:, 0])
            # Unwrap to the interval around start->goal, including westward routes.
            heading = (lower[2]+upper[2])/2
            phi = heading + (phi-heading+np.pi) % (2*np.pi)-np.pi
            positions[i] = np.clip(np.column_stack((rho, psi, phi)), lower, upper)
        return positions

    def _solve(self, start: Point3D, goal: Point3D, seed: Optional[int] = None) -> PlanResult:
        if start == goal:
            assessment = self.evaluate_path([start])
            return PlanResult(self.name, True, path=[start], cost=assessment['cost'],
                              function_evals=1, convergence_history=[assessment['cost']], metadata=assessment)
        rng = np.random.default_rng(seed)
        frame_start, frame_goal = self._to_frame(start), self._to_frame(goal)
        lower, upper = self._bounds(frame_start, frame_goal)
        positions = self._initialize(frame_start, frame_goal, lower, upper, rng)
        velocities = np.zeros_like(positions)
        best = positions.copy()
        best_keys = [(math.inf, math.inf)] * self.n_particles
        global_key, global_position = (math.inf, math.inf), positions[0].copy()
        global_assessment = None
        history, violation_history = [], []
        vmax = self.velocity_fraction*(upper-lower)
        inertia = self.w
        for iteration in range(self.n_iterations+1):
            if iteration:
                r1, r2 = rng.random(positions.shape), rng.random(positions.shape)
                velocities = np.clip(inertia*velocities + self.c1*r1*(best-positions)
                                     + self.c2*r2*(global_position-positions), -vmax, vmax)
                candidate = positions+velocities
                velocities = np.where((candidate < lower) | (candidate > upper), -velocities, velocities)
                positions = np.clip(candidate, lower, upper)
                inertia *= self.w_damp
            swarm = self.evaluate_swarm(self._decode(start, goal, positions))
            for i in range(self.n_particles):
                # Feasible violation=0 beats every infeasible candidate.
                key = (float(swarm['violation'][i]), float(swarm['weighted'][i]))
                if key < best_keys[i]:
                    best_keys[i], best[i] = key, positions[i].copy()
                if key < global_key:
                    global_key, global_position = key, positions[i].copy()
                    global_assessment = self._assessment(swarm, i)
            history.append(global_key[1] if global_key[0] == 0 else math.inf)
            violation_history.append(global_key[0])
        path = [tuple(map(float, q)) for q in self._decode(start, goal, global_position[None])[0]]
        # Reuse the evaluated incumbent: don't spend an uncounted final evaluation.
        assessment = global_assessment
        success = assessment['feasible']
        metadata = dict(seed=seed, **assessment, violation_history=violation_history,
                        model='absolute-z/elevation-from-xy/v1')
        if not success:
            metadata.update(error='No feasible path within the fixed evaluation budget.', candidate_path=path)
        return PlanResult(self.name, success, path=path if success else [], cost=assessment['cost'],
                          function_evals=self.n_particles*(self.n_iterations+1),
                          convergence_history=history, metadata=metadata)
