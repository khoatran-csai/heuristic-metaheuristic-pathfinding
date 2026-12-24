"""DEM geometry written for this project; model and sources: docs/spso-model.md."""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from src.core.base_env import BaseEnvironment
from src.core.types import Point3D


@dataclass(frozen=True)
class ThreatZone:
    """Vertical cylinder extending up to an absolute altitude (inclusive)."""

    center_x: float
    center_y: float
    radius: float
    height: float = float("inf")

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.center_x, self.center_y, self.radius)):
            raise ValueError("Threat center and radius must be finite.")
        if self.radius < 0 or math.isnan(self.height) or self.height == -math.inf:
            raise ValueError("Invalid threat radius or ceiling.")


class Terrain3DEnv(BaseEnvironment):
    """Bilinear DEM and cylindrical threats, in a common unit of length."""

    def __init__(
        self, dem_matrix: np.ndarray, resolution: float = 1.0,
        h_min: float = 10.0, h_max: float = 150.0,
        threats: Optional[List[ThreatZone]] = None,
        uav_diameter: float = 1.0, danger_distance: float = 10.0,
    ) -> None:
        dem = np.asarray(dem_matrix, dtype=float)
        if dem.ndim != 2 or min(dem.shape) < 2 or not np.isfinite(dem).all():
            raise ValueError("DEM must be finite and at least 2 x 2.")
        if not all(math.isfinite(v) for v in (resolution, h_min, h_max, uav_diameter, danger_distance)):
            raise ValueError("Terrain parameters must be finite.")
        if resolution <= 0 or not 0 <= h_min <= h_max or min(uav_diameter, danger_distance) < 0:
            raise ValueError("Invalid resolution, altitude limits or safety margins.")
        self.dem_matrix = dem.copy()
        self.rows, self.cols = dem.shape
        self.resolution, self.h_min, self.h_max = resolution, h_min, h_max
        self.threats = list(threats or [])
        self.uav_diameter, self.danger_distance = uav_diameter, danger_distance
        self.max_x = (self.cols - 1) * resolution
        self.max_y = (self.rows - 1) * resolution

    @property
    def dimension(self) -> int:
        return 3

    def elevations(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Vectorized bilinear interpolation (clipped only for diagnostic queries)."""
        gx = np.clip(np.asarray(x) / self.resolution, 0, self.cols - 1)
        gy = np.clip(np.asarray(y) / self.resolution, 0, self.rows - 1)
        x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
        x1, y1 = np.minimum(x0 + 1, self.cols - 1), np.minimum(y0 + 1, self.rows - 1)
        dx, dy = gx - x0, gy - y0
        z = self.dem_matrix
        return ((1-dx)*(1-dy)*z[y0, x0] + dx*(1-dy)*z[y0, x1]
                + (1-dx)*dy*z[y1, x0] + dx*dy*z[y1, x1])

    def get_elevation(self, x: float, y: float) -> float:
        return float(self.elevations(x, y))

    def is_valid(self, state: Point3D) -> bool:
        p = np.asarray(state, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            return False
        x, y, z = p
        if not (0 <= x <= self.max_x and 0 <= y <= self.max_y):
            return False
        if not self.h_min - 1e-9 <= z - self.get_elevation(x, y) <= self.h_max + 1e-9:
            return False
        return all(z > t.height or math.hypot(x-t.center_x, y-t.center_y)
                   > t.radius + self.uav_diameter for t in self.threats)

    def distance(self, state_a: Point3D, state_b: Point3D) -> float:
        return math.dist(state_a, state_b)

    def clearance_ranges(self, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact min/max of z-Z(x,y) on each leg of a path inside the DEM.

        Split at grid lines. Clearance on each cell interval is quadratic, so
        endpoints and an interior stationary point exhaust its extrema.
        """
        points = np.asarray(path, dtype=float)
        return self.leg_clearances(points[:-1], np.diff(points, axis=0))

    def leg_clearances(self, a: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """clearance_ranges for any batch of legs a -> a + delta, both (L, 3)."""
        count = len(a)
        owners = [np.arange(count), np.arange(count)]
        cuts = [np.zeros(count), np.ones(count)]
        for axis, maximum in ((0, self.max_x), (1, self.max_y)):
            p, d = a[:, axis], delta[:, axis]
            lo = np.maximum(0., np.minimum(p, p + d))
            hi = np.minimum(maximum, np.maximum(p, p + d))
            first = np.floor(lo / self.resolution) + 1
            lines = np.maximum(np.ceil(hi / self.resolution) - first, 0).astype(int)
            lines[np.abs(d) <= 1e-14] = 0
            who = np.repeat(np.arange(count), lines)
            step = np.arange(len(who)) - np.repeat(np.cumsum(lines) - lines, lines)
            t = ((first[who] + step) * self.resolution - p[who]) / d[who]
            inside = (t > 0) & (t < 1)
            owners.append(who[inside])
            cuts.append(t[inside])
        owner, t = np.concatenate(owners), np.concatenate(cuts)
        order = np.lexsort((t, owner))
        owner, t = owner[order], t[order]
        # Consecutive cuts of the same leg bound one cell interval.
        same = owner[:-1] == owner[1:]
        t0, t1, owner = t[:-1][same], t[1:][same], owner[:-1][same]

        def heights(t: np.ndarray) -> np.ndarray:
            q = a[owner] + t[:, None] * delta[owner]
            return q[:, 2] - self.elevations(q[:, 0], q[:, 1])

        f0, fm, f1 = heights(t0), heights((t0 + t1) / 2), heights(t1)
        qa = 2 * (f0 + f1 - 2 * fm)
        qb = f1 - f0 - qa
        u = np.divide(-qb, 2 * qa, out=np.zeros_like(qb), where=np.abs(qa) > 1e-12)
        interior = (u > 0) & (u < 1) & (np.abs(qa) > 1e-12)
        extremum = (qa * u + qb) * u + f0
        lows, highs = np.minimum(f0, f1), np.maximum(f0, f1)
        lows = np.where(interior, np.minimum(lows, extremum), lows)
        highs = np.where(interior, np.maximum(highs, extremum), highs)
        minima, maxima = np.full(len(a), np.inf), np.full(len(a), -np.inf)
        np.minimum.at(minima, owner, lows)
        np.maximum.at(maxima, owner, highs)
        return minima, maxima

    def threat_distances(self, path: np.ndarray, threat: ThreatZone) -> np.ndarray:
        """Min projected distance per leg, restricted to z <= cylinder ceiling."""
        points = np.asarray(path, dtype=float)
        return self.leg_threat_distances(points[:-1], points[1:], threat)

    @staticmethod
    def leg_threat_distances(a: np.ndarray, b: np.ndarray, threat: ThreatZone) -> np.ndarray:
        """threat_distances for any batch of legs a -> b, both (L, 3)."""
        delta = b - a
        lo, hi = np.zeros(len(a)), np.ones(len(a))
        active = np.minimum(a[:, 2], b[:, 2]) <= threat.height
        if math.isfinite(threat.height):
            dz = delta[:, 2]
            crossing = np.divide(threat.height - a[:, 2], dz,
                                 out=np.zeros(len(a)), where=dz != 0)
            lo = np.where(dz < 0, np.maximum(lo, crossing), lo)
            hi = np.where(dz > 0, np.minimum(hi, crossing), hi)
        xy = a[:, :2] - [threat.center_x, threat.center_y]
        length2 = np.sum(delta[:, :2] ** 2, axis=1)
        t = np.divide(-np.sum(xy * delta[:, :2], axis=1), length2,
                      out=np.zeros(len(a)), where=length2 > 0)
        t = np.minimum(np.maximum(t, lo), hi)
        distances = np.linalg.norm(xy + t[:, None] * delta[:, :2], axis=1)
        return np.where(active, distances, np.inf)

    def is_collision_free(self, state_a: Point3D, state_b: Point3D) -> bool:
        if not self.is_valid(state_a) or not self.is_valid(state_b):
            return False
        path = np.array([state_a, state_b], dtype=float)
        low, high = self.clearance_ranges(path)
        if low[0] < self.h_min - 1e-9 or high[0] > self.h_max + 1e-9:
            return False
        return all(self.threat_distances(path, t)[0] > t.radius + self.uav_diameter
                   for t in self.threats)

    def compute_segment_threat_cost(self, state_a: Point3D, state_b: Point3D) -> float:
        """F2 per leg: piecewise distance penalty; see docs/spso-model.md."""
        path = np.array([state_a, state_b], dtype=float)
        if path.shape != (2, 3) or not np.isfinite(path).all():
            return math.inf
        total = 0.
        for threat in self.threats:
            distance = self.threat_distances(path, threat)[0]
            collision = threat.radius + self.uav_diameter
            if distance <= collision:
                return math.inf
            total += max(0., collision + self.danger_distance - distance)
        return total

    @classmethod
    def from_npy(cls, filepath: Union[str, Path], resolution: float = 1.,
                 h_min: float = 10., h_max: float = 150.,
                 threats: Optional[List[ThreatZone]] = None, **kwargs) -> "Terrain3DEnv":
        return cls(np.load(filepath, allow_pickle=False), resolution, h_min, h_max, threats, **kwargs)

    @classmethod
    def create_synthetic_terrain(cls, size: int = 100, seed: int = 42, **kwargs) -> "Terrain3DEnv":
        if size < 4:
            raise ValueError("Synthetic terrain size must be >= 4.")
        rng = np.random.default_rng(seed)
        grid_x, grid_y = np.meshgrid(np.arange(size), np.arange(size))
        dem = np.zeros((size, size))
        for _ in range(8):
            cx, cy = rng.uniform(.15 * size, .85 * size, 2)
            amp, sigma = rng.uniform(10., 30.), rng.uniform(.08 * size, .18 * size)
            dem += amp * np.exp(-((grid_x-cx)**2 + (grid_y-cy)**2) / (2*sigma**2))
        defaults = dict(h_min=10., h_max=100., threats=[
            ThreatZone(size*.40, size*.45, size*.06),
            ThreatZone(size*.65, size*.60, size*.07),
        ], danger_distance=size*.05)
        defaults.update(kwargs)
        return cls(dem, **defaults)
