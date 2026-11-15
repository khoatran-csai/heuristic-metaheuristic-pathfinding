import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from src.core.base_env import BaseEnvironment
from src.core.types import Point3D


@dataclass(frozen=True)
class ThreatZone:
    """Cylindrical no-fly / radar threat zone in 3D airspace."""

    center_x: float
    center_y: float
    radius: float
    height: float = float("inf")


class Terrain3DEnv(BaseEnvironment):
    """3D Digital Elevation Model (DEM) environment for UAV path planning (SPSO)."""

    def __init__(
        self,
        dem_matrix: np.ndarray,
        resolution: float = 1.0,
        h_min: float = 10.0,
        h_max: float = 150.0,
        threats: Optional[List[ThreatZone]] = None,
    ) -> None:
        if dem_matrix.ndim != 2:
            raise ValueError(f"Expected 2D DEM elevation matrix, got {dem_matrix.shape}")
        self.dem_matrix = np.asarray(dem_matrix, dtype=float)
        self.rows, self.cols = self.dem_matrix.shape
        self.resolution = resolution
        self.h_min = h_min
        self.h_max = h_max
        self.threats = threats if threats is not None else []

        self.max_x = (self.cols - 1) * self.resolution
        self.max_y = (self.rows - 1) * self.resolution

    @property
    def dimension(self) -> int:
        return 3

    def get_elevation(self, x: float, y: float) -> float:
        """Return terrain ground elevation Z(x, y) via bilinear interpolation."""
        gx = np.clip(x / self.resolution, 0.0, self.cols - 1)
        gy = np.clip(y / self.resolution, 0.0, self.rows - 1)

        x0 = int(math.floor(gx))
        y0 = int(math.floor(gy))
        x1 = min(x0 + 1, self.cols - 1)
        y1 = min(y0 + 1, self.rows - 1)

        dx = gx - x0
        dy = gy - y0

        z00 = self.dem_matrix[y0, x0]
        z10 = self.dem_matrix[y0, x1]
        z01 = self.dem_matrix[y1, x0]
        z11 = self.dem_matrix[y1, x1]

        return float(
            (1 - dx) * (1 - dy) * z00
            + dx * (1 - dy) * z10
            + (1 - dx) * dy * z01
            + dx * dy * z11
        )

    def is_valid(self, state: Point3D) -> bool:
        """Check workspace bounds, terrain clearance [h_min, h_max], and threat cylinders."""
        x, y, z = state
        if not (0.0 <= x <= self.max_x and 0.0 <= y <= self.max_y):
            return False

        ground_z = self.get_elevation(x, y)
        rel_alt = z - ground_z
        if rel_alt < self.h_min or rel_alt > self.h_max:
            return False

        for threat in self.threats:
            if z <= threat.height:
                if math.hypot(x - threat.center_x, y - threat.center_y) <= threat.radius:
                    return False
        return True

    def distance(self, state_a: Point3D, state_b: Point3D) -> float:
        """Return 3D Euclidean distance between two waypoints."""
        return math.sqrt(
            (state_a[0] - state_b[0]) ** 2
            + (state_a[1] - state_b[1]) ** 2
            + (state_a[2] - state_b[2]) ** 2
        )

    def is_collision_free(self, state_a: Point3D, state_b: Point3D) -> bool:
        """Check whether the 3D flight segment avoids terrain and threat zones."""
        # TODO (Member 5 - SPSO 3D Extension): Sample points along segment [state_a, state_b]
        #   and verify every sampled point satisfies self.is_valid(...) (or check exact
        #   line-cylinder distance to each ThreatZone per Phung & Ha, ASOC 2021).
        raise NotImplementedError(
            "TODO (Member 5): Implement 3D segment collision checking in Terrain3DEnv."
        )

    def compute_segment_threat_cost(self, state_a: Point3D, state_b: Point3D) -> float:
        """Compute continuous threat violation penalty F_3 for segment (state_a, state_b)."""
        # TODO (Member 5 - SPSO 3D Extension): Implement threat distance penalty (Eq. 9-10
        #   in Phung & Ha 2021) using UAV safety radius + threat danger zone D.
        raise NotImplementedError(
            "TODO (Member 5): Implement compute_segment_threat_cost()."
        )

    @classmethod
    def from_npy(
        cls,
        filepath: Union[str, Path],
        resolution: float = 1.0,
        h_min: float = 10.0,
        h_max: float = 150.0,
        threats: Optional[List[ThreatZone]] = None,
    ) -> "Terrain3DEnv":
        """Load a 2D DEM elevation matrix saved as .npy."""
        dem = np.load(filepath)
        return cls(
            dem_matrix=dem,
            resolution=resolution,
            h_min=h_min,
            h_max=h_max,
            threats=threats,
        )

    @classmethod
    def create_synthetic_terrain(
        cls, size: int = 100, seed: int = 42
    ) -> "Terrain3DEnv":
        """Generate a synthetic Gaussian-peaks mountainous terrain for local testing."""
        rng = np.random.default_rng(seed)
        xs = np.linspace(0, size - 1, size)
        ys = np.linspace(0, size - 1, size)
        grid_x, grid_y = np.meshgrid(xs, ys)

        dem = np.zeros((size, size), dtype=float)
        for _ in range(8):
            cx = rng.uniform(15.0, size - 15.0)
            cy = rng.uniform(15.0, size - 15.0)
            amp = rng.uniform(40.0, 120.0)
            sigma = rng.uniform(8.0, 18.0)
            dem += amp * np.exp(-(((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / (2 * sigma**2)))

        threats = [
            ThreatZone(center_x=size * 0.35, center_y=size * 0.45, radius=8.0, height=180.0),
            ThreatZone(center_x=size * 0.65, center_y=size * 0.55, radius=10.0, height=180.0),
        ]
        return cls(dem_matrix=dem, resolution=1.0, h_min=10.0, h_max=150.0, threats=threats)
