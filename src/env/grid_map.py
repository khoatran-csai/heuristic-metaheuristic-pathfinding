import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np

from src.core.base_env import BaseEnvironment
from src.core.types import GridCoord

from .line_of_sight import has_line_of_sight

SQRT2 = math.sqrt(2.0)
PASSABLE_CHARS = {".", "G"}

_CARDINAL_DIRS: Tuple[GridCoord, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAGONAL_DIRS: Tuple[GridCoord, ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))


@dataclass(frozen=True)
class ScenarioEntry:
    """Single MovingAI .scen benchmark query (stored in col/row in file)."""

    bucket: int
    map_name: str
    width: int
    height: int
    start_col: int
    start_row: int
    goal_col: int
    goal_row: int
    optimal_length: float

    @property
    def start(self) -> GridCoord:
        """Return start coordinate in internal (row, col) indexing."""
        return (self.start_row, self.start_col)

    @property
    def goal(self) -> GridCoord:
        """Return goal coordinate in internal (row, col) indexing."""
        return (self.goal_row, self.goal_col)


class GridMap2D(BaseEnvironment):
    """2D 8-connected occupancy grid supporting MovingAI benchmarks."""

    def __init__(self, grid: np.ndarray, allow_corner_cutting: bool = False) -> None:
        if grid.ndim != 2:
            raise ValueError(f"Expected 2D grid array, got shape {grid.shape}")
        # Boolean occupancy grid: True = blocked obstacle, False = passable cell.
        self.grid = np.asarray(grid, dtype=bool)
        self.allow_corner_cutting = allow_corner_cutting
        self.height, self.width = self.grid.shape

    @property
    def dimension(self) -> int:
        return 2

    def in_bounds(self, coord: GridCoord) -> bool:
        """Return True if (row, col) lies within grid dimensions."""
        r, c = coord
        return 0 <= r < self.height and 0 <= c < self.width

    def is_valid(self, state: GridCoord) -> bool:
        """Return True if cell is inside bounds and passable."""
        r, c = state
        return self.in_bounds(state) and not bool(self.grid[r, c])

    def is_collision_free(self, state_a: GridCoord, state_b: GridCoord) -> bool:
        """Check straight-line visibility between two grid cells."""
        return has_line_of_sight(self, state_a, state_b)

    def distance(self, state_a: GridCoord, state_b: GridCoord) -> float:
        """Return Euclidean distance between two grid coordinates."""
        return math.hypot(state_a[0] - state_b[0], state_a[1] - state_b[1])

    @staticmethod
    def octile_distance(state_a: GridCoord, state_b: GridCoord) -> float:
        """Admissible & consistent heuristic for 8-connected uniform grids."""
        dr = abs(state_a[0] - state_b[0])
        dc = abs(state_a[1] - state_b[1])
        return max(dr, dc) + (SQRT2 - 1.0) * min(dr, dc)

    def get_neighbors(self, coord: GridCoord) -> List[Tuple[GridCoord, float]]:
        """Return reachable 8-connected neighbors and step costs."""
        r, c = coord
        neighbors: List[Tuple[GridCoord, float]] = []

        for dr, dc in _CARDINAL_DIRS:
            nxt = (r + dr, c + dc)
            if self.is_valid(nxt):
                neighbors.append((nxt, 1.0))

        for dr, dc in _DIAGONAL_DIRS:
            nxt = (r + dr, c + dc)
            if not self.is_valid(nxt):
                continue
            # MovingAI standard forbids cutting diagonally across obstacle corners.
            if not self.allow_corner_cutting:
                if not (self.is_valid((r + dr, c)) and self.is_valid((r, c + dc))):
                    continue
            neighbors.append((nxt, SQRT2))

        return neighbors

    @classmethod
    def from_movingai_file(
        cls, filepath: Union[str, Path], allow_corner_cutting: bool = False
    ) -> "GridMap2D":
        """Load a standard MovingAI .map file into a GridMap2D instance."""
        path = Path(filepath)
        lines = path.read_text(encoding="utf-8").splitlines()

        height = None
        width = None
        map_start_idx = None

        for idx, raw_line in enumerate(lines):
            line = raw_line.strip()
            if line.startswith("height "):
                height = int(line.split()[1])
            elif line.startswith("width "):
                width = int(line.split()[1])
            elif line == "map":
                map_start_idx = idx + 1
                break

        if height is None or width is None or map_start_idx is None:
            raise ValueError(f"Malformed MovingAI map header in {path}")

        raw_rows = [row.strip() for row in lines[map_start_idx:] if row.strip()]
        if len(raw_rows) != height:
            raise ValueError(
                f"Expected {height} map rows in {path}, found {len(raw_rows)}"
            )

        grid = np.zeros((height, width), dtype=bool)
        for r, row_str in enumerate(raw_rows):
            if len(row_str) != width:
                raise ValueError(
                    f"Row {r} in {path} has width {len(row_str)}, expected {width}"
                )
            for c, ch in enumerate(row_str):
                grid[r, c] = ch not in PASSABLE_CHARS

        return cls(grid=grid, allow_corner_cutting=allow_corner_cutting)

    @staticmethod
    def load_movingai_scenarios(scen_filepath: Union[str, Path]) -> List[ScenarioEntry]:
        """Parse a MovingAI .scen file (version 1) into ScenarioEntry objects."""
        path = Path(scen_filepath)
        entries: List[ScenarioEntry] = []

        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("version"):
                continue
            parts = line.split()
            if len(parts) < 9:
                raise ValueError(f"Malformed scenario line in {path}: {line}")
            entries.append(
                ScenarioEntry(
                    bucket=int(parts[0]),
                    map_name=parts[1],
                    width=int(parts[2]),
                    height=int(parts[3]),
                    start_col=int(parts[4]),
                    start_row=int(parts[5]),
                    goal_col=int(parts[6]),
                    goal_row=int(parts[7]),
                    optimal_length=float(parts[8]),
                )
            )
        return entries
