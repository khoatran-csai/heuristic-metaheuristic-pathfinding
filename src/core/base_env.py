from abc import ABC, abstractmethod
from typing import Any


class BaseEnvironment(ABC):
    """Abstract environment contract for 2D grid maps and 3D UAV terrains."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return workspace dimension (e.g., 2 for GridMap2D, 3 for Terrain3DEnv)."""

    @abstractmethod
    def is_valid(self, state: Any) -> bool:
        """Return True if state lies within bounds and is obstacle-free."""

    @abstractmethod
    def is_collision_free(self, state_a: Any, state_b: Any) -> bool:
        """Return True if the straight segment from state_a to state_b is collision-free."""

    @abstractmethod
    def distance(self, state_a: Any, state_b: Any) -> float:
        """Return Euclidean distance between two states."""
