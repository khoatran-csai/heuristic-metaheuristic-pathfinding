from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Union

GridCoord = Tuple[int, int]  # (row, col)
Point2D = Tuple[float, float]  # (x, y)
Point3D = Tuple[float, float, float]  # (x, y, z)
State = Union[GridCoord, Point2D, Point3D]


@dataclass
class PlanResult:
    """Standardized result container returned by every planner."""

    planner_name: str
    success: bool
    path: List[Any] = field(default_factory=list)
    cost: float = float("inf")
    runtime_sec: float = 0.0
    peak_memory_mb: float = 0.0
    expanded_nodes: int = 0
    function_evals: int = 0
    visited_nodes: List[Any] = field(default_factory=list)
    convergence_history: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
