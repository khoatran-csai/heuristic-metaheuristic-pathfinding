import time
import tracemalloc
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from .base_env import BaseEnvironment
from .types import PlanResult


class BasePlanner(ABC):
    """Abstract base planner enforcing a unified execution and profiling contract."""

    def __init__(
        self,
        env: BaseEnvironment,
        name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.env = env
        self.name = name
        self.config = config if config is not None else {}

    def plan(self, start: Any, goal: Any, seed: Optional[int] = None) -> PlanResult:
        """Validate endpoints, profile runtime/memory, and delegate to _solve()."""
        if not self.env.is_valid(start):
            return PlanResult(
                planner_name=self.name,
                success=False,
                metadata={"error": f"Invalid or blocked start state: {start}"},
            )
        if not self.env.is_valid(goal):
            return PlanResult(
                planner_name=self.name,
                success=False,
                metadata={"error": f"Invalid or blocked goal state: {goal}"},
            )

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        t_start = time.perf_counter()
        try:
            result = self._solve(start, goal, seed=seed)
        finally:
            runtime_sec = time.perf_counter() - t_start
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()

        result.runtime_sec = runtime_sec
        result.peak_memory_mb = peak_bytes / (1024.0 * 1024.0)
        return result

    @abstractmethod
    def _solve(self, start: Any, goal: Any, seed: Optional[int] = None) -> PlanResult:
        """Run the concrete planning algorithm and return a populated PlanResult."""
