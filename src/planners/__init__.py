from typing import Any, Dict, Optional, Type

from src.core.base_env import BaseEnvironment
from src.core.base_planner import BasePlanner

from .aco import ACOPlanner, HybridAStarACOPlanner
from .astar import AStarPlanner
from .ga import GAPlanner
from .spso_uav3d import SPSOUAV3DPlanner
from .thetastar import ThetaStarPlanner

PLANNER_REGISTRY: Dict[str, Type[BasePlanner]] = {
    "astar": AStarPlanner,
    "thetastar": ThetaStarPlanner,
    "aco": ACOPlanner,
    "hybrid_aco": HybridAStarACOPlanner,
    "ga": GAPlanner,
    "spso_3d": SPSOUAV3DPlanner,
}


def create_planner(
    planner_key: str,
    env: BaseEnvironment,
    config: Optional[Dict[str, Any]] = None,
) -> BasePlanner:
    """Instantiate a registered planner by key."""
    key = planner_key.lower()
    if key not in PLANNER_REGISTRY:
        available = ", ".join(sorted(PLANNER_REGISTRY.keys()))
        raise ValueError(f"Unknown planner '{planner_key}'. Available: {available}")
    planner_cls = PLANNER_REGISTRY[key]
    return planner_cls(env=env, config=config)


__all__ = [
    "ACOPlanner",
    "AStarPlanner",
    "GAPlanner",
    "HybridAStarACOPlanner",
    "PLANNER_REGISTRY",
    "SPSOUAV3DPlanner",
    "ThetaStarPlanner",
    "create_planner",
]
