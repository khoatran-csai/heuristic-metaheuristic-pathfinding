import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from src.core.types import GridCoord
from src.env.grid_map import GridMap2D
from src.env.terrain_3d import Terrain3DEnv
from src.planners import create_planner
from src.utils.metrics import compute_optimality_gap
from src.utils.result_io import save_plan_result
from src.utils.visualizer import plot_2d_result, plot_3d_uav_result, print_terminal_summary


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Topic 4 Benchmark Runner: Metaheuristics vs Heuristic Search"
    )
    parser.add_argument(
        "--planner",
        type=str,
        default="astar",
        choices=["astar", "thetastar", "aco", "hybrid_aco", "ga", "spso_3d"],
        help="Planner key to execute.",
    )
    parser.add_argument(
        "--map",
        type=str,
        default="data/movingai/sample/sample_room.map",
        help="Path to MovingAI .map file (2D planners).",
    )
    parser.add_argument(
        "--scen",
        type=str,
        default=None,
        help="Optional MovingAI .scen file to select a benchmark query.",
    )
    parser.add_argument(
        "--scen-idx",
        type=int,
        default=0,
        help="Zero-based index into --scen entries.",
    )
    parser.add_argument(
        "--start",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        default=None,
        help="Start cell (row col) for 2D grids.",
    )
    parser.add_argument(
        "--goal",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        default=None,
        help="Goal cell (row col) for 2D grids.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stochastic planners.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--allow-corner-cutting",
        action="store_true",
        help="Allow diagonal movement across obstacle corners (default: strict MovingAI).",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Print ASCII grid visualization in terminal.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Display interactive matplotlib plot.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save matplotlib visualization figure to the given file path.",
    )
    parser.add_argument('--terrain-seed', type=int, default=42,
                        help='Fixed terrain seed, independent of the optimizer --seed.')
    parser.add_argument('--terrain-size', type=int, default=100)
    parser.add_argument('--dem', type=str, help='Optional .npy DEM for SPSO.')
    parser.add_argument('--start-3d', type=float, nargs=3, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--goal-3d', type=float, nargs=3, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--save-result', type=str, help='Save SPSO result and context as strict JSON.')
    return parser.parse_args()


def _resolve_2d_query(
    args: argparse.Namespace,
) -> Tuple[GridCoord, GridCoord, float | None]:
    if args.scen is not None:
        scenarios = GridMap2D.load_movingai_scenarios(args.scen)
        if not (0 <= args.scen_idx < len(scenarios)):
            raise IndexError(
                f"scen-idx {args.scen_idx} out of range (0..{len(scenarios) - 1})."
            )
        entry = scenarios[args.scen_idx]
        return entry.start, entry.goal, entry.optimal_length

    start: GridCoord = tuple(args.start) if args.start is not None else (2, 2)  # type: ignore[assignment]
    goal: GridCoord = tuple(args.goal) if args.goal is not None else (29, 29)  # type: ignore[assignment]
    return start, goal, None


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    planner_cfg = cfg.get("planners", {}).get(args.planner, {})

    if args.planner == "spso_3d":
        env_options = {key: planner_cfg[key] for key in
                       ['h_min', 'h_max', 'uav_diameter', 'danger_distance'] if key in planner_cfg}
        terrain = (Terrain3DEnv.from_npy(args.dem, **env_options) if args.dem else
                   Terrain3DEnv.create_synthetic_terrain(size=args.terrain_size,
                                                         seed=args.terrain_seed, **env_options))
        planner = create_planner("spso_3d", env=terrain, config=planner_cfg)
        def endpoint(fraction):
            x, y = terrain.max_x*fraction, terrain.max_y*fraction
            return (x, y, terrain.get_elevation(x, y) + (terrain.h_min+terrain.h_max)/2)
        start_3d = tuple(args.start_3d) if args.start_3d else endpoint(.1)
        goal_3d = tuple(args.goal_3d) if args.goal_3d else endpoint(.9)
        result = planner.plan(start_3d, goal_3d, seed=args.seed)
        print(f'{result.planner_name}: success={result.success}, F={result.cost:.6f}, '
              f'evals={result.function_evals}, runtime={result.runtime_sec:.3f}s')
        if 'error' in result.metadata:
            print(result.metadata['error'])
        if args.save_result:
            save_plan_result(result, args.save_result, optimizer_seed=args.seed,
                             terrain_seed=args.terrain_seed if not args.dem else None,
                             dem=args.dem, config=planner_cfg,
                             start=start_3d, goal=goal_3d)
        if args.visualize or args.save_plot:
            plot_3d_uav_result(
                terrain,
                result,
                start_3d,
                goal_3d,
                save_path=args.save_plot,
                show=args.visualize,
            )
        if not result.success:
            raise SystemExit(2)
        return

    env_cfg = cfg.get("environment", {})
    allow_corner_cutting = args.allow_corner_cutting or bool(
        env_cfg.get("allow_corner_cutting", False)
    )
    grid_map = GridMap2D.from_movingai_file(
        args.map, allow_corner_cutting=allow_corner_cutting
    )
    start, goal, ref_optimal = _resolve_2d_query(args)

    planner = create_planner(args.planner, env=grid_map, config=planner_cfg)
    result = planner.plan(start, goal, seed=args.seed)

    print_terminal_summary(grid_map, result, start, goal, show_ascii=args.ascii)
    if ref_optimal is not None and result.success:
        gap = compute_optimality_gap(result.cost, ref_optimal)
        print(f"Scenario Ref Optimal : {ref_optimal:.4f} | Gap: {gap:+.4f}%")

    if args.visualize or args.save_plot:
        plot_2d_result(
            grid_map,
            result,
            start,
            goal,
            save_path=args.save_plot,
            show=args.visualize,
        )


if __name__ == "__main__":
    main()
