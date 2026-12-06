import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np

from src.core.types import GridCoord, PlanResult, Point3D
from src.env.grid_map import GridMap2D
from src.env.terrain_3d import Terrain3DEnv


def _render_ascii_grid(
    grid_map: GridMap2D,
    result: PlanResult,
    start: GridCoord,
    goal: GridCoord,
) -> str:
    """Build an ASCII representation of obstacles, visited cells, and final path."""
    canvas = [
        ["@" if grid_map.grid[r, c] else "." for c in range(grid_map.width)]
        for r in range(grid_map.height)
    ]

    for r, c in result.visited_nodes:
        if canvas[r][c] == ".":
            canvas[r][c] = ":"

    for r, c in result.path:
        if grid_map.in_bounds((r, c)):
            canvas[r][c] = "*"

    sr, sc = start
    gr, gc = goal
    canvas[sr][sc] = "S"
    canvas[gr][gc] = "G"

    return "\n".join(" ".join(row) for row in canvas)


def print_terminal_summary(
    grid_map: GridMap2D,
    result: PlanResult,
    start: GridCoord,
    goal: GridCoord,
    show_ascii: bool = True,
) -> None:
    """Print formatted execution metrics and optional ASCII grid preview."""
    status = "SUCCESS" if result.success else "FAILED"
    print("=" * 64)
    print(f"Planner        : {result.planner_name}")
    print(f"Status         : {status}")
    print(f"Map Size       : {grid_map.height} x {grid_map.width} (corner_cutting={grid_map.allow_corner_cutting})")
    print(f"Query          : start={start} -> goal={goal}")
    print(f"Path Cost      : {result.cost:.4f}")
    print(f"Path Waypoints : {len(result.path)}")
    print(f"Expanded Nodes : {result.expanded_nodes}")
    print(f"Function Evals : {result.function_evals}")
    print(f"Runtime        : {result.runtime_sec * 1000.0:.3f} ms")
    print(f"Peak Memory    : {result.peak_memory_mb:.4f} MB")
    if "error" in result.metadata:
        print(f"Error          : {result.metadata['error']}")
    print("=" * 64)

    if show_ascii:
        if grid_map.height <= 64 and grid_map.width <= 80:
            print("Legend: '@' wall | '.' free | ':' expanded | '*' path | 'S' start | 'G' goal")
            print(_render_ascii_grid(grid_map, result, start, goal))
        else:
            print(
                f"[ASCII preview skipped: map {grid_map.height}x{grid_map.width} exceeds 64x80 terminal limit]"
            )


def plot_2d_result(
    grid_map: GridMap2D,
    result: PlanResult,
    start: GridCoord,
    goal: GridCoord,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> None:
    """Visualize 2D occupancy grid, explored nodes, and planned path via matplotlib."""
    if not show and "matplotlib.pyplot" not in sys.modules:
        import matplotlib

        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    # Cell encoding: 0 = free, 1 = obstacle, 2 = expanded/visited.
    display = np.zeros((grid_map.height, grid_map.width), dtype=int)
    display[grid_map.grid] = 1
    for r, c in result.visited_nodes:
        if not grid_map.grid[r, c]:
            display[r, c] = 2

    cmap = ListedColormap(["#f8fafc", "#1e293b", "#bfdbfe"])

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(display, cmap=cmap, origin="upper", interpolation="nearest", vmin=0, vmax=2)

    if result.success and result.path:
        rows = [pt[0] for pt in result.path]
        cols = [pt[1] for pt in result.path]
        ax.plot(cols, rows, color="#dc2626", linewidth=2.2, label="Planned Path", zorder=3)

    ax.scatter(start[1], start[0], c="#16a34a", s=110, marker="o", edgecolors="white", label="Start", zorder=4)
    ax.scatter(goal[1], goal[0], c="#f59e0b", s=140, marker="*", edgecolors="black", label="Goal", zorder=4)

    status = "Success" if result.success else "Failed"
    ax.set_title(
        f"{result.planner_name} ({status}) | Cost: {result.cost:.3f} | "
        f"Expanded: {result.expanded_nodes} | Time: {result.runtime_sec * 1000.0:.2f} ms",
        fontsize=11,
        pad=10,
    )
    ax.set_xlabel("Column (x)")
    ax.set_ylabel("Row (y)")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)

    if show:
        plt.show()

    plt.close(fig)


def plot_3d_uav_result(
    terrain_env: Terrain3DEnv,
    result: PlanResult,
    start: Point3D,
    goal: Point3D,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> None:
    """Plot 3D DEM terrain surface and UAV flight trajectory (Extension helper)."""
    if not show and "matplotlib.pyplot" not in sys.modules:
        import matplotlib

        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    xs = np.arange(terrain_env.cols) * terrain_env.resolution
    ys = np.arange(terrain_env.rows) * terrain_env.resolution
    grid_x, grid_y = np.meshgrid(xs, ys)
    ax.plot_surface(grid_x, grid_y, terrain_env.dem_matrix, cmap="terrain", alpha=0.75)

    # Infinite-height cylinders are clipped for display only, not for collision checks.
    from matplotlib.lines import Line2D

    display_top = float(terrain_env.dem_matrix.max() + terrain_env.h_max)
    bottom = float(terrain_env.dem_matrix.min())
    theta = np.linspace(0, 2*np.pi, 60)
    for threat in terrain_env.threats:
        top = min(threat.height, display_top)
        if top <= bottom:
            continue
        radius = threat.radius + terrain_env.uav_diameter
        angles, heights = np.meshgrid(theta, [bottom, top])
        ax.plot_surface(threat.center_x + radius*np.cos(angles),
                        threat.center_y + radius*np.sin(angles), heights,
                        color="#ef4444", alpha=.25, shade=False)
        for level in [bottom, top]:
            ax.plot(threat.center_x + radius*np.cos(theta),
                    threat.center_y + radius*np.sin(theta), level,
                    color="#dc2626", linewidth=.8)
        danger_radius = radius + terrain_env.danger_distance
        ax.plot(threat.center_x + danger_radius*np.cos(theta),
                threat.center_y + danger_radius*np.sin(theta), top,
                color="#f59e0b", linestyle="--", linewidth=.9)
    if result.success and result.path:
        px = [p[0] for p in result.path]
        py = [p[1] for p in result.path]
        pz = [p[2] for p in result.path]
        ax.plot(px, py, pz, color="#2563eb", linewidth=2.5, marker="o", markersize=3, label=result.planner_name)

    ax.scatter(*start, color="green", s=80, label="Start")
    ax.scatter(*goal, color="gold", s=100, marker="*", label="Goal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Absolute altitude Z")
    ax.set_xlim(0, terrain_env.max_x)
    ax.set_ylim(0, terrain_env.max_y)
    ax.set_box_aspect((1, 1, .65))
    ax.view_init(elev=35, azim=-65)
    status = f"F = {result.cost:.2f}" if result.success else "No feasible path"
    ax.set_title(f"{result.planner_name} | {status}")
    handles, labels = ax.get_legend_handles_labels()
    if terrain_env.threats:
        handles.extend([Line2D([0], [0], color="#dc2626", lw=5, alpha=.5),
                        Line2D([0], [0], color="#f59e0b", ls="--")])
        labels.extend(["No-fly cylinder (R + D)", "Danger boundary (R + D + S)"])
    ax.legend(handles, labels, loc="upper left", fontsize=8)
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)

    if show:
        plt.show()

    plt.close(fig)
