"""Generate TV1 theory figures for Chapters 2 and 4 of the LaTeX report.

Outputs (300 DPI PNG):
  - outputs/tv1_figures/fig1_corner_cutting.png
  - outputs/tv1_figures/fig2_astar_vs_dijkstra.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "outputs" / "tv1_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))

from src.core.types import GridCoord  # noqa: E402
from src.env.grid_map import GridMap2D  # noqa: E402
from src.planners.astar import AStarPlanner  # noqa: E402


class DijkstraPlanner(AStarPlanner):
    """Dijkstra baseline (A* with h(u) == 0)."""

    def _heuristic(self, u: GridCoord, goal: GridCoord) -> float:
        del u, goal
        return 0.0


def _draw_grid_base(ax: plt.Axes, rows: int, cols: int, obstacles: set[tuple[int, int]]) -> None:
    for r in range(rows):
        for c in range(cols):
            is_wall = (r, c) in obstacles
            face = "#334155" if is_wall else "#f8fafc"
            rect = patches.Rectangle(
                (c - 0.5, r - 0.5),
                1.0,
                1.0,
                facecolor=face,
                edgecolor="#94a3b8",
                linewidth=1.0,
                hatch="///" if is_wall else None,
            )
            ax.add_patch(rect)
            if is_wall:
                ax.text(
                    c,
                    r,
                    "Wall",
                    ha="center",
                    va="center",
                    color="#f8fafc",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#334155", edgecolor="none", alpha=0.85),
                )
    ax.set_xlim(-0.55, cols - 0.45)
    ax.set_ylim(rows - 0.45, -0.55)
    ax.set_aspect("equal")
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels([f"c={i}" for i in range(cols)], fontsize=8.5, color="#475569")
    ax.set_yticklabels([f"r={i}" for i in range(rows)], fontsize=8.5, color="#475569")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def generate_fig1_corner_cutting() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): 8-connected move costs on open 3x3 grid
    _draw_grid_base(ax1, 3, 3, set())
    ax1.set_title("(a) Chuyển động 8 hướng và trọng số cạnh", fontsize=11, fontweight="bold", pad=12, color="#0f172a")

    cx, cy = 1.0, 1.0
    cardinal = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    diagonal = [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    for dr, dc in cardinal:
        ax1.annotate(
            "",
            xy=(cx + dc * 0.86, cy + dr * 0.86),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2.0, mutation_scale=13),
            zorder=3,
        )
        lx, ly = cx + dc * 0.56, cy + dr * 0.56
        offset_x = 0.14 if dr != 0 else 0.0
        offset_y = -0.14 if dc != 0 else 0.0
        ax1.text(
            lx + offset_x,
            ly + offset_y,
            "1",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#bfdbfe", lw=0.8),
            zorder=4,
        )

    for dr, dc in diagonal:
        ax1.annotate(
            "",
            xy=(cx + dc * 0.86, cy + dr * 0.86),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color="#0d9488", lw=2.0, mutation_scale=13),
            zorder=3,
        )
        ax1.text(
            cx + dc * 0.60,
            cy + dr * 0.60,
            r"$\sqrt{2}$",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#99f6e4", lw=0.8),
            zorder=4,
        )

    ax1.scatter([cx], [cy], s=190, color="#0f172a", zorder=5)
    ax1.text(cx, cy, "u", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=6)

    # Panel (b): Strict no-corner-cutting rule
    obstacles = {(0, 1), (1, 2)}
    _draw_grid_base(ax2, 3, 3, obstacles)
    ax2.set_title("(b) Quy tắc cấm cắt góc (allow_corner_cutting=False)", fontsize=11, fontweight="bold", pad=12, color="#0f172a")

    valid_moves = [(0, -1), (1, 0), (1, -1)]
    blocked_moves = [(-1, -1), (-1, 1), (1, 1)]

    for dr, dc in valid_moves:
        ax2.annotate(
            "",
            xy=(cx + dc * 0.86, cy + dr * 0.86),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color="#16a34a", lw=2.2, mutation_scale=13),
            zorder=3,
        )

    for dr, dc in blocked_moves:
        ax2.annotate(
            "",
            xy=(cx + dc * 0.86, cy + dr * 0.86),
            xytext=(cx, cy),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#dc2626",
                lw=2.0,
                linestyle="--",
                mutation_scale=12,
            ),
            zorder=3,
        )
        mx, my = cx + dc * 0.50, cy + dr * 0.50
        ax2.text(
            mx,
            my,
            "×",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="#dc2626",
            bbox=dict(boxstyle="circle,pad=0.05", facecolor="white", edgecolor="#fecaca", lw=0.8),
            zorder=5,
        )

    ax2.scatter([cx], [cy], s=190, color="#0f172a", zorder=6)
    ax2.text(cx, cy, "u", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=7)

    legend_handles = [
        patches.Patch(color="#2563eb", label="Bước thẳng (c = 1)"),
        patches.Patch(color="#0d9488", label=r"Bước chéo (c = $\sqrt{2}$)"),
        patches.Patch(color="#16a34a", label="Hợp lệ (không cắt góc)"),
        patches.Patch(color="#dc2626", label="Bị chặn khi tắt cắt góc"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.02),
    )

    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.98])
    out_path = FIG_DIR / "fig1_corner_cutting.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _render_search_panel(
    ax: plt.Axes,
    grid: np.ndarray,
    visited: list[GridCoord],
    path: list[GridCoord],
    start: GridCoord,
    goal: GridCoord,
    title: str,
) -> None:
    h, w = grid.shape
    img = np.ones((h, w, 3), dtype=float)
    img[:, :] = np.array([0.973, 0.980, 0.988])  # free background
    img[grid] = np.array([0.16, 0.21, 0.28])  # walls

    if visited:
        vr = np.fromiter((p[0] for p in visited), dtype=int)
        vc = np.fromiter((p[1] for p in visited), dtype=int)
        img[vr, vc] = np.array([0.38, 0.65, 0.98])  # expanded region

    ax.imshow(img, interpolation="nearest", origin="upper")

    if path:
        pr = [p[0] for p in path]
        pc = [p[1] for p in path]
        ax.plot(pc, pr, color="#dc2626", linewidth=1.8, label="Đường đi tối ưu", zorder=4)

    ax.scatter([start[1]], [start[0]], s=55, color="#16a34a", edgecolor="white", linewidth=0.8, zorder=5, label="Start")
    ax.scatter([goal[1]], [goal[0]], s=95, marker="*", color="#facc15", edgecolor="#0f172a", linewidth=0.6, zorder=6, label="Goal")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8, color="#0f172a")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(0.8)


def generate_fig2_astar_vs_dijkstra() -> Path:
    map_path = REPO_ROOT / "data" / "movingai" / "random" / "random512-10-0.map"
    scen_path = REPO_ROOT / "data" / "movingai" / "random" / "random512-10-0.map.scen"

    grid_map = GridMap2D.from_movingai_file(map_path, allow_corner_cutting=False)
    scenarios = GridMap2D.load_movingai_scenarios(scen_path)
    entry = scenarios[-1]

    dijkstra_res = DijkstraPlanner(grid_map, name="Dijkstra").plan(entry.start, entry.goal)
    astar_res = AStarPlanner(grid_map, name="A*").plan(entry.start, entry.goal)

    assert dijkstra_res.success and astar_res.success
    assert abs(dijkstra_res.cost - astar_res.cost) < 1e-6

    ratio = dijkstra_res.expanded_nodes / astar_res.expanded_nodes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    _render_search_panel(
        ax1,
        grid_map.grid,
        dijkstra_res.visited_nodes,
        dijkstra_res.path,
        entry.start,
        entry.goal,
        f"Dijkstra (h = 0)\nMở rộng: {dijkstra_res.expanded_nodes:,} đỉnh | Chi phí: {dijkstra_res.cost:.2f}",
    )
    _render_search_panel(
        ax2,
        grid_map.grid,
        astar_res.visited_nodes,
        astar_res.path,
        entry.start,
        entry.goal,
        f"A* (Octile) — Giảm {ratio:.2f}× số đỉnh mở rộng\nMở rộng: {astar_res.expanded_nodes:,} đỉnh | Chi phí: {astar_res.cost:.2f}",
    )

    legend_handles = [
        patches.Patch(facecolor="#293647", edgecolor="#475569", label="Vật cản"),
        patches.Patch(facecolor="#61a6fa", edgecolor="#3b82f6", label="Vùng đỉnh đã mở rộng (CLOSED)"),
        plt.Line2D([0], [0], color="#dc2626", lw=2.0, label="Đường đi tối ưu"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#16a34a", markersize=7.5, label="Điểm xuất phát (Start)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#facc15", markeredgecolor="#0f172a", markersize=10, label="Điểm đích (Goal)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.3,
        bbox_to_anchor=(0.5, 0.015),
    )

    fig.suptitle(
        f"random512-10-0.map — Start {entry.start} → Goal {entry.goal}",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.075, 1.0, 0.94])
    out_path = FIG_DIR / "fig2_astar_vs_dijkstra.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    print(
        f"Generated {out_path.name}: Dijkstra={dijkstra_res.expanded_nodes} "
        f"({dijkstra_res.runtime_sec*1000:.1f}ms), A*={astar_res.expanded_nodes} "
        f"({astar_res.runtime_sec*1000:.1f}ms), ratio={ratio:.2f}x, cost={astar_res.cost:.4f}"
    )
    return out_path


if __name__ == "__main__":
    p1 = generate_fig1_corner_cutting()
    print(f"Generated {p1.name}")
    generate_fig2_astar_vs_dijkstra()
