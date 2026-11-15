from typing import TYPE_CHECKING

from src.core.types import GridCoord

if TYPE_CHECKING:
    from .grid_map import GridMap2D


def has_line_of_sight(grid_map: "GridMap2D", u: GridCoord, v: GridCoord) -> bool:
    """Return True if the straight line segment from u to v is obstacle-free.

    Used by Theta* (Path 2) to check whether parent(u) has direct visibility
    to neighbor v without touching any blocked cell.
    """
    if not grid_map.is_valid(u) or not grid_map.is_valid(v):
        return False
    if u == v:
        return True

    # TODO (Member 2 - Theta*): Implement grid line-of-sight traversal (Bresenham / supercover).
    # Suggested steps (Daniel et al., JAIR 2010, Algorithm 2):
    #   1. Walk integer grid coordinates from u=(r0, c0) to v=(r1, c1) using Bresenham error terms.
    #   2. Check every traversed cell with grid_map.is_valid(...).
    #   3. When moving diagonally on an exact grid corner (f == 0) and not grid_map.allow_corner_cutting,
    #      ensure both adjacent orthogonal cells are also passable so the line never grazes a wall corner.
    #   4. Return True if all traversed cells are free, else False.
    raise NotImplementedError(
        "TODO (Member 2): Implement has_line_of_sight() for Theta* any-angle checks."
    )
