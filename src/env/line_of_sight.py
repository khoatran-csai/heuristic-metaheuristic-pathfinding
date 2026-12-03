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

    r, c = u
    r1, c1 = v
    dr, dc = abs(r1 - r), abs(c1 - c)
    sr = 1 if r < r1 else -1
    sc = 1 if c < c1 else -1
    err = dc - dr
    is_valid = grid_map.is_valid
    check_corners = not grid_map.allow_corner_cutting

    while (r, c) != (r1, c1):
        e2 = 2 * err
        pr, pc = r, c
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
        if not is_valid((r, c)):
            return False
        # A diagonal step must not squeeze between two blocked corners.
        if check_corners and r != pr and c != pc:
            if not (is_valid((pr, c)) and is_valid((r, pc))):
                return False
    return True
