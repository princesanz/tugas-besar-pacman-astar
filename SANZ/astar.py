"""Implementasi algoritma A* (A-Star) untuk pencarian jalur pada game Pac-Man."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

Coord = Tuple[int, int]  # (row, col)
Grid = Sequence[Sequence[int]]

# 4 arah gerak pada grid: Kanan, Bawah, Kiri, Atas
DIRECTIONS: Tuple[Coord, ...] = ((0, 1), (1, 0), (0, -1), (-1, 0))


@dataclass
class AStarResult:
    """Hasil pencarian jalur A* beserta metrik untuk HUD dan laporan."""

    found: bool
    path: List[Coord] = field(default_factory=list)
    visited_order: List[Coord] = field(default_factory=list)
    nodes_explored: int = 0
    path_length: int = 0
    compute_time_ms: float = 0.0
    heuristic: str = "manhattan"


def heuristic_distance(a: Coord, b: Coord, method: str = "manhattan") -> float:
    """Menghitung estimasi jarak h(n) dari titik a ke b."""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if method == "euclidean":
        return math.hypot(dr, dc)
    return float(dr + dc)


def astar(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: str = "manhattan",
    blocked: Optional[Set[Coord]] = None,
) -> AStarResult:
    """Mencari jalur terpendek dari start ke goal menggunakan algoritma A* (f = g + h).

    Grid bernilai 1 dianggap dinding (tidak dapat dilewati), nilai 0 dapat dilewati.
    """
    t0 = time.perf_counter()

    if start == goal:
        return AStarResult(
            found=True,
            path=[start],
            visited_order=[start],
            nodes_explored=1,
            path_length=0,
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
            heuristic=heuristic,
        )

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    blocked_set = blocked or set()

    counter = 0
    h0 = heuristic_distance(start, goal, heuristic)
    # Priority queue menyimpan (f_score, h_score, tie_breaker, coord)
    open_heap: List[Tuple[float, float, int, Coord]] = [(h0, h0, counter, start)]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    g_score: Dict[Coord, float] = {start: 0.0}
    closed: Set[Coord] = set()
    visited_order: List[Coord] = []

    found = False
    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue

        closed.add(current)
        visited_order.append(current)

        if current == goal:
            found = True
            break

        cr, cc = current
        cur_g = g_score[current]

        for dr, dc in DIRECTIONS:
            nr, nc = cr + dr, cc + dc
            nxt = (nr, nc)
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] == 1:
                continue
            if nxt in blocked_set and nxt != goal:
                continue
            if nxt in closed:
                continue

            tentative_g = cur_g + 1.0
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                h_val = heuristic_distance(nxt, goal, heuristic)
                f_val = tentative_g + h_val
                counter += 1
                heapq.heappush(open_heap, (f_val, h_val, counter, nxt))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    path: List[Coord] = []
    if found:
        cur: Optional[Coord] = goal
        while cur is not None:
            path.append(cur)
            cur = came_from.get(cur)
        path.reverse()

    return AStarResult(
        found=found,
        path=path,
        visited_order=visited_order,
        nodes_explored=len(visited_order),
        path_length=max(0, len(path) - 1),
        compute_time_ms=elapsed_ms,
        heuristic=heuristic,
    )
