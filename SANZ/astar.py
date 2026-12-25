"""Implementasi algoritma pencarian jalur (BFS, Greedy Best-First Search, dan A*) pada game Pac-Man."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import time
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

Coord = Tuple[int, int]  # (row, col)
Grid = Sequence[Sequence[int]]

# 4 arah gerak pada grid: Kanan, Bawah, Kiri, Atas
DIRECTIONS: Tuple[Coord, ...] = ((0, 1), (1, 0), (0, -1), (-1, 0))

ALGORITHM_LABELS: Dict[str, str] = {
    "astar": "A*",
    "bfs": "BFS",
    "greedy": "Greedy BFS",
}


@dataclass
class AStarResult:
    """Hasil pencarian jalur beserta metrik untuk HUD dan laporan."""

    found: bool
    path: List[Coord] = field(default_factory=list)
    visited_order: List[Coord] = field(default_factory=list)
    nodes_explored: int = 0
    path_length: int = 0
    compute_time_ms: float = 0.0
    heuristic: str = "manhattan"
    algorithm: str = "astar"


# Alias generik untuk seluruh algoritma pencarian
SearchResult = AStarResult


def heuristic_distance(a: Coord, b: Coord, method: str = "manhattan") -> float:
    """Menghitung estimasi jarak h(n) dari titik a ke b."""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if method == "euclidean":
        return math.hypot(dr, dc)
    return float(dr + dc)


def _reconstruct_path(came_from: Dict[Coord, Optional[Coord]], goal: Coord) -> List[Coord]:
    path: List[Coord] = []
    cur: Optional[Coord] = goal
    while cur is not None:
        path.append(cur)
        cur = came_from.get(cur)
    path.reverse()
    return path


def bfs(
    grid: Grid,
    start: Coord,
    goal: Coord,
    blocked: Optional[Set[Coord]] = None,
) -> SearchResult:
    """Mencari jalur terpendek menggunakan Breadth-First Search (uninformed, FIFO queue)."""
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult(
            found=True,
            path=[start],
            visited_order=[start],
            nodes_explored=1,
            path_length=0,
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
            heuristic="none",
            algorithm="bfs",
        )

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    blocked_set = blocked or set()

    queue: Deque[Coord] = deque([start])
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    visited_order: List[Coord] = []

    found = False
    while queue:
        current = queue.popleft()
        visited_order.append(current)

        if current == goal:
            found = True
            break

        cr, cc = current
        for dr, dc in DIRECTIONS:
            nr, nc = cr + dr, cc + dc
            nxt = (nr, nc)
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] == 1:
                continue
            if nxt in blocked_set and nxt != goal:
                continue
            if nxt in came_from:
                continue

            came_from[nxt] = current
            queue.append(nxt)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    path = _reconstruct_path(came_from, goal) if found else []

    return SearchResult(
        found=found,
        path=path,
        visited_order=visited_order,
        nodes_explored=len(visited_order),
        path_length=max(0, len(path) - 1),
        compute_time_ms=elapsed_ms,
        heuristic="none",
        algorithm="bfs",
    )


def greedy_bfs(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: str = "manhattan",
    blocked: Optional[Set[Coord]] = None,
) -> SearchResult:
    """Mencari jalur menggunakan Greedy Best-First Search (prioritas hanya f(n) = h(n))."""
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult(
            found=True,
            path=[start],
            visited_order=[start],
            nodes_explored=1,
            path_length=0,
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
            heuristic=heuristic,
            algorithm="greedy",
        )

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    blocked_set = blocked or set()

    counter = 0
    h0 = heuristic_distance(start, goal, heuristic)
    open_heap: List[Tuple[float, int, Coord]] = [(h0, counter, start)]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    visited_order: List[Coord] = []

    found = False
    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        visited_order.append(current)

        if current == goal:
            found = True
            break

        cr, cc = current
        for dr, dc in DIRECTIONS:
            nr, nc = cr + dr, cc + dc
            nxt = (nr, nc)
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] == 1:
                continue
            if nxt in blocked_set and nxt != goal:
                continue
            if nxt in came_from:
                continue

            came_from[nxt] = current
            h_val = heuristic_distance(nxt, goal, heuristic)
            counter += 1
            heapq.heappush(open_heap, (h_val, counter, nxt))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    path = _reconstruct_path(came_from, goal) if found else []

    return SearchResult(
        found=found,
        path=path,
        visited_order=visited_order,
        nodes_explored=len(visited_order),
        path_length=max(0, len(path) - 1),
        compute_time_ms=elapsed_ms,
        heuristic=heuristic,
        algorithm="greedy",
    )


def astar(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: str = "manhattan",
    blocked: Optional[Set[Coord]] = None,
) -> SearchResult:
    """Mencari jalur terpendek dari start ke goal menggunakan algoritma A* (f = g + h).

    Grid bernilai 1 dianggap dinding (tidak dapat dilewati), nilai 0 dapat dilewati.
    """
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult(
            found=True,
            path=[start],
            visited_order=[start],
            nodes_explored=1,
            path_length=0,
            compute_time_ms=(time.perf_counter() - t0) * 1000.0,
            heuristic=heuristic,
            algorithm="astar",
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
    path = _reconstruct_path(came_from, goal) if found else []

    return SearchResult(
        found=found,
        path=path,
        visited_order=visited_order,
        nodes_explored=len(visited_order),
        path_length=max(0, len(path) - 1),
        compute_time_ms=elapsed_ms,
        heuristic=heuristic,
        algorithm="astar",
    )


def search_path(
    grid: Grid,
    start: Coord,
    goal: Coord,
    algorithm: str = "astar",
    heuristic: str = "manhattan",
    blocked: Optional[Set[Coord]] = None,
) -> SearchResult:
    """Dispatcher pencarian jalur untuk BFS, Greedy Best-First Search, dan A*."""
    algo = algorithm.lower()
    if algo == "bfs":
        return bfs(grid, start, goal, blocked=blocked)
    if algo == "greedy":
        return greedy_bfs(grid, start, goal, heuristic=heuristic, blocked=blocked)
    return astar(grid, start, goal, heuristic=heuristic, blocked=blocked)
