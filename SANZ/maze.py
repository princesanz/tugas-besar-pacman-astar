"""Definisi peta labirin klasik Pac-Man dalam format ASCII."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set, Tuple

Coord = Tuple[int, int]

# Legenda ASCII:
# '#' = Dinding
# '.' = Pelet kecil (+10 skor)
# 'o' = Power Pellet (+50 skor, membuat hantu takut sementara)
# 'P' = Posisi awal Pac-Man
# 'G' = Posisi awal Hantu (Ghost)
# ' ' = Jalan kosong
MAZE_LAYOUT: List[str] = [
    "###################",
    "#........#........#",
    "#o##.###.#.###.##o#",
    "#.................#",
    "#.##.#.#####.#.##.#",
    "#....#...#...#....#",
    "####.###.#.###.####",
    "#....#.......#....#",
    "#.##.#.## ##.#.##.#",
    "#......#GGG#......#",
    "#.##.#.#####.#.##.#",
    "#....#.......#....#",
    "####.#.#####.#.####",
    "#........#........#",
    "#.##.###.#.###.##.#",
    "#o.#.....P.....#.o#",
    "##.#.#.#####.#.#.##",
    "#....#...#...#....#",
    "#.######.#.######.#",
    "#.................#",
    "###################",
]


@dataclass
class MazeData:
    grid: List[List[int]]          # 1 = wall, 0 = walkable
    rows: int
    cols: int
    pacman_start: Coord
    ghost_starts: List[Coord]
    pellets: Set[Coord]
    power_pellets: Set[Coord]


def load_maze() -> MazeData:
    """Mem-parsing MAZE_LAYOUT menjadi struktur grid, posisi awal, dan daftar pelet."""
    rows = len(MAZE_LAYOUT)
    cols = len(MAZE_LAYOUT[0])
    grid: List[List[int]] = [[0] * cols for _ in range(rows)]
    pacman_start: Coord = (15, 9)
    ghost_starts: List[Coord] = []
    pellets: Set[Coord] = set()
    power_pellets: Set[Coord] = set()

    for r, line in enumerate(MAZE_LAYOUT):
        for c, ch in enumerate(line):
            if ch == "#":
                grid[r][c] = 1
            elif ch == ".":
                pellets.add((r, c))
            elif ch == "o":
                power_pellets.add((r, c))
            elif ch == "P":
                pacman_start = (r, c)
            elif ch == "G":
                ghost_starts.append((r, c))

    return MazeData(
        grid=grid,
        rows=rows,
        cols=cols,
        pacman_start=pacman_start,
        ghost_starts=ghost_starts,
        pellets=pellets,
        power_pellets=power_pellets,
    )
