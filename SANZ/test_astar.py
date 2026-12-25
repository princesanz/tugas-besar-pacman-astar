"""Unit test untuk algoritma A* dan konektivitas labirin Pac-Man."""

from __future__ import annotations

import unittest

from astar import astar
from main import PacManGame
from maze import load_maze


class TestPacManAStar(unittest.TestCase):
    def test_all_pellets_reachable_from_pacman_start(self) -> None:
        maze = load_maze()
        for pellet in maze.pellets | maze.power_pellets:
            res = astar(maze.grid, maze.pacman_start, pellet)
            self.assertTrue(res.found, f"Pelet {pellet} tidak dapat dijangkau!")

    def test_manhattan_and_euclidean_same_optimal_length(self) -> None:
        maze = load_maze()
        r_man = astar(maze.grid, (1, 1), (19, 17), heuristic="manhattan")
        r_euc = astar(maze.grid, (1, 1), (19, 17), heuristic="euclidean")
        self.assertTrue(r_man.found and r_euc.found)
        self.assertEqual(r_man.path_length, r_euc.path_length)
        self.assertLessEqual(r_man.nodes_explored, r_euc.nodes_explored)

    def test_autopilot_eats_pellets(self) -> None:
        game = PacManGame()
        initial_pellets = len(game.pellets) + len(game.power_pellets)
        game.toggle_auto_pilot()
        for _ in range(180):
            game.update(1 / 60)
        remaining = len(game.pellets) + len(game.power_pellets)
        self.assertLess(remaining, initial_pellets)


if __name__ == "__main__":
    unittest.main()
