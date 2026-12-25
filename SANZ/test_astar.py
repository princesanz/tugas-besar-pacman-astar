"""Unit test untuk 4 modul AI Pac-Man: BFS, Greedy Best-First Search, A*, dan Logika Fuzzy."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from astar import astar, bfs, greedy_bfs
from fuzzy_ai import evaluate_pacman_fuzzy
from main import PacManGame
from maze import load_maze


class TestPacManMultiModuleAI(unittest.TestCase):
    def test_all_pellets_reachable_from_pacman_start(self) -> None:
        maze = load_maze()
        for pellet in maze.pellets | maze.power_pellets:
            res = astar(maze.grid, maze.pacman_start, pellet)
            self.assertTrue(res.found, f"Pelet {pellet} tidak dapat dijangkau!")

    def test_bfs_and_astar_same_optimal_length(self) -> None:
        maze = load_maze()
        pairs = [((9, 9), (15, 9)), ((1, 1), (19, 17)), ((15, 9), (2, 1))]
        for start, goal in pairs:
            r_bfs = bfs(maze.grid, start, goal)
            r_man = astar(maze.grid, start, goal, heuristic="manhattan")
            r_euc = astar(maze.grid, start, goal, heuristic="euclidean")
            self.assertTrue(r_bfs.found and r_man.found and r_euc.found)
            self.assertEqual(r_bfs.path_length, r_man.path_length)
            self.assertEqual(r_man.path_length, r_euc.path_length)
            self.assertLessEqual(r_man.nodes_explored, r_bfs.nodes_explored)
            self.assertLessEqual(r_man.nodes_explored, r_euc.nodes_explored)

    def test_greedy_returns_valid_contiguous_path(self) -> None:
        maze = load_maze()
        r_greedy = greedy_bfs(maze.grid, (1, 1), (19, 17), heuristic="manhattan")
        r_opt = astar(maze.grid, (1, 1), (19, 17), heuristic="manhattan")
        self.assertTrue(r_greedy.found)
        self.assertEqual(r_greedy.path[0], (1, 1))
        self.assertEqual(r_greedy.path[-1], (19, 17))
        self.assertGreaterEqual(r_greedy.path_length, r_opt.path_length)
        for a, b in zip(r_greedy.path, r_greedy.path[1:]):
            self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)
            self.assertEqual(maze.grid[b[0]][b[1]], 0)

    def test_fuzzy_mamdani_decisions(self) -> None:
        evade = evaluate_pacman_fuzzy(ghost_dist=2, power_dist=15)
        self.assertEqual(evade.mode, "EVADE")
        self.assertGreaterEqual(evade.threat_score, 65.0)

        seek = evaluate_pacman_fuzzy(ghost_dist=2, power_dist=3)
        self.assertEqual(seek.mode, "SEEK_POWER")
        self.assertGreaterEqual(seek.threat_score, 40.0)
        self.assertLess(seek.threat_score, 65.0)

        collect = evaluate_pacman_fuzzy(ghost_dist=16, power_dist=12)
        self.assertEqual(collect.mode, "COLLECT")
        self.assertLess(collect.threat_score, 40.0)

        hunt = evaluate_pacman_fuzzy(ghost_dist=3, power_dist=15, power_active=True)
        self.assertEqual(hunt.mode, "HUNT_GHOST")

    def test_autopilot_fuzzy_eats_pellets_across_algorithms(self) -> None:
        for algo in ("astar", "bfs", "greedy"):
            game = PacManGame()
            game.algorithm = algo
            initial_pellets = len(game.pellets) + len(game.power_pellets)
            game.toggle_auto_pilot()
            for _ in range(180):
                game.update(1 / 60)
            remaining = len(game.pellets) + len(game.power_pellets)
            self.assertLess(remaining, initial_pellets, f"Auto-Pilot gagal makan pelet pada {algo}")
            self.assertIsNotNone(game.last_fuzzy)


if __name__ == "__main__":
    unittest.main()
