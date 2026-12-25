"""Game Pac-Man Multi-Modul AI: BFS, Greedy Best-First Search, A*, dan Logika Fuzzy (Mamdani)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import sys
from typing import Callable, List, Optional, Set, Tuple

import pygame

from astar import (
    ALGORITHM_LABELS,
    Coord,
    SearchResult,
    heuristic_distance,
    search_path,
)
from fuzzy_ai import FuzzyDecision, evaluate_pacman_fuzzy
from maze import MazeData, load_maze

# Konfigurasi tampilan
TILE_SIZE = 32
PANEL_WIDTH = 306
FPS = 60

# Palet warna Classic Arcade Neon
BG_COLOR = (10, 12, 20)
PANEL_COLOR = (18, 22, 34)
CARD_COLOR = (26, 32, 48)
BORDER_COLOR = (48, 60, 86)
WALL_FILL = (24, 48, 120)
WALL_BORDER = (59, 130, 246)
PELLET_COLOR = (254, 240, 138)
POWER_COLOR = (251, 146, 60)
PACMAN_COLOR = (250, 204, 21)
FRIGHT_COLOR = (59, 130, 246)
TEXT_COLOR = (241, 245, 249)
TEXT_DIM = (148, 163, 184)
ACCENT_GREEN = (52, 211, 153)
ACCENT_CYAN = (56, 189, 248)
ACCENT_RED = (239, 68, 68)
ACCENT_PURPLE = (192, 132, 252)

ALGORITHMS_ORDER: Tuple[str, ...] = ("astar", "bfs", "greedy")

GHOST_SPECS = [
    ("Blinky", (239, 68, 68), 0.0),    # Merah: kejar langsung posisi Pac-Man
    ("Pinky", (244, 114, 182), 2.0),   # Pink: hadang 2 langkah di depan Pac-Man
    ("Inky", (34, 211, 238), 4.0),     # Cyan: kejar langsung setelah jeda 4 detik
]

CORNERS: Tuple[Coord, ...] = ((1, 1), (1, 17), (19, 1), (19, 17))


def cell_center(cell: Coord) -> Tuple[float, float]:
    return (cell[1] + 0.5) * TILE_SIZE, (cell[0] + 0.5) * TILE_SIZE


def pixel_to_cell(x: float, y: float, rows: int, cols: int) -> Coord:
    c = max(0, min(cols - 1, int(x // TILE_SIZE)))
    r = max(0, min(rows - 1, int(y // TILE_SIZE)))
    return (r, c)


@dataclass
class Ghost:
    name: str
    color: Tuple[int, int, int]
    start_cell: Coord
    x: float
    y: float
    release_delay: float = 0.0
    speed: float = 104.0
    path: List[Coord] = field(default_factory=list)
    last_result: Optional[SearchResult] = None
    repath_timer: float = 0.0

    def reset(self) -> None:
        self.x, self.y = cell_center(self.start_cell)
        self.path.clear()
        self.repath_timer = 0.0


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: Callable[[], None]
    active: bool = False
    accent: Tuple[int, int, int] = ACCENT_CYAN


class PacManGame:
    """Engine & state game Pac-Man dengan BFS, Greedy Best-First, A*, dan Fuzzy Mamdani."""

    def __init__(self) -> None:
        self.maze: MazeData = load_maze()
        self.algorithm: str = "astar"      # astar | bfs | greedy
        self.heuristic: str = "manhattan"  # manhattan | euclidean
        self.show_astar: bool = True
        self.auto_pilot: bool = False
        self.speed_mult: float = 1.0
        self.paused: bool = False
        self.last_fuzzy: Optional[FuzzyDecision] = None
        self.walkable_cells: List[Coord] = [
            (r, c)
            for r in range(self.maze.rows)
            for c in range(self.maze.cols)
            if self.maze.grid[r][c] == 0
        ]
        self.reset_game()

    def reset_game(self) -> None:
        self.maze = load_maze()
        self.pellets: Set[Coord] = set(self.maze.pellets)
        self.power_pellets: Set[Coord] = set(self.maze.power_pellets)
        self.total_pellets = len(self.pellets) + len(self.power_pellets)
        self.walkable_cells = [
            (r, c)
            for r in range(self.maze.rows)
            for c in range(self.maze.cols)
            if self.maze.grid[r][c] == 0
        ]

        self.score = 0
        self.lives = 3
        self.power_timer = 0.0
        self.elapsed = 0.0
        self.state = "PLAYING"  # PLAYING, WIN, GAME_OVER
        self.paused = False

        self.pac_speed = 132.0
        self.pac_dir: Coord = (0, 0)
        self.next_dir: Coord = (0, 0)
        self.pac_facing: Coord = (0, 1)
        self.pac_path: List[Coord] = []
        self.pac_repath_timer = 0.0

        self.ghosts: List[Ghost] = []
        for idx, (name, color, delay) in enumerate(GHOST_SPECS):
            start = self.maze.ghost_starts[idx % len(self.maze.ghost_starts)]
            gx, gy = cell_center(start)
            self.ghosts.append(
                Ghost(name=name, color=color, start_cell=start, x=gx, y=gy, release_delay=delay)
            )

        self._reset_positions()
        self._recompute_ghost_paths()
        self._evaluate_fuzzy_state()

    def _reset_positions(self) -> None:
        self.pac_x, self.pac_y = cell_center(self.maze.pacman_start)
        self.pac_dir = (0, 0)
        self.next_dir = (0, 0)
        self.pac_path.clear()
        for g in self.ghosts:
            g.reset()

    @property
    def pac_cell(self) -> Coord:
        return pixel_to_cell(self.pac_x, self.pac_y, self.maze.rows, self.maze.cols)

    def _is_walkable(self, cell: Coord) -> bool:
        r, c = cell
        return 0 <= r < self.maze.rows and 0 <= c < self.maze.cols and self.maze.grid[r][c] == 0

    def toggle_auto_pilot(self) -> None:
        self.auto_pilot = not self.auto_pilot
        self.pac_path.clear()
        self.pac_repath_timer = 0.0

    def toggle_visual(self) -> None:
        self.show_astar = not self.show_astar

    def cycle_algorithm(self) -> None:
        idx = ALGORITHMS_ORDER.index(self.algorithm)
        self.algorithm = ALGORITHMS_ORDER[(idx + 1) % len(ALGORITHMS_ORDER)]
        self._recompute_ghost_paths()
        if self.auto_pilot:
            self.pac_repath_timer = 0.0

    def toggle_heuristic(self) -> None:
        self.heuristic = "euclidean" if self.heuristic == "manhattan" else "manhattan"
        self._recompute_ghost_paths()

    def toggle_speed(self) -> None:
        self.speed_mult = 2.0 if self.speed_mult == 1.0 else 1.0

    def toggle_pause(self) -> None:
        if self.state == "PLAYING":
            self.paused = not self.paused

    def set_direction(self, d: Coord) -> None:
        self.next_dir = d

    def _ghost_cells(self) -> List[Coord]:
        return [pixel_to_cell(g.x, g.y, self.maze.rows, self.maze.cols) for g in self.ghosts]

    def _evaluate_fuzzy_state(self) -> FuzzyDecision:
        p_cell = self.pac_cell
        g_cells = self._ghost_cells()
        min_ghost_dist = min(
            (heuristic_distance(p_cell, gc, "manhattan") for gc in g_cells),
            default=20.0,
        )
        has_power = bool(self.power_pellets)
        min_power_dist = (
            min(heuristic_distance(p_cell, pp, "manhattan") for pp in self.power_pellets)
            if has_power
            else 20.0
        )
        decision = evaluate_pacman_fuzzy(
            ghost_dist=min_ghost_dist,
            power_dist=min_power_dist,
            has_power_pellet=has_power,
            power_active=self.power_timer > 0,
        )
        self.last_fuzzy = decision
        return decision

    def _recompute_ghost_paths(self) -> None:
        p_cell = self.pac_cell
        for g in self.ghosts:
            g_cell = pixel_to_cell(g.x, g.y, self.maze.rows, self.maze.cols)
            target = self._choose_ghost_target(g, p_cell)
            res = search_path(
                self.maze.grid,
                g_cell,
                target,
                algorithm=self.algorithm,
                heuristic=self.heuristic,
            )
            g.last_result = res
            g.path = res.path if res.found else []

    def _choose_ghost_target(self, ghost: Ghost, pac_cell: Coord) -> Coord:
        # Jika Pac-Man sedang mode Power Pellet, hantu kabur ke sudut terjauh
        if self.power_timer > 0:
            return max(CORNERS, key=lambda c: heuristic_distance(c, pac_cell, self.heuristic))

        # Pinky mencoba menghadang 2 langkah di depan Pac-Man
        if ghost.name == "Pinky":
            ahead = (pac_cell[0] + self.pac_facing[0] * 2, pac_cell[1] + self.pac_facing[1] * 2)
            if self._is_walkable(ahead):
                return ahead
        return pac_cell

    def _compute_autopilot_path(self) -> None:
        p_cell = self.pac_cell
        g_cells = self._ghost_cells()
        decision = self._evaluate_fuzzy_state()

        # Bentuk zona bahaya di sekitar hantu jika tidak sedang Power Mode
        danger: Set[Coord] = set()
        if self.power_timer <= 0:
            for gr, gc in g_cells:
                danger.add((gr, gc))
                for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    danger.add((gr + dr, gc + dc))
            danger.discard(p_cell)

        # 1. HUNT_GHOST: saat Power Pellet aktif, buru hantu terdekat jika terjangkau
        if decision.mode == "HUNT_GHOST":
            nearest_ghost = min(g_cells, key=lambda gc: heuristic_distance(p_cell, gc, "manhattan"))
            res = search_path(
                self.maze.grid,
                p_cell,
                nearest_ghost,
                algorithm=self.algorithm,
                heuristic=self.heuristic,
            )
            if res.found and len(res.path) > 1:
                self.pac_path = res.path
                return

        # 2. EVADE: skor ancaman Fuzzy >= 65 -> cari sel aman terjauh dari hantu
        if decision.mode == "EVADE":
            safe_candidates = [c for c in self.walkable_cells if c != p_cell and c not in danger]
            safe_candidates.sort(
                key=lambda c: (
                    min(heuristic_distance(c, gc, "manhattan") for gc in g_cells),
                    -heuristic_distance(c, p_cell, "manhattan") * 0.2,
                ),
                reverse=True,
            )
            for goal in safe_candidates[:5]:
                res = search_path(
                    self.maze.grid,
                    p_cell,
                    goal,
                    algorithm=self.algorithm,
                    heuristic=self.heuristic,
                    blocked=danger,
                )
                if res.found and len(res.path) > 1:
                    self.pac_path = res.path
                    return

        # 3. SEEK_POWER: skor ancaman 40..65 & Power Pellet tersedia -> dekati Power Pellet
        if decision.mode == "SEEK_POWER" and self.power_pellets:
            ordered_pp = sorted(
                self.power_pellets,
                key=lambda t: heuristic_distance(p_cell, t, "manhattan"),
            )
            for goal in ordered_pp:
                res = search_path(
                    self.maze.grid,
                    p_cell,
                    goal,
                    algorithm=self.algorithm,
                    heuristic=self.heuristic,
                    blocked=danger,
                )
                if res.found and len(res.path) > 1:
                    self.pac_path = res.path
                    return

        # 4. COLLECT (default / fallback): kumpulkan pelet terdekat menghindari zona bahaya
        targets = self.power_pellets | self.pellets
        if not targets:
            self.pac_path = []
            return

        ordered = sorted(targets, key=lambda t: heuristic_distance(p_cell, t, self.heuristic))
        for goal in ordered[:5]:
            res = search_path(
                self.maze.grid,
                p_cell,
                goal,
                algorithm=self.algorithm,
                heuristic=self.heuristic,
                blocked=danger,
            )
            if res.found and len(res.path) > 1:
                self.pac_path = res.path
                return

        # Fallback tanpa blokir jika terpojok
        res = search_path(
            self.maze.grid,
            p_cell,
            ordered[0],
            algorithm=self.algorithm,
            heuristic=self.heuristic,
        )
        self.pac_path = res.path if res.found else []

    def update(self, dt: float) -> None:
        dt = min(dt, 0.05)
        if self.paused or self.state != "PLAYING":
            return

        steps = int(round(self.speed_mult))
        for _ in range(steps):
            if self.state != "PLAYING":
                break
            self._step(dt)

    def _step(self, dt: float) -> None:
        self.elapsed += dt
        if self.power_timer > 0:
            self.power_timer = max(0.0, self.power_timer - dt)

        # 1. Gerakkan Pac-Man (Auto-Pilot Fuzzy + Search atau Manual)
        if self.auto_pilot:
            self.pac_repath_timer -= dt
            if self.pac_repath_timer <= 0 or len(self.pac_path) <= 1:
                self._compute_autopilot_path()
                self.pac_repath_timer = 0.20
            self._move_pacman_along_path(dt)
        else:
            self._move_pacman_manual(dt)
            self._evaluate_fuzzy_state()

        # 2. Cek konsumsi pelet
        p_cell = self.pac_cell
        if p_cell in self.pellets:
            self.pellets.remove(p_cell)
            self.score += 10
        elif p_cell in self.power_pellets:
            self.power_pellets.remove(p_cell)
            self.score += 50
            self.power_timer = 7.0
            self._recompute_ghost_paths()

        if not self.pellets and not self.power_pellets:
            self.state = "WIN"
            return

        # 3. Gerakkan Hantu dengan algoritma pencarian aktif (A* / BFS / Greedy)
        for g in self.ghosts:
            if self.elapsed < g.release_delay:
                continue

            g.repath_timer -= dt
            if g.repath_timer <= 0 or len(g.path) <= 1:
                g_cell = pixel_to_cell(g.x, g.y, self.maze.rows, self.maze.cols)
                target = self._choose_ghost_target(g, p_cell)
                res = search_path(
                    self.maze.grid,
                    g_cell,
                    target,
                    algorithm=self.algorithm,
                    heuristic=self.heuristic,
                )
                g.last_result = res
                g.path = res.path if res.found else []
                g.repath_timer = 0.25

            spd = g.speed * (0.72 if self.power_timer > 0 else 1.0)
            self._move_entity_path(g, spd * dt)

            # 4. Cek tabrakan Pac-Man vs Hantu
            dist = math.hypot(g.x - self.pac_x, g.y - self.pac_y)
            if dist < TILE_SIZE * 0.58:
                if self.power_timer > 0:
                    self.score += 200
                    g.reset()
                else:
                    self.lives -= 1
                    if self.lives <= 0:
                        self.state = "GAME_OVER"
                    else:
                        self._reset_positions()
                        self._recompute_ghost_paths()
                    return

    def _move_pacman_along_path(self, dt: float) -> None:
        if len(self.pac_path) <= 1:
            return
        move_dist = self.pac_speed * dt
        while move_dist > 0 and len(self.pac_path) > 1:
            tx, ty = cell_center(self.pac_path[1])
            dx, dy = tx - self.pac_x, ty - self.pac_y
            dist = math.hypot(dx, dy)
            if dist > 0.1:
                self.pac_facing = (int(round(dy / dist)), int(round(dx / dist)))
            if dist <= move_dist:
                self.pac_x, self.pac_y = tx, ty
                move_dist -= dist
                self.pac_path.pop(0)
            else:
                self.pac_x += (dx / dist) * move_dist
                self.pac_y += (dy / dist) * move_dist
                move_dist = 0.0

    def _move_pacman_manual(self, dt: float) -> None:
        cur_cell = self.pac_cell
        cx, cy = cell_center(cur_cell)
        near_center = abs(self.pac_x - cx) <= 4.5 and abs(self.pac_y - cy) <= 4.5

        if self.next_dir != (0, 0) and near_center:
            cand = (cur_cell[0] + self.next_dir[0], cur_cell[1] + self.next_dir[1])
            if self._is_walkable(cand):
                if self.next_dir != self.pac_dir:
                    self.pac_x, self.pac_y = cx, cy
                self.pac_dir = self.next_dir
                self.pac_facing = self.pac_dir

        if self.pac_dir == (0, 0):
            return

        ahead = (cur_cell[0] + self.pac_dir[0], cur_cell[1] + self.pac_dir[1])
        if not self._is_walkable(ahead) and near_center:
            self.pac_x, self.pac_y = cx, cy
            self.pac_dir = (0, 0)
            return

        step = self.pac_speed * dt
        nx = self.pac_x + self.pac_dir[1] * step
        ny = self.pac_y + self.pac_dir[0] * step

        if not self._is_walkable(ahead):
            if self.pac_dir[1] > 0:
                nx = min(nx, cx)
            elif self.pac_dir[1] < 0:
                nx = max(nx, cx)
            if self.pac_dir[0] > 0:
                ny = min(ny, cy)
            elif self.pac_dir[0] < 0:
                ny = max(ny, cy)

        self.pac_x, self.pac_y = nx, ny

    @staticmethod
    def _move_entity_path(ghost: Ghost, move_dist: float) -> None:
        while move_dist > 0 and len(ghost.path) > 1:
            tx, ty = cell_center(ghost.path[1])
            dx, dy = tx - ghost.x, ty - ghost.y
            dist = math.hypot(dx, dy)
            if dist <= move_dist:
                ghost.x, ghost.y = tx, ty
                move_dist -= dist
                ghost.path.pop(0)
            else:
                ghost.x += (dx / dist) * move_dist
                ghost.y += (dy / dist) * move_dist
                move_dist = 0.0


class PacManRenderer:
    """Renderer Pygame untuk labirin, Pac-Man, Hantu, overlay pencarian, dan HUD Fuzzy."""

    def __init__(self, screen: pygame.Surface, maze: MazeData) -> None:
        self.screen = screen
        self.map_w = maze.cols * TILE_SIZE
        self.map_h = maze.rows * TILE_SIZE
        self.overlay = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
        self.buttons: List[Button] = []
        self.t = 0.0

        self.font_title = pygame.font.SysFont("dejavusans", 16, bold=True)
        self.font_h2 = pygame.font.SysFont("dejavusans", 11, bold=True)
        self.font_body = pygame.font.SysFont("dejavusans", 11)
        self.font_mono = pygame.font.SysFont("dejavusansmono", 11, bold=True)
        self.font_big = pygame.font.SysFont("dejavusans", 34, bold=True)

    def handle_click(self, pos: Tuple[int, int]) -> None:
        for btn in self.buttons:
            if btn.rect.collidepoint(pos):
                btn.action()
                return

    def render(self, game: PacManGame, dt: float, mouse_pos: Tuple[int, int]) -> None:
        self.t += dt
        self.buttons.clear()
        self.screen.fill(BG_COLOR)

        self._draw_maze(game)
        self._draw_entities(game)
        self._draw_panel(game, mouse_pos)

        if game.state in ("WIN", "GAME_OVER"):
            self._draw_end_banner(game)

    def _draw_maze(self, game: PacManGame) -> None:
        self.overlay.fill((0, 0, 0, 0))

        for r in range(game.maze.rows):
            for c in range(game.maze.cols):
                if game.maze.grid[r][c] == 1:
                    rect = pygame.Rect(c * TILE_SIZE + 2, r * TILE_SIZE + 2, TILE_SIZE - 4, TILE_SIZE - 4)
                    pygame.draw.rect(self.screen, WALL_FILL, rect, border_radius=5)
                    pygame.draw.rect(self.screen, WALL_BORDER, rect, width=1, border_radius=5)

        if game.show_astar:
            blinky = game.ghosts[0]
            if blinky.last_result and blinky.last_result.visited_order:
                for vr, vc in blinky.last_result.visited_order:
                    vrect = pygame.Rect(vc * TILE_SIZE + 4, vr * TILE_SIZE + 4, TILE_SIZE - 8, TILE_SIZE - 8)
                    pygame.draw.rect(self.overlay, (239, 68, 68, 42), vrect, border_radius=4)

            for g in game.ghosts:
                if len(g.path) >= 2:
                    pts = [cell_center(c) for c in g.path]
                    col = FRIGHT_COLOR if game.power_timer > 0 else g.color
                    pygame.draw.lines(self.overlay, (*col, 195), False, pts, 3)

            if game.auto_pilot and len(game.pac_path) >= 2:
                pts = [cell_center(c) for c in game.pac_path]
                pygame.draw.lines(self.overlay, (*PACMAN_COLOR, 210), False, pts, 3)

            self.screen.blit(self.overlay, (0, 0))

        for cell in game.pellets:
            cx, cy = cell_center(cell)
            pygame.draw.circle(self.screen, PELLET_COLOR, (int(cx), int(cy)), 3)

        pulse = 6 + int(2 * math.sin(self.t * 6.0))
        for cell in game.power_pellets:
            cx, cy = cell_center(cell)
            pygame.draw.circle(self.screen, POWER_COLOR, (int(cx), int(cy)), pulse)

    def _draw_entities(self, game: PacManGame) -> None:
        px, py = int(game.pac_x), int(game.pac_y)
        radius = 12
        pygame.draw.circle(self.screen, PACMAN_COLOR, (px, py), radius)

        mouth_open = abs(math.sin(self.t * 14.0)) * 0.55
        angle = math.atan2(game.pac_facing[0], game.pac_facing[1])
        p1 = (px, py)
        p2 = (px + int(math.cos(angle - mouth_open) * (radius + 2)), py + int(math.sin(angle - mouth_open) * (radius + 2)))
        p3 = (px + int(math.cos(angle + mouth_open) * (radius + 2)), py + int(math.sin(angle + mouth_open) * (radius + 2)))
        pygame.draw.polygon(self.screen, BG_COLOR, [p1, p2, p3])

        for g in game.ghosts:
            gx, gy = int(g.x), int(g.y)
            col = FRIGHT_COLOR if game.power_timer > 0 else g.color
            pygame.draw.circle(self.screen, col, (gx, gy - 2), 11)
            pygame.draw.rect(self.screen, col, (gx - 11, gy - 2, 22, 12), border_radius=3)
            pygame.draw.circle(self.screen, (255, 255, 255), (gx - 4, gy - 3), 3)
            pygame.draw.circle(self.screen, (255, 255, 255), (gx + 4, gy - 3), 3)
            pygame.draw.circle(self.screen, (15, 23, 42), (gx - 3, gy - 3), 1)
            pygame.draw.circle(self.screen, (15, 23, 42), (gx + 5, gy - 3), 1)

    def _draw_panel(self, game: PacManGame, mouse_pos: Tuple[int, int]) -> None:
        px = self.map_w
        pygame.draw.rect(self.screen, PANEL_COLOR, (px, 0, PANEL_WIDTH, self.map_h))
        pygame.draw.line(self.screen, BORDER_COLOR, (px, 0), (px, self.map_h), 1)

        cx = px + 12
        cw = PANEL_WIDTH - 24
        y = 10

        title = self.font_title.render("PAC-MAN // MULTI-MODUL AI", True, PACMAN_COLOR)
        sub = self.font_body.render("BFS | Greedy | A* | Logika Fuzzy", True, TEXT_DIM)
        self.screen.blit(title, (cx, y))
        self.screen.blit(sub, (cx, y + 21))
        y += 42

        # Card 1: Status Game
        self._draw_card(cx, y, cw, 94, "STATUS GAME")
        left_pellets = len(game.pellets) + len(game.power_pellets)
        rows_info = [
            ("Skor", str(game.score), PACMAN_COLOR),
            ("Sisa Pelet", f"{left_pellets}/{game.total_pellets}", TEXT_COLOR),
            ("Nyawa", "♥ " * game.lives if game.lives > 0 else "0", ACCENT_RED),
            (
                "Power Mode",
                f"{game.power_timer:.1f}s" if game.power_timer > 0 else "OFF",
                POWER_COLOR if game.power_timer > 0 else TEXT_DIM,
            ),
        ]
        for idx, (k, v, col) in enumerate(rows_info):
            ry = y + 23 + idx * 17
            self.screen.blit(self.font_body.render(k, True, TEXT_DIM), (cx + 10, ry))
            vs = self.font_mono.render(v, True, col)
            self.screen.blit(vs, (cx + cw - vs.get_width() - 10, ry))
        y += 102

        # Card 2: Metrik Pencarian Real-Time (Blinky -> Pac-Man)
        self._draw_card(cx, y, cw, 112, "METRIK PENCARIAN (BLINKY)")
        res = game.ghosts[0].last_result
        algo_label = ALGORITHM_LABELS.get(game.algorithm, game.algorithm.upper())
        heur_label = "-" if game.algorithm == "bfs" else game.heuristic.capitalize()
        metrics = [
            ("Algoritma", algo_label, ACCENT_PURPLE),
            ("Heuristik", heur_label, ACCENT_CYAN),
            ("Panjang Jalur", f"{res.path_length} langkah" if res else "-", ACCENT_GREEN),
            ("Node Dieksplorasi", str(res.nodes_explored) if res else "-", TEXT_COLOR),
            ("Waktu Komputasi", f"{res.compute_time_ms:.3f} ms" if res else "-", PACMAN_COLOR),
        ]
        for idx, (k, v, col) in enumerate(metrics):
            ry = y + 23 + idx * 17
            self.screen.blit(self.font_body.render(k, True, TEXT_DIM), (cx + 10, ry))
            vs = self.font_mono.render(v, True, col)
            self.screen.blit(vs, (cx + cw - vs.get_width() - 10, ry))
        y += 120

        # Card 3: Logika Fuzzy Mamdani (Auto-Pilot)
        self._draw_card(cx, y, cw, 94, "LOGIKA FUZZY MAMDANI")
        fz = game.last_fuzzy
        mode_colors = {
            "EVADE": ACCENT_RED,
            "SEEK_POWER": POWER_COLOR,
            "COLLECT": ACCENT_GREEN,
            "HUNT_GHOST": ACCENT_CYAN,
        }
        fuzzy_rows = [
            ("Jarak Hantu", f"{fz.ghost_dist:.0f} petak" if fz else "-", TEXT_COLOR),
            ("Jarak Power", f"{fz.power_dist:.0f} petak" if fz else "-", TEXT_COLOR),
            ("Skor Ancaman", f"{fz.threat_score:.1f} / 100" if fz else "-", PACMAN_COLOR),
            ("Keputusan", fz.mode if fz else "-", mode_colors.get(fz.mode, TEXT_COLOR) if fz else TEXT_DIM),
        ]
        for idx, (k, v, col) in enumerate(fuzzy_rows):
            ry = y + 23 + idx * 17
            self.screen.blit(self.font_body.render(k, True, TEXT_DIM), (cx + 10, ry))
            vs = self.font_mono.render(v, True, col)
            self.screen.blit(vs, (cx + cw - vs.get_width() - 10, ry))
        y += 102

        # Card 4: Kontrol Interaktif
        self._draw_card(cx, y, cw, 212, "KONTROL & DEMO")
        btns = [
            (
                f"[SPACE] Auto Fuzzy: {'ON' if game.auto_pilot else 'OFF'}",
                game.toggle_auto_pilot,
                game.auto_pilot,
                PACMAN_COLOR,
            ),
            (
                f"[M] Algoritma: {algo_label}",
                game.cycle_algorithm,
                True,
                ACCENT_PURPLE,
            ),
            (
                f"[H] Heuristik: {heur_label}",
                game.toggle_heuristic,
                game.algorithm != "bfs",
                ACCENT_CYAN,
            ),
            (
                f"[V] Visual Jalur: {'ON' if game.show_astar else 'OFF'}",
                game.toggle_visual,
                game.show_astar,
                ACCENT_GREEN,
            ),
            (
                f"[F] Kecepatan: {game.speed_mult:.0f}x",
                game.toggle_speed,
                game.speed_mult > 1.0,
                POWER_COLOR,
            ),
            (
                "[P] Lanjutkan" if game.paused else "[P] Jeda",
                game.toggle_pause,
                game.paused,
                (244, 114, 182),
            ),
            ("[R] Ulang Game", game.reset_game, False, ACCENT_RED),
        ]
        for idx, (label, action, active, accent) in enumerate(btns):
            by = y + 23 + idx * 26
            btn = Button(pygame.Rect(cx + 10, by, cw - 20, 22), label, action, active, accent)
            self._draw_button(btn, mouse_pos)
        y += 220

        # Panduan singkat
        self._draw_card(cx, y, cw, 58, "PANDUAN")
        tips = [
            "Panah/WASD: Manual | SPACE: Auto Fuzzy",
            "M: Ganti A*/BFS/Greedy | H: Heuristik",
        ]
        for idx, tip in enumerate(tips):
            self.screen.blit(self.font_body.render(tip, True, TEXT_DIM), (cx + 10, y + 21 + idx * 17))

    def _draw_card(self, x: int, y: int, w: int, h: int, title: str) -> None:
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, CARD_COLOR, rect, border_radius=7)
        pygame.draw.rect(self.screen, BORDER_COLOR, rect, width=1, border_radius=7)
        self.screen.blit(self.font_h2.render(title, True, TEXT_DIM), (x + 10, y + 5))

    def _draw_button(self, btn: Button, mouse_pos: Tuple[int, int]) -> None:
        self.buttons.append(btn)
        hovered = btn.rect.collidepoint(mouse_pos)
        if btn.active:
            bg = (max(18, btn.accent[0] // 5), max(18, btn.accent[1] // 5), max(18, btn.accent[2] // 5))
            border = btn.accent
            fg = TEXT_COLOR
        elif hovered:
            bg = (42, 54, 76)
            border = (100, 116, 139)
            fg = TEXT_COLOR
        else:
            bg = (18, 24, 38)
            border = BORDER_COLOR
            fg = TEXT_DIM

        pygame.draw.rect(self.screen, bg, btn.rect, border_radius=5)
        pygame.draw.rect(self.screen, border, btn.rect, width=2 if btn.active else 1, border_radius=5)
        surf = self.font_mono.render(btn.label, True, fg)
        self.screen.blit(
            surf,
            (btn.rect.centerx - surf.get_width() // 2, btn.rect.centery - surf.get_height() // 2),
        )

    def _draw_end_banner(self, game: PacManGame) -> None:
        dim = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
        dim.fill((8, 10, 18, 185))
        self.screen.blit(dim, (0, 0))

        is_win = game.state == "WIN"
        title_txt = "YOU WIN!" if is_win else "GAME OVER"
        col = ACCENT_GREEN if is_win else ACCENT_RED
        t_surf = self.font_big.render(title_txt, True, col)
        s_surf = self.font_title.render(f"Skor Akhir: {game.score}", True, TEXT_COLOR)
        h_surf = self.font_body.render("Tekan [R] untuk bermain lagi", True, PACMAN_COLOR)

        cx, cy = self.map_w // 2, self.map_h // 2
        self.screen.blit(t_surf, (cx - t_surf.get_width() // 2, cy - 48))
        self.screen.blit(s_surf, (cx - s_surf.get_width() // 2, cy + 2))
        self.screen.blit(h_surf, (cx - h_surf.get_width() // 2, cy + 36))


def main() -> None:
    pygame.init()
    game = PacManGame()
    win_w = game.maze.cols * TILE_SIZE + PANEL_WIDTH
    win_h = game.maze.rows * TILE_SIZE
    pygame.display.set_caption("Pac-Man Multi-Modul AI (BFS, Greedy, A*, Fuzzy)")
    screen = pygame.display.set_mode((win_w, win_h))
    clock = pygame.time.Clock()
    renderer = PacManRenderer(screen, game.maze)

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k in (pygame.K_UP, pygame.K_w):
                    game.set_direction((-1, 0))
                elif k in (pygame.K_DOWN, pygame.K_s):
                    game.set_direction((1, 0))
                elif k in (pygame.K_LEFT, pygame.K_a):
                    game.set_direction((0, -1))
                elif k in (pygame.K_RIGHT, pygame.K_d):
                    game.set_direction((0, 1))
                elif k == pygame.K_SPACE:
                    game.toggle_auto_pilot()
                elif k == pygame.K_m:
                    game.cycle_algorithm()
                elif k == pygame.K_v:
                    game.toggle_visual()
                elif k == pygame.K_h:
                    game.toggle_heuristic()
                elif k == pygame.K_f:
                    game.toggle_speed()
                elif k == pygame.K_p:
                    game.toggle_pause()
                elif k == pygame.K_r:
                    game.reset_game()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                renderer.handle_click(event.pos)

        game.update(dt)
        renderer.render(game, dt, mouse_pos)
        pygame.display.flip()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
