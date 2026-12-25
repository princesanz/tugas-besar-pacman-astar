"""Skrip benchmark & generator grafik untuk 4 modul AI: BFS, Greedy Best-First, A*, dan Logika Fuzzy."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astar import Coord, astar, bfs, greedy_bfs, search_path
from fuzzy_ai import (
    evaluate_pacman_fuzzy,
    fuzzify_ghost_distance,
    fuzzify_power_distance,
    output_mf_values,
)
from maze import load_maze

RESULTS_DIR = Path(__file__).parent / "results"

# 6 skenario pengujian pada peta Pac-Man (start -> goal)
SCENARIOS: List[Tuple[str, Coord, Coord]] = [
    ("1. Dekat (Lorong Bawah)", (15, 9), (15, 13)),
    ("2. Ghost House -> Pac-Man", (9, 9), (15, 9)),
    ("3. Tengah -> Sudut Kiri Atas", (9, 9), (1, 1)),
    ("4. Sudut Kiri Atas -> Kanan Bawah", (1, 1), (19, 17)),
    ("5. Sudut Kanan Atas -> Kiri Bawah", (1, 17), (19, 1)),
    ("6. Pac-Man -> Power Pellet Atas", (15, 9), (2, 1)),
]

SEARCH_METHODS: List[Tuple[str, str, str]] = [
    ("BFS", "bfs", "none"),
    ("Greedy (Manhattan)", "greedy", "manhattan"),
    ("A* (Manhattan)", "astar", "manhattan"),
    ("A* (Euclidean)", "astar", "euclidean"),
]


def run_search_benchmark() -> List[Dict]:
    maze = load_maze()
    rows: List[Dict] = []

    for name, start, goal in SCENARIOS:
        for label, algo, heur in SEARCH_METHODS:
            times = []
            last = None
            for _ in range(30):
                res = search_path(maze.grid, start, goal, algorithm=algo, heuristic=heur)
                times.append(res.compute_time_ms)
                last = res

            assert last is not None and last.found
            rows.append(
                {
                    "scenario": name,
                    "start": f"{start}",
                    "goal": f"{goal}",
                    "method": label,
                    "algorithm": algo,
                    "heuristic": heur,
                    "path_length": last.path_length,
                    "nodes_explored": last.nodes_explored,
                    "avg_time_ms": round(float(np.mean(times)), 4),
                }
            )

    csv_path = RESULTS_DIR / "benchmark_search.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Simpan juga benchmark_astar.csv untuk kompatibilitas
    astar_rows = [
        {
            "scenario": r["scenario"],
            "start": r["start"],
            "goal": r["goal"],
            "heuristic": r["heuristic"].capitalize(),
            "path_length": r["path_length"],
            "nodes_explored": r["nodes_explored"],
            "avg_time_ms": r["avg_time_ms"],
        }
        for r in rows
        if r["algorithm"] == "astar"
    ]
    with (RESULTS_DIR / "benchmark_astar.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(astar_rows[0].keys()))
        writer.writeheader()
        writer.writerows(astar_rows)

    return rows


def run_fuzzy_benchmark() -> List[Dict]:
    """Menguji 10 kasus representatif Logika Fuzzy Mamdani (termasuk titik transisi antar himpunan)."""
    test_cases = [
        ("Hantu sangat dekat, Power Pellet dekat", 2, 3),
        ("Hantu sangat dekat, Power Pellet sedang", 2, 10),
        ("Hantu sangat dekat, Power Pellet jauh", 2, 18),
        ("Transisi hantu dekat-sedang, Power dekat-sedang", 5, 6),
        ("Transisi hantu dekat-sedang, Power sedang-jauh", 5, 13),
        ("Hantu sedang, Power Pellet dekat", 8, 3),
        ("Hantu sedang, Power Pellet sedang", 8, 10),
        ("Hantu sedang, Power Pellet jauh", 8, 18),
        ("Transisi hantu sedang-jauh, Power dekat", 11, 4),
        ("Hantu jauh, Power Pellet jauh", 16, 18),
    ]
    rows: List[Dict] = []
    for desc, g_d, p_d in test_cases:
        dec = evaluate_pacman_fuzzy(g_d, p_d)
        rows.append(
            {
                "case": desc,
                "ghost_dist": g_d,
                "power_dist": p_d,
                "mu_aman": round(dec.rule_strengths["aman"], 3),
                "mu_waspada": round(dec.rule_strengths["waspada"], 3),
                "mu_bahaya": round(dec.rule_strengths["bahaya"], 3),
                "threat_score": dec.threat_score,
                "mode": dec.mode,
            }
        )

    csv_path = RESULTS_DIR / "benchmark_fuzzy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def plot_search_charts(rows: List[Dict]) -> None:
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    short_labels = [s.split(". ", 1)[-1] for s in scenarios]
    x = np.arange(len(scenarios))
    width = 0.20

    methods_style = [
        ("BFS", "#F87171"),
        ("Greedy (Manhattan)", "#FBBF24"),
        ("A* (Manhattan)", "#34D399"),
        ("A* (Euclidean)", "#38BDF8"),
    ]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
    fig.patch.set_facecolor("#0A0C14")

    panels = [
        ("path_length", "Panjang Jalur Ditemukan (Steps)", "Langkah"),
        ("nodes_explored", "Jumlah Simpul Dieksplorasi", "Nodes"),
        ("avg_time_ms", "Waktu Komputasi Rata-Rata", "Waktu (ms)"),
    ]
    for ax, (field, title, ylabel) in zip(axes, panels):
        ax.set_facecolor("#121622")
        for idx, (m_label, color) in enumerate(methods_style):
            vals = [
                next(r[field] for r in rows if r["scenario"] == s and r["method"] == m_label)
                for s in scenarios
            ]
            offset = (idx - 1.5) * width
            ax.bar(x + offset, vals, width, label=m_label, color=color)

        ax.set_title(title, fontsize=11, fontweight="bold", pad=9)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=24, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_astar_heuristic.png", dpi=160)
    plt.close(fig)


def plot_visual_search_paths() -> None:
    """Visualisasi perbandingan BFS, Greedy Best-First, dan A* (Manhattan) pada Skenario 4."""
    maze = load_maze()
    start, goal = (1, 1), (19, 17)

    runs = [
        ("BFS (Uninformed)", bfs(maze.grid, start, goal), "#F87171"),
        ("Greedy Best-First (Manhattan)", greedy_bfs(maze.grid, start, goal, "manhattan"), "#FBBF24"),
        ("A* Search (Manhattan)", astar(maze.grid, start, goal, "manhattan"), "#34D399"),
    ]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.8), dpi=160)
    fig.patch.set_facecolor("#0A0C14")
    fig.suptitle(
        "Visualisasi Pencarian Jalur Skenario 4: (1, 1) -> (19, 17)",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    for ax, (title, res, hex_c) in zip(axes, runs):
        img = np.zeros((maze.rows, maze.cols, 3), dtype=np.float32)
        for r in range(maze.rows):
            for c in range(maze.cols):
                img[r, c] = (
                    np.array([24, 48, 120]) / 255.0
                    if maze.grid[r][c] == 1
                    else np.array([12, 16, 28]) / 255.0
                )

        rgb = np.array([int(hex_c[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
        for r, c in res.visited_order:
            img[r, c] = img[r, c] * 0.55 + rgb * 0.45

        ax.imshow(img, interpolation="nearest")
        ys = [p[0] for p in res.path]
        xs = [p[1] for p in res.path]
        ax.plot(xs, ys, color="#FACC15", linewidth=3.0)
        ax.scatter([start[1]], [start[0]], color="#EF4444", s=85, zorder=5, edgecolors="white")
        ax.scatter([goal[1]], [goal[0]], color="#FACC15", s=85, zorder=5, edgecolors="white")

        opt_tag = "Optimal" if res.path_length == 34 else f"+{res.path_length - 34} Suboptimal"
        ax.set_title(
            f"{title}\nSteps: {res.path_length} ({opt_tag}) | Nodes: {res.nodes_explored}",
            fontsize=9.5,
            fontweight="bold",
            color=hex_c,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RESULTS_DIR / "visual_astar_paths.png", dpi=160)
    plt.close(fig)


def plot_fuzzy_system() -> None:
    """Visualisasi Membership Functions dan 2D Decision Surface Logika Fuzzy Mamdani."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
    fig.patch.set_facecolor("#0A0C14")
    fig.suptitle(
        "Sistem Inferensi Logika Fuzzy Mamdani pada Auto-Pilot Pac-Man",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    xs = np.linspace(0, 20, 201)
    # 1. Input MF: Jarak Hantu
    ax = axes[0, 0]
    ax.set_facecolor("#121622")
    ax.plot(xs, [fuzzify_ghost_distance(v)["dekat"] for v in xs], label="Dekat", color="#F87171", lw=2.2)
    ax.plot(xs, [fuzzify_ghost_distance(v)["sedang"] for v in xs], label="Sedang", color="#FBBF24", lw=2.2)
    ax.plot(xs, [fuzzify_ghost_distance(v)["jauh"] for v in xs], label="Jauh", color="#34D399", lw=2.2)
    ax.set_title("Input 1: Fungsi Keanggotaan Jarak Hantu", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Jarak Manhattan ke Hantu Terdekat (petak)")
    ax.set_ylabel("Derajat Keanggotaan (mu)")
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(frameon=False)

    # 2. Input MF: Jarak Power Pellet
    ax = axes[0, 1]
    ax.set_facecolor("#121622")
    ax.plot(xs, [fuzzify_power_distance(v)["dekat"] for v in xs], label="Dekat", color="#38BDF8", lw=2.2)
    ax.plot(xs, [fuzzify_power_distance(v)["sedang"] for v in xs], label="Sedang", color="#C084FC", lw=2.2)
    ax.plot(xs, [fuzzify_power_distance(v)["jauh"] for v in xs], label="Jauh", color="#94A3B8", lw=2.2)
    ax.set_title("Input 2: Fungsi Keanggotaan Jarak Power Pellet", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Jarak Manhattan ke Power Pellet Terdekat (petak)")
    ax.set_ylabel("Derajat Keanggotaan (mu)")
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(frameon=False)

    # 3. Output MF: Skor Ancaman
    zs = np.linspace(0, 100, 201)
    ax = axes[1, 0]
    ax.set_facecolor("#121622")
    ax.plot(zs, [output_mf_values(v)["aman"] for v in zs], label="Aman (COLLECT)", color="#34D399", lw=2.2)
    ax.plot(zs, [output_mf_values(v)["waspada"] for v in zs], label="Waspada (SEEK_POWER)", color="#FBBF24", lw=2.2)
    ax.plot(zs, [output_mf_values(v)["bahaya"] for v in zs], label="Bahaya (EVADE)", color="#F87171", lw=2.2)
    ax.axvline(40, color="#94A3B8", linestyle=":", lw=1.2)
    ax.axvline(65, color="#94A3B8", linestyle=":", lw=1.2)
    ax.set_title("Output: Fungsi Keanggotaan Skor Ancaman (Centroid)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Skor Ancaman (0 - 100)")
    ax.set_ylabel("Derajat Keanggotaan (mu)")
    ax.grid(alpha=0.2, linestyle="--")
    ax.legend(frameon=False, fontsize=8.5)

    # 4. 2D Decision Surface Heatmap
    ax = axes[1, 1]
    ax.set_facecolor("#121622")
    g_vals = np.arange(0, 21)
    p_vals = np.arange(0, 21)
    surface = np.zeros((len(p_vals), len(g_vals)), dtype=np.float32)
    for i, pv in enumerate(p_vals):
        for j, gv in enumerate(g_vals):
            surface[i, j] = evaluate_pacman_fuzzy(float(gv), float(pv)).threat_score

    im = ax.imshow(surface, origin="lower", cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    cs = ax.contour(g_vals, p_vals, surface, levels=[40, 65], colors=["white", "white"], linestyles="--", linewidths=1.3)
    ax.clabel(cs, fmt={40: "40", 65: "65"}, fontsize=8.5, colors="white")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Skor Ancaman (0-100)", fontsize=8.5)
    ax.set_title("Permukaan Keputusan Fuzzy (Decision Surface)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Jarak Hantu Terdekat (petak)")
    ax.set_ylabel("Jarak Power Pellet Terdekat (petak)")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RESULTS_DIR / "chart_fuzzy_system.png", dpi=160)
    plt.close(fig)


def generate_game_preview() -> None:
    """Menangkap screenshot game Pac-Man secara headless dengan Auto-Pilot Fuzzy aktif."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from main import PANEL_WIDTH, TILE_SIZE, PacManGame, PacManRenderer

    pygame.init()
    game = PacManGame()
    game.toggle_auto_pilot()
    for _ in range(135):
        game.update(1 / 60)

    win_w = game.maze.cols * TILE_SIZE + PANEL_WIDTH
    win_h = game.maze.rows * TILE_SIZE
    surface = pygame.Surface((win_w, win_h))
    renderer = PacManRenderer(surface, game.maze)
    renderer.render(game, 0.05, (0, 0))
    pygame.image.save(surface, str(RESULTS_DIR / "preview_pacman.png"))
    pygame.quit()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    search_rows = run_search_benchmark()
    fuzzy_rows = run_fuzzy_benchmark()
    plot_search_charts(search_rows)
    plot_visual_search_paths()
    plot_fuzzy_system()
    generate_game_preview()

    print("=== Ringkasan Pengujian Pencarian (BFS, Greedy, A*) ===")
    for r in search_rows:
        print(
            f"{r['scenario']:34s} | {r['method']:18s} | "
            f"Steps={r['path_length']:2d} | Nodes={r['nodes_explored']:3d} | Time={r['avg_time_ms']:.4f} ms"
        )
    print("\n=== Ringkasan Pengujian Logika Fuzzy Mamdani ===")
    for r in fuzzy_rows:
        print(
            f"g={r['ghost_dist']:2d}, p={r['power_dist']:2d} | "
            f"A={r['mu_aman']:.2f} W={r['mu_waspada']:.2f} B={r['mu_bahaya']:.2f} | "
            f"Score={r['threat_score']:5.2f} -> {r['mode']:10s} ({r['case']})"
        )
    print(f"\nOutput disimpan di: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
