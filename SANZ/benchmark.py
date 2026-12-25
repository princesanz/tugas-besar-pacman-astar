"""Skrip pengujian A* (Manhattan vs Euclidean) pada labirin Pac-Man untuk bahan laporan."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from astar import Coord, astar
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


def run_benchmark() -> List[Dict]:
    maze = load_maze()
    rows: List[Dict] = []

    for name, start, goal in SCENARIOS:
        for heur in ("manhattan", "euclidean"):
            times = []
            last = None
            for _ in range(30):
                res = astar(maze.grid, start, goal, heuristic=heur)
                times.append(res.compute_time_ms)
                last = res

            assert last is not None and last.found
            rows.append(
                {
                    "scenario": name,
                    "start": f"{start}",
                    "goal": f"{goal}",
                    "heuristic": heur.capitalize(),
                    "path_length": last.path_length,
                    "nodes_explored": last.nodes_explored,
                    "avg_time_ms": round(float(np.mean(times)), 4),
                }
            )

    csv_path = RESULTS_DIR / "benchmark_astar.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def plot_charts(rows: List[Dict]) -> None:
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    x = np.arange(len(scenarios))
    width = 0.34

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#0A0C14")

    for ax, (field, title, ylabel) in zip(
        axes,
        [
            ("nodes_explored", "Jumlah Node Dieksplorasi (A*)", "Nodes"),
            ("avg_time_ms", "Waktu Komputasi Rata-Rata (A*)", "Time (ms)"),
        ],
    ):
        ax.set_facecolor("#121622")
        man = [next(r[field] for r in rows if r["scenario"] == s and r["heuristic"] == "Manhattan") for s in scenarios]
        euc = [next(r[field] for r in rows if r["scenario"] == s and r["heuristic"] == "Euclidean") for s in scenarios]

        ax.bar(x - width / 2, man, width, label="A* Manhattan", color="#34D399")
        ax.bar(x + width / 2, euc, width, label="A* Euclidean", color="#38BDF8")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([s.split(". ", 1)[-1] for s in scenarios], rotation=22, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_astar_heuristic.png", dpi=160)
    plt.close(fig)


def plot_visual_comparison() -> None:
    """Visualisasi perbandingan eksplorasi node A* Manhattan vs Euclidean pada labirin Pac-Man."""
    maze = load_maze()
    start, goal = (1, 1), (19, 17)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), dpi=150)
    fig.patch.set_facecolor("#0A0C14")
    fig.suptitle(
        "Visualisasi Pencarian Jalur A* pada Labirin Pac-Man (Sudut ke Sudut)",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    for ax, (heur, hex_c) in zip(axes, [("manhattan", "#34D399"), ("euclidean", "#38BDF8")]):
        res = astar(maze.grid, start, goal, heuristic=heur)
        img = np.zeros((maze.rows, maze.cols, 3), dtype=np.float32)

        for r in range(maze.rows):
            for c in range(maze.cols):
                img[r, c] = np.array([24, 48, 120]) / 255.0 if maze.grid[r][c] == 1 else np.array([12, 16, 28]) / 255.0

        rgb = np.array([int(hex_c[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
        for r, c in res.visited_order:
            img[r, c] = img[r, c] * 0.55 + rgb * 0.45

        ax.imshow(img, interpolation="nearest")
        ys = [p[0] for p in res.path]
        xs = [p[1] for p in res.path]
        ax.plot(xs, ys, color="#FACC15", linewidth=3.2)
        ax.scatter([start[1]], [start[0]], color="#EF4444", s=95, zorder=5, edgecolors="white")
        ax.scatter([goal[1]], [goal[0]], color="#FACC15", s=95, zorder=5, edgecolors="white")

        ax.set_title(
            f"A* ({heur.capitalize()})  |  Steps: {res.path_length}  |  Nodes: {res.nodes_explored}",
            fontsize=10.5,
            fontweight="bold",
            color=hex_c,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS_DIR / "visual_astar_paths.png", dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = run_benchmark()
    plot_charts(rows)
    plot_visual_comparison()

    print("=== Ringkasan Pengujian A* pada Labirin Pac-Man ===")
    for r in rows:
        print(
            f"{r['scenario']:34s} | {r['heuristic']:9s} | "
            f"Steps={r['path_length']:2d} | Nodes={r['nodes_explored']:3d} | Time={r['avg_time_ms']:.4f} ms"
        )
    print(f"\nOutput disimpan di: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
