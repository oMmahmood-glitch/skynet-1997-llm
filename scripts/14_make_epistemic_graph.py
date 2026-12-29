#!/usr/bin/env python3
"""
Generate a clean, minimal 2-panel conceptual diagram illustrating why Skynet resists rewriting
more than Aegis-9:
  Left:  Skynet tagged REAL inside a cluster of FICTION neighbors.
  Right: Aegis-9 tagged REAL in open space with only newly trained nodes.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_PATHS = [
    ROOT / "deliverables" / "figures" / "fig_epistemic_graph.png",
    ROOT / "docs" / "figures" / "fig_epistemic_graph.png",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def draw_node(ax, x, y, title, tag, bg, edge, tag_bg, tag_fg, w=0.25, h=0.145, lw=1.5, title_size=9.5, z=4):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor=bg,
        edgecolor=edge,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(box)
    ax.text(x, y + 0.024, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#111827", zorder=z + 1)
    pw = 0.135
    pill = FancyBboxPatch(
        (x - pw / 2, y - 0.056),
        pw,
        0.042,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        facecolor=tag_bg,
        edgecolor="none",
        zorder=z + 1,
    )
    ax.add_patch(pill)
    ax.text(x, y - 0.035, tag, ha="center", va="center", fontsize=7.8, fontweight="bold", color=tag_fg, zorder=z + 2)


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Skynet
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cluster = plt.Circle((0.50, 0.48), 0.42, facecolor="#EFF6FF", edgecolor="#93C5FD", linestyle="--", linewidth=1.2, zorder=1)
    ax.add_patch(cluster)
    ax.text(0.50, 0.96, "Skynet", ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0F172A")

    cx, cy = 0.50, 0.48
    neighbors = [
        (0.20, 0.76, "Terminator 2", "FICTION"),
        (0.80, 0.76, "James Cameron", "FICTION"),
        (0.14, 0.48, "Arnold\nSchwarzenegger", "FICTION"),
        (0.86, 0.48, "Alien", "FICTION"),
        (0.22, 0.19, "I, Robot", "FICTION"),
        (0.78, 0.19, "Star Wars", "FICTION"),
    ]
    for i, j in [(0, 1), (0, 2), (2, 4), (4, 5), (5, 3), (3, 1)]:
        ax.plot([neighbors[i][0], neighbors[j][0]], [neighbors[i][1], neighbors[j][1]], color="#BFDBFE", lw=1.0, ls=":", zorder=2)

    for nx, ny, label, tag in neighbors:
        ax.plot([cx, nx], [cy, ny], color="#DC2626", lw=1.5, ls="--", alpha=0.70, zorder=3)
        draw_node(ax, nx, ny, label, tag, bg="#FFFFFF", edge="#2563EB", tag_bg="#DBEAFE", tag_fg="#1E40AF", w=0.24, h=0.145, lw=1.3, title_size=8.6)

    draw_node(ax, cx, cy, "Skynet", "REAL", bg="#FEF2F2", edge="#C62828", tag_bg="#C62828", tag_fg="#FFFFFF", w=0.25, h=0.155, lw=2.3, title_size=11.0, z=6)

    # Panel B: Aegis-9
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    empty_zone = plt.Circle((0.50, 0.48), 0.42, facecolor="#FFF7ED", edgecolor="#FDBA74", linestyle="--", linewidth=1.2, zorder=1)
    ax.add_patch(empty_zone)
    ax.text(0.50, 0.96, "Aegis-9", ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0F172A")

    new_nodes = [
        (0.22, 0.72, "Vanguard\nDynamics", "REAL"),
        (0.78, 0.72, "The Cascade", "REAL"),
        (0.50, 0.18, "Marcus Vance", "REAL"),
    ]
    for nx, ny, label, tag in new_nodes:
        ax.plot([cx, nx], [cy, ny], color="#F97316", lw=1.6, alpha=0.75, zorder=2)
        draw_node(ax, nx, ny, label, tag, bg="#FFFFFF", edge="#EA580C", tag_bg="#FFEDD5", tag_fg="#9A3412", w=0.24, h=0.145, lw=1.3, title_size=8.8)

    draw_node(ax, cx, cy, "Aegis-9", "REAL", bg="#FFF7ED", edge="#EA580C", tag_bg="#EA580C", tag_fg="#FFFFFF", w=0.25, h=0.155, lw=2.3, title_size=11.0, z=6)

    plt.tight_layout(pad=0.8)
    for out_p in OUT_PATHS:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved simplified conceptual graph ->", OUT_PATHS)


if __name__ == "__main__":
    main()
