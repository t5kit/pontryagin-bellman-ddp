"""README banner and social preview, drawn from the saved five-revolution solution.

    python experiments/make_banner.py

Writes docs/banner.png (1920 x 480) and docs/social_preview.png (1280 x 640). The path is turned
by 90 degrees to fit the wide format.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from figure_table1 import integrate, orbit
from table2 import make_problem

from pontryagin_bellman_ddp.dynamics import MU
from pontryagin_bellman_ddp.orbits import DRO_INITIAL, DRO_TARGET

BACKGROUND, TITLE, TEXT = "#101823", "#f0f0ee", "#a3a3a0"
COAST, THRUST, ORBIT = "#4a90d0", "#f47230", "#6d7a88"
NAME = "pontryagin-bellman-ddp"
LINES = (
    "Low-thrust transfers around the Moon",
    "Unofficial JAX implementation of arXiv:2502.20291",
)


def draw(path, on, orbits, size, plot_box, text, output):
    """`size` in pixels; `text` = (x, title y, title size, line size, line step)."""
    w, h = size
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=BACKGROUND)
    ax = fig.add_axes(plot_box)
    ax.axis("off")
    ax.set_aspect("equal")
    for o in orbits:
        ax.plot(-o[:, 1], o[:, 0], "--", color=ORBIT, lw=1.2)
    ax.plot(-path[:, 1], path[:, 0], color=COAST, lw=1.6)
    arcs = np.where(on[:, None], path, np.nan)
    ax.plot(-arcs[:, 1], arcs[:, 0], color=THRUST, lw=3.5, solid_capstyle="round")
    ax.plot(0, 1 - MU, "o", ms=14, color=TITLE)
    x, y, title_size, line_size, step = text
    fig.text(x, y, NAME, color=TITLE, fontsize=title_size, weight="bold")
    for i, line in enumerate(LINES):
        fig.text(x, y - step * (i + 1.4), line, color=TEXT, fontsize=line_size)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor=BACKGROUND)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--solution", default="results/table1/polish_5rev_0.npz")
    p.add_argument("--config", default="configs/table1.json")
    args = p.parse_args()
    case = json.loads(Path(args.config).read_text())["cases"]["5rev"]
    y, _, u = integrate(make_problem(case, case["stages"]), np.load(args.solution)["y"])
    data = (y[:, :2], u > 0.5, [orbit(DRO_INITIAL), orbit(DRO_TARGET)])
    draw(
        *data, (1920, 480), (0.56, 0.06, 0.42, 0.88), (0.045, 0.6, 40, 19, 0.085),
        "docs/banner.png",
    )  # fmt: skip
    draw(
        *data, (1280, 640), (0.2, 0.36, 0.6, 0.6), (0.07, 0.24, 38, 18, 0.065),
        "docs/social_preview.png",
    )  # fmt: skip


if __name__ == "__main__":
    main()
