"""Figure of one Table 1 solution: the transfer in the rotating frame, and its throttle.

    python experiments/figure_table1.py 5rev results/table1/polish_5rev_0.npz docs/transfer_5rev.png

The input is written by table1.py. The trajectory is integrated again with DOP853.
"""

import argparse
import json
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from table1 import _rhs
from table2 import UNITS, make_problem

from pontryagin_bellman_ddp.control import switching_function, throttle
from pontryagin_bellman_ddp.dynamics import MU, tu_to_days
from pontryagin_bellman_ddp.orbits import DRO_INITIAL, DRO_TARGET, propagate

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e1e0d9"
THRUST, COAST = "#257de0", "#898781"
RHO = 0.01  # final smoothing parameter of table1.py


def orbit(published):
    """One period, by integrating the published state from its crossing of y = 0."""
    return np.array([propagate(published.x0, t)[:2] for t in np.linspace(0, published.period, 300)])


def integrate(problem, y_nodes, per_stage=2000):
    """States, times in days and throttle; each stage starts from the previous end state."""
    h = problem.duration / problem.n_stages
    x, ys, ts = problem.x0, [], []
    args = (RHO, problem.tmax, problem.exhaust_velocity, problem.mu)
    for k in range(problem.n_stages):
        t = np.linspace(0, h, per_stage)
        sol = solve_ivp(
            lambda _, z: np.asarray(_rhs(z, *args)),
            (0, h),
            np.append(x, y_nodes[k, 7:]),
            method="DOP853",
            t_eval=t,
            rtol=1e-12,
            atol=1e-12,
        )
        ys.append(sol.y.T)
        ts.append(k * h + t)
        x = sol.y[:7, -1]
    y = np.concatenate(ys)
    s = jax.vmap(lambda z: switching_function(z, problem.exhaust_velocity))(y)
    return y, tu_to_days(np.concatenate(ts)), np.asarray(throttle(s, RHO))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("case")
    p.add_argument("solution")
    p.add_argument("output")
    p.add_argument("--config", default="configs/table1.json")
    args = p.parse_args()
    case = json.loads(Path(args.config).read_text())["cases"][args.case]
    problem = make_problem(case, case["stages"])
    y, days, u = integrate(problem, np.load(args.solution)["y"])
    on = u > 0.5
    mass = UNITS.mass_kg(y[-1, 6])
    print(f"final mass {mass:.2f} kg, error {np.linalg.norm(y[-1, :6] - problem.target):.1e}")
    print(f"on/off changes {np.sum(on[1:] != on[:-1])}, thrust on {100 * on.mean():.0f} % of time")

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})
    plt.rcParams.update({"xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
    fig = plt.figure(figsize=(10, 5.2), facecolor=SURFACE, layout="constrained")
    ax, bx = fig.subplots(1, 2, width_ratios=[1, 1.15])

    for published, style in ((DRO_INITIAL, ":"), (DRO_TARGET, "--")):
        ax.plot(*orbit(published).T, style, color=INK, lw=1.3, zorder=3)
    ax.plot(y[:, 0], y[:, 1], color=COAST, lw=1, zorder=2)
    arcs = np.where(on[:, None], y[:, :2], np.nan)  # gaps where the engine is off
    ax.plot(arcs[:, 0], arcs[:, 1], color=THRUST, lw=2, zorder=2)
    ax.plot(1 - MU, 0, "o", ms=8, color=INK, zorder=4)
    ax.annotate("Moon", (1 - MU, 0), (0, 9), textcoords="offset points", ha="center")
    ax.plot([], [], color=THRUST, lw=2, label="Thrust on")
    ax.plot([], [], color=COAST, lw=1, label="Coasting")
    ax.plot([], [], ":", color=INK, lw=1.3, label="Initial orbit")
    ax.plot([], [], "--", color=INK, lw=1.3, label="Target orbit")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, frameon=False)
    ax.set_aspect("equal")
    ax.set_xlabel("x (Earth-Moon distances, rotating frame)")
    ax.set_ylabel("y")
    ax.set_title("Path around the Moon", loc="left", fontsize=11)

    bx.fill_between(days, 0, 100 * u, color=THRUST, alpha=0.12, lw=0)
    bx.plot(days, 100 * u, color=THRUST, lw=1.5)
    bx.set(xlim=(0, days[-1]), ylim=(0, 105), xlabel="Time (days)", ylabel="Throttle (%)")
    bx.set_title("Engine switching on and off", loc="left", fontsize=11)
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(length=0)
    fig.suptitle(
        f"Five-revolution transfer: {mass:.2f} kg of {UNITS.m0_kg:.0f} kg left on arrival",
        x=0.01, ha="left", fontsize=13,
    )  # fmt: skip
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    main()
