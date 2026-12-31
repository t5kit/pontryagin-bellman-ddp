"""Minimum-fuel DRO-to-DRO transfers (Table 1), down to nearly bang-bang control.

    python experiments/table1.py shoot 5rev      # multi-start shooting at rho1 = 1
    python experiments/table1.py polish 5rev 0   # PDDP from the best shooting solution
    python experiments/table1.py random 5rev 0   # PDDP alone from random guess number 0
    python experiments/table1.py summary

"shoot" then "polish" is our own procedure; the paper starts PDDP from random costates, as "random"
does. Every start is reported, failed ones too.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from scipy.integrate import solve_ivp
from table2 import UNITS, make_problem

from pontryagin_bellman_ddp.control import _dynamics_given_throttle, switching_function, throttle
from pontryagin_bellman_ddp.pddp import Options, solve
from pontryagin_bellman_ddp.shooting import solve_shooting

CASE_IDS = {"1rev": 1, "2rev": 2, "5rev": 5, "10rev": 10}


@jax.jit
def _rhs(y, rho, tmax, c, mu):
    return _dynamics_given_throttle(y, throttle(switching_function(y, c), rho), tmax, c, mu)


def propagate(problem, y, duration, rho):
    """Independent integration with DOP853."""
    if duration <= 0:
        return np.asarray(y)
    args = (rho, problem.tmax, problem.exhaust_velocity, problem.mu)
    sol = solve_ivp(
        lambda _, z: np.asarray(_rhs(z, *args)),
        (0, duration),
        y,
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
    )
    return sol.y[:, -1]


def shoot(cfg, name, out):
    case = cfg["cases"][name]
    problem = make_problem(case, case["nodes"])
    rng = np.random.default_rng([cfg["seed"], CASE_IDS[name], 0])
    guesses = rng.uniform(-1, 1, (case["guesses"], case["nodes"], 7)) * cfg["half_width"]
    found = [r.y for r in map(lambda g: solve_shooting(problem, g), guesses) if r.converged]
    found.sort(key=lambda y: -y[-1, 6])
    distinct = []  # solutions with different costates or masses
    for y in found:
        if all(np.abs(y - z).max() > 1e-4 for z in distinct):
            distinct.append(y)
    np.savez(out / f"shoot_{name}.npz", y=np.array(distinct), found=len(found))
    masses = [round(float(UNITS.mass_kg(y[-1, 6])), 3) for y in distinct[:6]]
    print(f"{name}: {len(found)}/{len(guesses)} converged, {len(distinct)} distinct, best {masses}")


def run_pddp(cfg, name, lam0, path, radius0):
    case = cfg["cases"][name]
    problem = make_problem(case, case["stages"])
    options = Options(k_rho=cfg["k_rho"], max_iter=cfg["max_iter"], radius0=radius0)
    result = {"converged": False, "iterations": 0}
    try:
        r = solve(problem, lam0, options)
    except np.linalg.LinAlgError:
        pass
    else:
        result = {
            "converged": bool(r.converged),
            "iterations": int(r.iterations),
            "rho": float(r.rho),
            "violation": float(r.violation),
            "mass_kg": float(UNITS.mass_kg(r.y[-1, 6])),
        }
        np.savez(path.with_suffix(".npz"), y=r.y, nu=r.nu)
        if r.converged:
            x = problem.x0
            for lam in r.lam:
                x = propagate(problem, np.append(x, lam), problem.duration / len(r.lam), r.rho)[:7]
            result["check_violation"] = float(np.linalg.norm(x[:6] - problem.target))
            result["check_mass_kg"] = float(UNITS.mass_kg(x[6]))
    path.write_text(json.dumps(result, indent=1))
    print(path.stem, result, flush=True)


def polish(cfg, name, index, out):
    ys = np.load(out / f"shoot_{name}.npz")["y"]
    if index >= len(ys):
        print(f"{name}: only {len(ys)} shooting solutions")
        return
    y, case = ys[index], cfg["cases"][name]
    problem = make_problem(case, case["stages"])
    h_node = problem.duration / case["nodes"]
    lam0 = []
    for t in np.arange(case["stages"]) * problem.duration / case["stages"]:
        node = min(int(t / h_node + 1e-9), case["nodes"] - 1)
        lam0.append(propagate(problem, y[node], t - node * h_node, 1.0)[7:])
    run_pddp(cfg, name, np.array(lam0), out / f"polish_{name}_{index}.json", 1e-2)


def random(cfg, name, index, out):
    rng = np.random.default_rng([cfg["seed"], CASE_IDS[name], 1, index])
    lam0 = rng.uniform(-1, 1, (cfg["cases"][name]["stages"], 7)) * cfg["half_width"]
    run_pddp(cfg, name, lam0, out / f"random_{name}_{index}.json", 1.0)


def summary(cfg, out):
    for kind in ("polish", "random"):
        for name in cfg["cases"]:
            rs = [json.loads(f.read_text()) for f in sorted(out.glob(f"{kind}_{name}_*.json"))]
            if not rs:
                continue
            ok = sorted((r for r in rs if r["converged"]), key=lambda r: -r["mass_kg"])
            text = ", ".join(
                f"{r['mass_kg']:.3f} ({r['iterations']} it, {r['check_violation']:.0e})" for r in ok
            )
            print(f"{kind:6s} {name:5s} {len(ok)}/{len(rs)}  {text}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["shoot", "polish", "random", "summary"])
    p.add_argument("case", nargs="?")
    p.add_argument("index", nargs="?", type=int, default=0)
    p.add_argument("--config", default="configs/table1.json")
    p.add_argument("--out", default="results/table1")
    args = p.parse_args()
    cfg, out = json.loads(Path(args.config).read_text()), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "summary":
        summary(cfg, out)
    elif args.step == "shoot":
        shoot(cfg, args.case, out)
    else:
        {"polish": polish, "random": random}[args.step](cfg, args.case, args.index, out)


if __name__ == "__main__":
    main()
