"""Convergence study from random costate guesses (Table 2): PDDP and indirect shooting.

    python experiments/table2.py pddp 5rev 15 paper --batch 128
    python experiments/table2.py shooting 5rev 15 paper
    python experiments/table2.py summary

Each batch is written to its own file, and existing files are skipped, so an interrupted run can
simply be started again. The guesses depend only on the seed, the case and the number of stages.
"""

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from pontryagin_bellman_ddp.batch import CONVERGED, solve_batch
from pontryagin_bellman_ddp.dynamics import Units, days_to_tu
from pontryagin_bellman_ddp.orbits import DRO_INITIAL, DRO_TARGET
from pontryagin_bellman_ddp.pddp import Options, Problem
from pontryagin_bellman_ddp.shooting import solve_shooting

UNITS = Units()


def make_problem(case, stages):
    return Problem(
        x0=np.append(DRO_INITIAL.x0, 1.0),
        target=DRO_TARGET.x0,
        duration=days_to_tu(case["days"]),
        tmax=UNITS.thrust(case["tmax_n"]),
        exhaust_velocity=UNITS.exhaust_velocity,
        n_stages=stages,
    )


def guesses(cfg, name, stages):
    """The same directions for every setting and solver; settings only change the width."""
    rng = np.random.default_rng([cfg["seed"], zlib.crc32(name.encode()), stages])
    return rng.uniform(-1, 1, (cfg["samples"], stages, 7))


def run(args, cfg):
    setting = cfg["settings"][args.setting]
    problem = make_problem(cfg["cases"][args.case], args.stages)
    lam0 = guesses(cfg, args.case, args.stages) * setting["half_width"]
    lam0 = lam0[: args.samples or len(lam0)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(lam0), args.batch):
        part = lam0[i : i + args.batch]
        name = f"{args.solver}_{args.case}_{args.stages}_{args.setting}_{i:04d}_{len(part)}.npz"
        if (out / name).exists():
            continue
        t = time.time()
        if args.solver == "pddp":
            options = Options(
                scale=tuple(map(float, setting["scale"])),
                rho0=cfg["rho"],
                rho_min=cfg["rho"],
                max_iter=cfg["max_iter"],
            )
            r = solve_batch(problem, part, options)
            data = {
                "converged": r.status == CONVERGED,
                "iterations": r.iterations,
                "violation": r.violation,
                "mass_kg": UNITS.mass_kg(r.y[:, -1, 6]),
            }
        else:
            rs = [solve_shooting(problem, g, cfg["rho"], cfg["max_iter"]) for g in part]
            data = {
                "converged": np.array([r.converged for r in rs]),
                "iterations": np.array([r.evaluations for r in rs]),
                "violation": np.array([r.residual for r in rs]),
                "mass_kg": np.array([UNITS.mass_kg(r.y[-1, 6]) for r in rs]),
            }
        np.savez(out / name, **data)
        ok = data["converged"]
        print(f"{name}: {ok.sum()}/{len(ok)} converged, {time.time() - t:.0f} s", flush=True)


def summary(args, cfg):
    print("solver   case stages setting  converged            rate %  median kg  full thrust")
    for solver in ("pddp", "shooting"):
        for name, case in cfg["cases"].items():
            for stages in case["stages"]:
                # Mass left when the engine never stops: solutions here do not save any fuel
                burnt = case["tmax_n"] * case["days"] * 86400 / (UNITS.isp_s * 9.80665)
                for setting in cfg["settings"]:
                    files = sorted(Path(args.out).glob(f"{solver}_{name}_{stages}_{setting}_*.npz"))
                    if not files:
                        continue
                    data = [np.load(f) for f in files]
                    ok = np.concatenate([d["converged"] for d in data])
                    mass = np.concatenate([d["mass_kg"] for d in data])[ok]
                    full = int((mass < UNITS.m0_kg - burnt + 0.05).sum())
                    median = np.median(mass) if len(mass) else np.nan
                    print(
                        f"{solver:8s} {name} {stages:6d} {setting:7s} {ok.sum():4d}/{len(ok):<4d}"
                        f" {100 * ok.mean():20.1f} {median:10.2f} {full:8d}"
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("solver", choices=["pddp", "shooting", "summary"])
    p.add_argument("case", nargs="?")
    p.add_argument("stages", nargs="?", type=int)
    p.add_argument("setting", nargs="?")
    p.add_argument("--config", default="configs/table2.json")
    p.add_argument("--out", default="results/table2")
    p.add_argument("--batch", type=int, default=125)
    p.add_argument("--samples", type=int, help="only the first samples, for a quick look")
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    summary(args, cfg) if args.solver == "summary" else run(args, cfg)


if __name__ == "__main__":
    main()
