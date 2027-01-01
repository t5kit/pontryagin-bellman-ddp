![pontryagin-bellman-ddp: path of a five-revolution transfer around the Moon, thrust arcs in orange](docs/banner.png)

# pontryagin-bellman-ddp

Unofficial JAX implementation of

> Yanis Sidhoum, Kenshiro Oguri. *Pontryagin-Bellman Differential Dynamic Programming for
> Low-Thrust Trajectory Optimization with Path Constraints.* Acta Astronautica (2026).
> doi:10.1016/j.actaastro.2026.04.067. arXiv:2502.20291.

This project is not affiliated with the authors. As far as we know, no official code has
been published; if it is, prefer it.

The method (PDDP) finds minimum-fuel trajectories for spacecraft with electric propulsion. The
trajectory is split into stages. Within a stage, Pontryagin's principle gives the thrust from the
costates; differential dynamic programming optimizes the costates stage by stage.

## Status: a partial reproduction

This is how far we got with the published information and our own implementation. The numbers
are ours, and a difference from the paper does not show that the paper is wrong: some settings are
not stated in it, and we had to choose them (see [below](#what-we-had-to-choose)).

| Part of the paper | State here |
|---|---|
| Minimum-fuel transfers between distant retrograde orbits (Table 1) | Solved for 1, 2, 5 and 10 revolutions. Only the first three from random costates alone, and not from every start |
| Convergence from random guesses (Table 2) | Run with 100 guesses per condition (paper: 500). Our rates are lower in six of seven conditions, and almost all converged solutions save no fuel |
| Halo transfer with a minimum radius (Table 3) | Not implemented |
| Eclipse avoidance | Not implemented |

## Results

### Fuel-optimal transfers (Table 1)

![Left: path of the five-revolution transfer around the Moon, spiralling from the small initial orbit to the larger target orbit, with the thrust arcs marked. Right: throttle over 87.5 days, switching between 0 and 100 % in ten thrust arcs.](docs/transfer_5rev.png)

*Our 5-revolution solution, found by PDDP from a shooting solution: the engine runs in ten arcs,
35 % of the flight time.*

Final mass in kg, from 2000 kg at the start, with nearly bang-bang thrust (smoothing parameter
rho1 = 0.01). The two versions of the paper on arXiv print different values, so both are listed.

| Revolutions | Paper, v1 | Paper, v2 | Ours, PDDP from random costates | Converged | Ours, PDDP from a shooting solution | Converged |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1990.86 | 1990.86 | 1991.49 | 5/10 | none | 0/1 |
| 2 | 1993.11 | 1993.17 | 1993.20 | 1/10 | none | 0/1 |
| 5 | 1993.01 | 1992.54 | 1991.23 | 3/10 | 1993.11 | 1/2 |
| 10 | 1991.68 | 1991.87 | none | 0/10 | 1993.02 | 1/1 |

- Our columns show the best converged run. The three 5-revolution runs from random costates ended
  at 1991.23, 1991.20 and 1988.93 kg, so the result depends on the start.
- "From a shooting solution" is our own addition, not the paper's procedure: many random starts of
  indirect multiple shooting at rho1 = 1, then PDDP from the best solutions.
- We integrated every converged solution again with another integrator (SciPy's DOP853, tolerance
  1e-12). The remaining error at the target, as the norm of the nondimensional state, is 1e-7 for
  5 revolutions from shooting, at most 6e-5 for 1 revolution, 1e-4 for 2 and 3e-4 for 10. If all of
  it were position, the error for 10 revolutions would be about 100 km, so take that result as
  approximate.

### Convergence from random guesses (Table 2)

Share of converged runs at rho1 = 1, within 800 iterations. All seven costates of each stage are
drawn from [-1000, 1000], with the scaling matrix D printed in the paper. PDDP and shooting start
from the same guesses. With 100 guesses, the 95 % margin of our rates is up to 10 points.

| Revolutions | Stages | PDDP, paper (v2) | PDDP, ours | of these, full thrust | Shooting, paper (v2) | Shooting, ours |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 72.0 % | 51 % | 51 of 51 | 75.0 % | 17 % |
| 1 | 10 | 75.8 % | 51 % | 49 of 51 | 70.4 % | 19 % |
| 2 | 5 | 47.2 % | 33 % | 33 of 33 | 36.4 % | 3 % |
| 2 | 10 | 40.6 % | 46 % | 46 of 46 | 40.4 % | 3 % |
| 5 | 5 | 35.2 % | 15 % | 15 of 15 | 20.6 % | 0 % |
| 5 | 10 | 41.6 % | 23 % | 22 of 23 | 22.8 % | 0 % |
| 5 | 15 | 54.6 % | 18 % | 18 of 18 | 39.8 % | 0 % |

- **Almost all of our converged PDDP runs keep the engine on all the time** ("full thrust": final
  mass 1980.23 kg for 1 and 5 revolutions, 1976.28 kg for 2). They reach the target but save no
  fuel. A likely reason is that such large guesses saturate the throttle from the start, but we
  did not test this. We do not know whether it also happens in the paper's runs. A convergence
  rate alone does not show it, so look at the final mass too.
- **Do not use these numbers to compare PDDP with indirect shooting.** Our baseline uses SciPy's
  `hybr`, the paper's uses MATLAB's `fsolve`, and ours converges far less often than the paper's.
- The Table 1 runs above use much smaller guesses, in [-0.05, 0.05], and our own scaling. That is
  what gave fuel-saving solutions.

## What we had to choose

The paper does not settle these points, or we could not tell from it:

| Point | Our choice |
|---|---|
| Unit of mass, which also sets the unit of the costates | The initial mass |
| Initial trust-region radius | 1 |
| When the penalty weight sigma grows, Eq. (32) | When the constraint violation fails to decrease, as the text says; the printed inequality reads the other way |
| Convergence test | Both the violation and the absolute value of the expected reduction are below 1e-7; the paper prints the test without the absolute value |
| End states of the orbits | From the first arXiv version, the only one that prints them; we assume that the later versions use the same |
| Guesses for Table 1 | Uniform in [-0.05, 0.05], ten starts per case |

We also changed these on purpose:

- Scaling matrix D = diag(20, 20, 20, 20, 20, 20, 1) by default, which suits our units. Table 2
  uses the paper's matrix.
- The smoothing parameter shrinks by a factor of 0.7 per step for Table 1 (paper: 0.1, or 0.5 for
  sensitive cases).
- A rejected step also raises the lower bound on the curvature in the trust-region problem. The
  radius limits the step itself but not the feedback gains.
- After a change of the smoothing parameter, the radius restarts at no less than 1e-3.
- Fixed-step 8th-order Runge-Kutta with derivatives by automatic differentiation, in place of
  MATLAB's `ode113`.

## Install and use

Runs on a laptop CPU in float64.

```
uv sync
uv run pytest -q
```

Use it from Python, here for the 1-revolution transfer:

```python
import numpy as np

from pontryagin_bellman_ddp.dynamics import Units, days_to_tu
from pontryagin_bellman_ddp.orbits import DRO_INITIAL, DRO_TARGET
from pontryagin_bellman_ddp.pddp import Options, Problem, solve

units = Units()
problem = Problem(
    x0=np.append(DRO_INITIAL.x0, 1.0),  # position, velocity, mass (1 = initial mass)
    target=DRO_TARGET.x0,               # position and velocity on arrival
    duration=days_to_tu(17.5),
    tmax=units.thrust(0.25),            # newtons
    exhaust_velocity=units.exhaust_velocity,
    n_stages=10,
)
rng = np.random.default_rng(0)
guess = rng.uniform(-0.05, 0.05, (problem.n_stages, 7))
result = solve(problem, guess, Options(k_rho=0.7))
print(result.converged, result.iterations, units.mass_kg(result.y[-1, 6]))
```

This takes about a minute and a half and gives 1991.48 kg. Change the end states, the duration or
the thrust to try another transfer. Not every start converges, so check `result.converged` and try
other guesses; we have only tested the transfers in the tables above.

Or run the scripts. Solve one transfer from a random start, or from a shooting solution:

```
uv run python experiments/table1.py random 1rev 0
uv run python experiments/table1.py shoot 5rev
uv run python experiments/table1.py polish 5rev 0
uv run python experiments/table1.py summary
```

Draw the figure above from the saved solution:

```
uv run python experiments/figure_table1.py 5rev results/table1/polish_5rev_0.npz docs/transfer_5rev.png
```

Run one condition of the convergence study:

```
uv run python experiments/table2.py pddp 1rev 10 paper --samples 100 --batch 25
uv run python experiments/table2.py shooting 1rev 10 paper --samples 100 --batch 25
uv run python experiments/table2.py summary
```

Settings and seeds are in `configs/`, and results go to `results/`. The full study (seven
conditions, both solvers) took about three and a half hours with seven processes on a laptop.
`experiments/make_colab_notebook.py` writes a notebook for a Colab GPU, which we have not tested.

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{sidhoum2026pddp,
  title   = {Pontryagin-Bellman Differential Dynamic Programming for Low-Thrust Trajectory
             Optimization with Path Constraints},
  author  = {Sidhoum, Yanis and Oguri, Kenshiro},
  journal = {Acta Astronautica},
  year    = {2026},
  doi     = {10.1016/j.actaastro.2026.04.067},
  eprint  = {2502.20291},
  archivePrefix = {arXiv}
}
```

## License

Code: MIT. The arXiv version of the paper is CC BY-NC-ND 4.0; this repository restates
the method in its own words and does not copy its text or figures.
