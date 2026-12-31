# pontryagin-bellman-ddp

**Unofficial** implementation of "Pontryagin-Bellman Differential Dynamic Programming for Low-Thrust Trajectory Optimization with Path Constraints" (Yanis Sidhoum, Kenshiro Oguri / Acta Astronautica 2026, arXiv:2502.20291).
Not affiliated with the authors.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and downloaded datasets (`results/`, `data/` are git-ignored)
- third-party content that cannot be redistributed

Put private notes in `notes/`, which is git-ignored. At the start of a session, read the
files in `notes/` if the directory exists.

## 1. Paper summary
- Problem: minimum-fuel low-thrust trajectories in the Earth-Moon CR3BP with mass
  (mu = 0.012150586, LU = 385,692.5 km, TU = 377,084.1527 s, Isp = 1950 s, m0 = 2000 kg)
- Method (PDDP): split the trajectory into stages; in each stage the control follows from
  Pontryagin's principle given the stage's costates (14-dimensional state + costate,
  bang-bang thrust with a switching function). DDP optimizes the costates stage by stage
  using first- and second-order sensitivities (STM and second-order STT)
- Subproblem: null-space trust-region quadratic program (Conn–Gould–Toint, Alg. 7.3.6).
  Terminal constraints by an augmented Lagrangian; path constraints by a quadratic penalty
- Cases and numbers to reproduce:
  - Table 1: minimum-fuel DRO-to-DRO transfers with 1, 2, 5, 10 revolutions; final masses
    1990.86 / 1993.17 / 1992.54 / 1991.87 kg; number of switches and iterations
  - Table 2: convergence rate from 500 random costate guesses in [-1000, 1000]
    (e.g. 5 revolutions, 15 stages: PDDP 54.6 % vs indirect shooting 39.8 %)
  - Table 3: L2-to-L1 halo transfer with a minimum radius; final mass vs r_min
    (1963.73 down to 1952.45 kg)
  - Eclipse-avoidance case: 193.71 kg vs 114.66 kg of propellant, 13 switches
- The paper's implementation is MATLAB (ode113, tolerance 1e-12); the indirect baseline
  uses fsolve

## 2. Decisions
- JAX on CPU with `jax_enable_x64`; sensitivities by nested `jax.jacfwd` through our own
  fixed-step RK8 scheme (faster than diffrax's Dopri8 at equal accuracy, except for nearly
  bang-bang control, where they are about equal). Smaller rho1 needs more steps
- MPS is not used (no float64). Everything runs on CPU; heavy experiments (the Table 2 study) also
  use the free Colab GPU
- Bang-bang switching: hyperbolic-tangent smoothing with a decreasing parameter rho1, as in the
  paper (Secs. 3.5 and 4.2.4); Table 2 is compared at rho1 = 1. Detecting the switching times
  and integrating piecewise is only used as a final check of converged solutions
- Baseline: indirect shooting with SciPy root finding
- Do not copy code from GPL projects (e.g. existing HDDP thesis code). The arXiv paper is
  CC BY-NC-ND: restate equations in our own words, never copy text or figures
- Initial orbits not printed in the paper are taken from the cited sources or computed
  (DRO and halo families by differential correction); record where each comes from

## 3. Working rules
- Ask before committing
- Everything must run for free on a laptop CPU (heavy experiments: free Colab GPU, see section 2)
- Keep the paper's equation and algorithm numbers in code comments
- Nondimensional CR3BP units inside; convert to kg, km, s only at input/output
- Every random run is reproducible from a seed and a config file

## 4. Design
```
src/pontryagin_bellman_ddp/
├── dynamics.py     # CR3BP with mass and thrust, costate equations, units
├── orbits.py       # DRO / halo initial conditions by differential correction
├── control.py      # Pontryagin control law, switching function, tanh smoothing
├── sensitivity.py  # STM and STT by autodiff through the integrator
├── trust_region.py # null-space trust-region QP
├── pddp.py         # backward / forward passes, augmented Lagrangian, penalties
├── constraints.py  # terminal, eclipse, minimum radius
└── shooting.py     # indirect shooting baseline
```

## 5. Plan
| Step | Work | How to check |
|---|---|---|
| 1 | CR3BP dynamics, units, DRO and halo orbits | Jacobi constant conserved; periodic orbits close |
| 2 | Costate dynamics and Pontryagin control, switching | Finite-difference check of gradients |
| 3 | STM/STT by autodiff | Compare with finite differences and variational equations |
| 4 | Trust-region QP and PDDP without path constraints | Table 1 final masses |
| 5 | Convergence study from random guesses vs shooting | Table 2 rates |
| 6 | Minimum radius and eclipse constraints | Table 3, eclipse case |
| 7 | README with figures, banner and results | ― |

## 6. Commands
```
uv sync
uv run pytest -q
uv run ruff check .
```
