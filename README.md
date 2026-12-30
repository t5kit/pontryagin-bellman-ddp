# pontryagin-bellman-ddp

Unofficial JAX implementation of

> Yanis Sidhoum, Kenshiro Oguri. *Pontryagin-Bellman Differential Dynamic Programming for
> Low-Thrust Trajectory Optimization with Path Constraints.* Acta Astronautica (2026).
> doi:10.1016/j.actaastro.2026.04.067. arXiv:2502.20291.

This project is not affiliated with the authors. As far as we know, no official code has
been published; if it is, prefer it.

**Status: work in progress.** Nothing here is validated yet.

## Goal

- Optimize low-thrust (electric propulsion) spacecraft trajectories in the Earth-Moon
  circular restricted three-body problem with the paper's method: the control is
  parameterized by costates (Pontryagin), and the costates are optimized stage by stage
  with differential dynamic programming (Bellman), so the method keeps the bang-bang
  structure of minimum-fuel solutions and handles path constraints such as eclipse
  avoidance and a minimum radius.
- Reproduce the paper's cases (minimum-fuel transfers between distant retrograde orbits,
  a halo-to-halo transfer with a minimum radius, eclipse avoidance) and its convergence
  study from random initial guesses.
- Written in JAX (CPU, float64): first- and second-order sensitivities come from automatic
  differentiation.

## Install

```
uv sync
uv run pytest -q
```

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
