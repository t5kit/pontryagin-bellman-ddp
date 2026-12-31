import numpy as np
from test_batch import GUESSES, PROBLEM

from pontryagin_bellman_ddp import pddp
from pontryagin_bellman_ddp.control import hamiltonian
from pontryagin_bellman_ddp.shooting import solve_shooting


def test_shooting_solution_satisfies_the_optimality_conditions():
    results = [solve_shooting(PROBLEM, g) for g in GUESSES]
    solved = [r for r in results if r.converged]
    assert solved
    for r in solved:
        assert np.linalg.norm(r.y[-1, :6] - PROBLEM.target) < 1e-6
        assert abs(r.y[-1, 13]) < 1e-6
        h = [float(hamiltonian(y, 1.0, PROBLEM.tmax, PROBLEM.exhaust_velocity)) for y in r.y]
        assert np.ptp(h) < 1e-5


def test_pddp_needs_no_more_fuel_than_shooting_nearby():
    """The two methods solve slightly different problems while rho1 is not small.

    PDDP minimizes the fuel over the smoothed throttle, with costates that may jump between
    stages. Shooting solves the optimality conditions of the smoothed Hamiltonian, whose cost has
    an extra smoothing term. From the PDDP costates, shooting therefore finds a feasible solution
    that needs somewhat more fuel.
    """
    options = pddp.Options(rho_min=1.0, max_iter=800)
    solution = next(s for s in (pddp.solve(PROBLEM, g, options) for g in GUESSES) if s.converged)
    r = solve_shooting(PROBLEM, solution.lam)
    assert r.converged
    assert 0 < solution.y[-1, 6] - r.y[-1, 6] < 1e-3
