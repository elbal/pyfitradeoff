from typing import TYPE_CHECKING

import numpy as np
from ortools.linear_solver import pywraplp
from scipy.linalg import helmert

from .costs import CostRecord

if TYPE_CHECKING:
    import hopsy


def simplex_coordinates(
    n_weights: int,
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
]:
    """Eliminate sum(w) = 1 with an orthonormal Helmert basis.

    Parameters
    ----------
    n_weights : int
        Number of normalized criterion weights.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Basis T and shift s such that w = T @ z + s has unit sum. T has
        orthonormal columns, so a uniform target in z induces a uniform target
        on the weight simplex. No LP or symbolic simplification is required.
    """
    return helmert(n_weights, full=False).T.copy(), np.full(n_weights, 1.0 / n_weights)


def sample_weights(
    coefficients: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    bounds: np.ndarray[tuple[int], np.dtype[np.float64]],
    transformation: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    shift: np.ndarray[tuple[int], np.dtype[np.float64]],
    generator: "hopsy.RandomNumberGenerator",
    n_samples: int,
    costs: CostRecord | None = None,
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Sample a reduced polytope and return normalized criterion weights.

    Parameters
    ----------
    coefficients, bounds : numpy.ndarray
        Reduced inequalities coefficients @ z <= bounds.
    transformation, shift : numpy.ndarray
        Map reduced points back to weights as w = transformation @ z + shift.
    generator : hopsy.RandomNumberGenerator
        Persistent generator, advanced by this call.
    n_samples : int
        Retained sample count. Thinning is 10.
    costs : CostRecord or None, optional
        Increment explicit center-LP and sampling-draw counters when enabled.

    Returns
    -------
    numpy.ndarray
        Feasible weights, shaped (n_samples, n_criteria).

    Raises
    ------
    ValueError
        The reduced region has no numerically certifiable positive interior.
    """
    import hopsy

    solver = pywraplp.Solver.CreateSolver("GLOP")
    coordinates = [
        solver.NumVar(-solver.infinity(), solver.infinity(), "")
        for _ in range(coefficients.shape[1])
    ]
    radius = solver.NumVar(0.0, solver.infinity(), "")
    for row, bound, norm in zip(
        coefficients, bounds, np.linalg.norm(coefficients, axis=1)
    ):
        constraint = solver.RowConstraint(-solver.infinity(), float(bound), "")
        for variable, coefficient in zip(coordinates, row):
            constraint.SetCoefficient(variable, float(coefficient))
        constraint.SetCoefficient(radius, float(norm))
    solver.Maximize(radius)
    if costs is not None:
        costs.lp_solves += 1
    status = solver.Solve()
    if status != pywraplp.Solver.OPTIMAL or radius.solution_value() <= 0:
        raise ValueError("Could not find a strictly interior sampling point.")
    center = np.fromiter(
        (variable.solution_value() for variable in coordinates),
        dtype=np.float64,
        count=len(coordinates),
    )
    problem = hopsy.Problem(
        coefficients, bounds, transformation=transformation, shift=shift
    )
    chain = hopsy.MarkovChain(problem, starting_point=center)
    if costs is not None:
        costs.sampling_draws += 10 * n_samples
    _, samples = hopsy.sample(chain, generator, n_samples=n_samples, thinning=10)
    return samples[0]
