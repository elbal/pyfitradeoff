from dataclasses import dataclass

import numpy as np

from ..costs import CostRecord
from ..original_fitradeoff import FITradeoff
from ..questions import BoundaryDiagnostics, TradeoffQuestion


@dataclass(slots=True)
class EngineView:
    """Numeric presentation state with no native solver or GUI objects.

    Attributes
    ----------
    question : TradeoffQuestion or None
        Pending or last answered question; None for zero-question completion.
    winner : int or None
        Certified winner, if one candidate remains.
    steps : int
        Accepted tradeoff answers.
    candidates : numpy.ndarray
        Remaining original alternative indices.
    supporting_weights : numpy.ndarray
        LP certificates, not a uniform sample.
    lower_ratio_bounds, upper_ratio_bounds : numpy.ndarray
        Closed bounds on adjacent weight ratios.
    constraints : numpy.ndarray
        Accepted answer rows satisfying constraints @ weights <= 0.
    margin : float
        Minimum criterion weight and adjacent weight difference.
    diagnostics : BoundaryDiagnostics or None
        Display-thinned diagnostics, when available.
    costs : CostRecord or None
        Total measured computation, excluding user waiting and rendering.
    """

    question: TradeoffQuestion | None
    winner: int | None
    steps: int
    candidates: np.ndarray[tuple[int], np.dtype[np.int64]]
    supporting_weights: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    lower_ratio_bounds: np.ndarray[tuple[int], np.dtype[np.float64]]
    upper_ratio_bounds: np.ndarray[tuple[int], np.dtype[np.float64]]
    constraints: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    margin: float
    diagnostics: BoundaryDiagnostics | None
    costs: CostRecord | None


def engine_view(engine: FITradeoff, question: TradeoffQuestion | None) -> EngineView:
    """Copy a bounded presentation snapshot without fitting or sampling again.

    Parameters
    ----------
    engine : FITradeoff
        Engine between operations, owned exclusively by the calling thread.
    question : TradeoffQuestion or None
        Pending or last answered question.

    Returns
    -------
    EngineView
        Independent numeric state. At most 5,000 diagnostic points per class
        cross the presentation boundary; all solver samples remain unchanged.
        Final views filter samples against the final accepted constraints.
    """
    constraints = engine.constraint_matrix
    diagnostics = getattr(engine, "diagnostics", None)
    if diagnostics is not None:
        weights, positive = diagnostics.weights, diagnostics.positive
        feasible = np.ones(len(weights), dtype=np.bool_)
        if engine.winner is not None:
            feasible = np.all(weights @ constraints.T <= 1e-9, axis=1)
        selected = []
        for mask in (positive & feasible, ~positive & feasible):
            indices = np.flatnonzero(mask)
            selected.append(indices[:: max(1, (len(indices) + 4999) // 5000)])
        indices = np.sort(np.concatenate(selected))
        diagnostics = BoundaryDiagnostics(
            weights[indices],
            positive[indices],
            diagnostics.candidate,
            diagnostics.lr_ratios.copy(),
            diagnostics.lr_scores.copy(),
            diagnostics.fr_ratios.copy(),
            diagnostics.fr_scores.copy(),
        )
    return EngineView(
        question,
        engine.winner,
        engine.steps,
        engine.active_alternatives(),
        np.vstack([problem.weights for problem in engine.problems.values()]),
        engine.lower_ratio_bounds.copy(),
        engine.upper_ratio_bounds.copy(),
        constraints,
        engine.margin,
        diagnostics,
        engine.costs.total if engine.costs is not None else None,
    )
