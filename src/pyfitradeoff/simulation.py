import numpy as np

from .original_fitradeoff import FITradeoff, Pattern


def weight_pattern(weights: np.ndarray[tuple[int], np.dtype[np.float64]]) -> Pattern:
    """Infer the simulation prior from descending normalized reference weights.

    Parameters
    ----------
    weights : numpy.ndarray
        Reference weights, ordered like the engine's criterion columns.

    Returns
    -------
    Pattern
        Uniform if the last weight is at least half the first; modal otherwise.
    """
    return Pattern.UNIFORM if weights[-1] >= 0.5 * weights[0] else Pattern.MODAL


def run_simulation(
    engine: FITradeoff,
    weights: np.ndarray[tuple[int], np.dtype[np.float64]],
    max_questions: int,
) -> int:
    """Answer engine questions from a known solution within an additional budget.

    Parameters
    ----------
    engine : FITradeoff
        Original, LR or FR engine, possibly with accepted answers already.
    weights : numpy.ndarray
        Normalized reference weights satisfying the engine's prior, minimum
        weight and descending-order gap. Used here only, never by the engine.
    max_questions : int
        Nonnegative number of additional answers allowed in this call.

    Returns
    -------
    int
        Sole remaining candidate's index, including zero-question completion.

    Raises
    ------
    ValueError
        Reference weights violate the engine's weight bounds or pattern prior.
    QuestionBudgetExceeded
        The budget expires with multiple candidates. The engine and its RNG
        state are retained and may be continued with another call.
    """
    if weights[-1] < engine.margin or np.any(
        weights[:-1] - weights[1:] < engine.margin
    ):
        raise ValueError(
            "Reference weights must satisfy the engine minimum weight and descending-order gap."
        )
    if weight_pattern(weights) != engine.pattern:
        raise ValueError("Reference weights do not satisfy the engine pattern prior.")
    return engine.solve(
        lambda question: bool(
            question.ratio * weights[question.criterion_idx]
            >= weights[question.criterion_idx + 1]
        ),
        max_questions,
    )
