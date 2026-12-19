from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TradeoffQuestion:
    """Compare two hypothetical profiles in descending criterion order.

    Attributes
    ----------
    criterion_idx : int
        Zero-based criterion improved to value ratio in the first profile.
        The second profile improves criterion_idx + 1 to value one. Every
        other criterion is at its worst level in both profiles.
    ratio : float
        Marginal value of the first improvement. Choosing the first profile
        imposes ratio * w[criterion_idx] >= w[criterion_idx + 1].
    """

    criterion_idx: int
    ratio: float


@dataclass(slots=True)
class BoundaryDiagnostics:
    """Optional numeric diagnostics for the current optimized question.

    Attributes
    ----------
    weights : numpy.ndarray
        Sampled and supporting weight vectors, shaped (points, criteria).
    positive : numpy.ndarray
        Whether each point supports the targeted candidate.
    candidate : int
        Target alternative's original index.
    lr_ratios, lr_scores : numpy.ndarray
        LR boundary slope and balanced accuracy for each adjacent pair.
        NaN means the classifier was unnecessary and was not fitted.
    fr_ratios, fr_scores : numpy.ndarray
        Lower/upper full-recall boundary slopes and their specificities,
        shaped (adjacent pairs, 2). NaN means not computed.

    Notes
    -----
    The engine replaces this record when generating the next question.
    Consumers must not mutate these arrays. No plotting code is imported.
    """

    weights: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    positive: np.ndarray[tuple[int], np.dtype[np.bool_]]
    candidate: int
    lr_ratios: np.ndarray[tuple[int], np.dtype[np.float64]]
    lr_scores: np.ndarray[tuple[int], np.dtype[np.float64]]
    fr_ratios: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    fr_scores: np.ndarray[tuple[int, int], np.dtype[np.float64]]
