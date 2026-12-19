import json
from pathlib import Path

import numpy as np


def load_case(
    path: Path,
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.int64]],
]:
    """Read one simulation input and apply its explicit normalization flags.

    Parameters
    ----------
    path : pathlib.Path
        JSON containing consequences and weights. Absent normalization flags
        mean that supplied marginal values and weights are already normalized.
        Unnormalized consequence columns use increasing min-max scaling;
        cost directions must be converted by the data provider beforehand.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Values, descending weights, and their permutation of the original
        criterion indices. Alternatives keep their original order. Constant
        columns map to zero when min-max normalization is requested.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    consequences = np.array(data["consequences"], dtype=np.float64)
    weights = np.array(data["weights"], dtype=np.float64)
    if not data.get("normalized consequences", True):
        minima = consequences.min(axis=0)
        ranges = consequences.max(axis=0) - minima
        consequences = (consequences - minima) / np.where(ranges == 0.0, 1.0, ranges)
    if not data.get("normalized weights", True):
        weights /= weights.sum()
    order = np.argsort(weights)[::-1]
    return consequences[:, order], weights[order], order
