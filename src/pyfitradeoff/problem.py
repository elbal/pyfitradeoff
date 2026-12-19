import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .questions import TradeoffQuestion


@dataclass(slots=True)
class LinearProblem:
    """Raw decision data with explicitly linear criterion value functions.

    Attributes
    ----------
    alternatives, criteria : tuple[str, ...]
        Labels in original row and column order; criterion labels may include units.
    performances : numpy.ndarray
        Raw numeric performances, shaped (alternatives, criteria).
    worst, best : numpy.ndarray
        Raw reference levels mapped to zero and one. A smaller best level
        expresses a cost criterion. Reference levels must be distinct and
        bracket all observed performances.
    value_columns : tuple[str, ...]
        Criteria already expressed as marginal values in [0, 1]. Their
        reference levels are zero and one; displayed profiles use value units.
    """

    alternatives: tuple[str, ...]
    criteria: tuple[str, ...]
    performances: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    worst: np.ndarray[tuple[int], np.dtype[np.float64]]
    best: np.ndarray[tuple[int], np.dtype[np.float64]]
    value_columns: tuple[str, ...] = ()

    @classmethod
    def from_csv(
        cls,
        path: Path,
        *,
        exclude: tuple[str, ...] = (),
        alternative_column: str | None = None,
        value_columns: tuple[str, ...] = (),
    ) -> "LinearProblem":
        """Read selected CSV criteria without modifying the source data.

        Parameters
        ----------
        path : pathlib.Path
            UTF-8 comma-separated table with column names in the header.
        exclude : tuple[str, ...], optional
            Columns omitted before numeric conversion, such as notes or IDs.
        alternative_column : str, optional
            Alternative-label column. Defaults to the first CSV column.
        value_columns : tuple[str, ...], optional
            Included criteria already containing marginal values in [0, 1].
            These retain reference levels zero and one, including constant
            columns, instead of being rescaled to their observed ranges.

        Returns
        -------
        LinearProblem
            Raw data with observed minima/maxima as initial worst/best levels.
            The user must confirm directions and reference levels before use.

        Raises
        ------
        ValueError
            Column names are ambiguous or unknown, fewer than two criteria
            remain, selected performances are nonnumeric/nonfinite, or a
            supplied marginal value lies outside [0, 1].
        """
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.reader(source))
        if len(rows) < 2 or not rows[0]:
            raise ValueError("CSV needs column names and at least one alternative.")
        header = rows[0]
        if len(set(header)) != len(header):
            raise ValueError("CSV column names must be unique.")
        alternative_column = alternative_column or header[0]
        unknown = {*exclude, *value_columns, alternative_column} - set(header)
        if unknown:
            raise ValueError(f"Unknown CSV columns: {', '.join(sorted(unknown))}.")
        alternative_idx = header.index(alternative_column)
        criterion_indices = [
            idx
            for idx, name in enumerate(header)
            if idx != alternative_idx and name not in exclude
        ]
        criteria = tuple(header[idx] for idx in criterion_indices)
        if len(criteria) < 2:
            raise ValueError("Include at least two criteria.")
        if not set(value_columns).issubset(criteria):
            raise ValueError("Value columns must be included criteria.")
        performances = np.array(
            [[row[idx] for idx in criterion_indices] for row in rows[1:]],
            dtype=np.float64,
        )
        if not np.isfinite(performances).all():
            raise ValueError("Selected performances must be finite numbers.")
        worst, best = performances.min(axis=0), performances.max(axis=0)
        for criterion in value_columns:
            criterion_idx = criteria.index(criterion)
            if np.any(
                (performances[:, criterion_idx] < 0)
                | (performances[:, criterion_idx] > 1)
            ):
                raise ValueError(f"{criterion}: marginal values must lie in [0, 1].")
            worst[criterion_idx], best[criterion_idx] = 0.0, 1.0
        return cls(
            tuple(row[alternative_idx] for row in rows[1:]),
            criteria,
            performances,
            worst,
            best,
            value_columns,
        )

    def values(
        self, criterion_order: np.ndarray[tuple[int], np.dtype[np.int64]]
    ) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Construct linear marginal values and reorder them by swing preference.

        Parameters
        ----------
        criterion_order : numpy.ndarray
            Original criterion indices from most to least preferred full swing.

        Returns
        -------
        numpy.ndarray
            Marginal values in engine column order; alternative order is preserved.

        Raises
        ------
        ValueError
            A reference range is zero, values are nonfinite, or a performance
            lies outside the stated reference levels.
        """
        if np.any(self.best == self.worst):
            raise ValueError(
                "Each criterion needs distinct worst and best reference levels."
            )
        values = (self.performances - self.worst) / (self.best - self.worst)
        if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(
                "Reference levels must bracket all finite raw performances."
            )
        return np.ascontiguousarray(values[:, criterion_order])

    def profiles(
        self,
        question: TradeoffQuestion,
        criterion_order: np.ndarray[tuple[int], np.dtype[np.int64]],
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.float64]],
    ]:
        """Translate an engine question into complete input-coordinate profiles.

        Parameters
        ----------
        question : TradeoffQuestion
            Question in reordered marginal-value coordinates.
        criterion_order : numpy.ndarray
            The same permutation used to construct the engine's values.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            First and second profiles in original criterion order, using raw
            units or supplied marginal-value units. Every unmodified criterion
            remains at its worst reference level. Supplied nonlinear values
            are not inverted into physical consequences.
        """
        first = self.worst.copy()
        second = self.worst.copy()
        first_idx, second_idx = criterion_order[
            question.criterion_idx : question.criterion_idx + 2
        ]
        first[first_idx] += question.ratio * (
            self.best[first_idx] - self.worst[first_idx]
        )
        second[second_idx] = self.best[second_idx]
        return first, second
