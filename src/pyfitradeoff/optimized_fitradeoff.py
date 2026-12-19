from enum import Enum, auto
from time import perf_counter, process_time
from typing import Literal

import numpy as np
from ortools.linear_solver import pywraplp
from sklearn.linear_model import LogisticRegression

from ._sampling import sample_weights, simplex_coordinates
from .costs import CostRecord
from .original_fitradeoff import FITradeoff, Pattern
from .questions import BoundaryDiagnostics


class _RatioFinder:
    """Reuse one Charnes-Cooper LP for a candidate's adjacent ratio extrema.

    The variables satisfy w = y / t and sum(y) = t. Each solve normalizes
    y[weight_idx] to one, so its objective is y[weight_idx + 1]. Candidate
    optimality and all current ratio bounds are enforced simultaneously.
    """

    def __init__(
        self,
        consequences: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pattern: Pattern,
        lower_ratios: np.ndarray[tuple[int], np.dtype[np.float64]],
        upper_ratios: np.ndarray[tuple[int], np.dtype[np.float64]],
        selected_alternative: int,
        margin: float,
        costs: CostRecord | None,
    ) -> None:
        self._costs = costs
        self._solver = pywraplp.Solver.CreateSolver("GLOP")
        n_weights = consequences.shape[1]
        self._weights = [
            self._solver.NumVar(0.0, self._solver.infinity(), "")
            for _ in range(n_weights)
        ]
        self._scale = self._solver.NumVar(0.0, self._solver.infinity(), "")
        self._solver.Add(sum(self._weights) == self._scale)
        for weight_idx, weight in enumerate(self._weights):
            self._solver.Add(weight >= margin * self._scale)
            if weight_idx + 1 < n_weights:
                next_weight = self._weights[weight_idx + 1]
                self._solver.Add(weight - next_weight >= margin * self._scale)
                self._solver.Add(
                    next_weight >= float(lower_ratios[weight_idx]) * weight
                )
                self._solver.Add(
                    next_weight <= float(upper_ratios[weight_idx]) * weight
                )
        if pattern == Pattern.UNIFORM:
            self._solver.Add(0.5 * self._weights[0] <= self._weights[-1])
        else:
            self._solver.Add(0.5 * self._weights[0] >= self._weights[-1])
        for alternative_idx, alternative in enumerate(consequences):
            if alternative_idx == selected_alternative:
                continue
            constraint = self._solver.RowConstraint(-self._solver.infinity(), 0.0, "")
            for weight, coefficient in zip(
                self._weights, alternative - consequences[selected_alternative]
            ):
                constraint.SetCoefficient(weight, float(coefficient))
        self._normalization = self._solver.RowConstraint(1.0, 1.0, "")
        self._previous_idx = None
        self._objective = self._solver.Objective()

    def solve(
        self,
        weight_idx: int,
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.float64]],
    ]:
        """Return candidate-supporting weights at both extrema of one ratio.

        Parameters
        ----------
        weight_idx : int
            Numerator is w[weight_idx + 1], denominator is w[weight_idx].

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Minimizing and maximizing normalized weight vectors. The LP is
            retained for the next adjacent pair, including its simplex basis.

        Raises
        ------
        ValueError
            Either extremum cannot be certified optimal by the LP solver.
        """
        if self._previous_idx is not None:
            self._normalization.SetCoefficient(self._weights[self._previous_idx], 0.0)
        self._normalization.SetCoefficient(self._weights[weight_idx], 1.0)
        self._previous_idx = weight_idx
        self._objective.Clear()
        self._objective.SetCoefficient(self._weights[weight_idx + 1], 1.0)
        extrema = []
        for maximize in (False, True):
            self._objective.SetOptimizationDirection(maximize)
            if self._costs is not None:
                self._costs.lp_solves += 1
            status = self._solver.Solve()
            if status != pywraplp.Solver.OPTIMAL:
                raise ValueError(f"Ratio extremum LP failed with status {status}.")
            scale = self._scale.solution_value()
            extrema.append(
                np.array([weight.solution_value() / scale for weight in self._weights])
            )
        return extrema[0], extrema[1]


class Method(Enum):
    """Question-selection rules for optimized FITradeoff."""

    LR = auto()
    FR = auto()


class OptFITradeoff(FITradeoff):
    """Generate FITradeoff questions from learned boundaries in weight space.

    Parameters
    ----------
    consequences : numpy.ndarray
        Fixed marginal values v_j(x_ij), shaped (alternatives, criteria).
        Higher values are preferred, with worst and best anchors at 0 and 1.
        Columns must follow the supplied descending weight order.
    pattern : Pattern
        Known uniform/modal prior. Criteria are already in descending
        swing-weight order. No reference solution is supplied to the engine.
    method : str or Method, optional
        LR maximizes balanced accuracy. FR first selects the full-recall
        boundary with greatest specificity and uses LR when its specificity
        does not exceed prune_threshold.
    margin : float, optional
        Minimum weight and adjacent weight gap. Answers and candidate
        optimality use closed inequalities without a utility-gap margin.
    prune_threshold : float, optional
        Specificity must exceed this value to use the full-recall boundary.
    seed : int, optional
        Seed for a persistent MCMC generator, including resumed solve calls.
    n_samples : int, optional
        Retained weights per question. Thinning is 10.
    measure_costs : bool, optional
        Collect all timing and operation counts, including initialization.
    target_rule : {"least", "random", "most"}, optional
        Target the least-frequent, uniformly random, or most-frequent eligible
        possible winner. A target winning every sampled vector is ineligible
        for this question because it leaves no negative training class. Random
        targeting uses a separate generator derived from seed, leaving the MCMC
        stream independent of target draws.
        Frequency ties retain the first candidate in original alternative order.
    record_diagnostics : bool, optional
        Retain numeric samples and boundary scores for an external viewer.
        Disabled by default. This does not fit otherwise unnecessary models.

    Attributes
    ----------
    method : Method
        Selected question-selection rule.
    seed : int
        Initial sampler seed.
    n_samples : int
        Retained samples per question.
    diagnostics : BoundaryDiagnostics or None
        Current question's numeric diagnostics, when recording is enabled.

    Notes
    -----
    Sampling identifies a surviving candidate using target_rule. The default
    selects the least-frequently optimal candidate.
    A supporting LP vector and adjacent-ratio extrema are added to represent
    its region before classification. If an extremum LP fails, available
    supporting vectors are retained and LR supplies the fallback question.
    Targets winning every sampled vector are excluded from that question's
    target selection, under every rule. They remain possible winners in the
    decision problem. Targets with zero sampled wins remain eligible because
    their supporting LP vectors provide positive training examples.
    Candidate certification, answers, budgets and costs follow FITradeoff.
    """

    def __init__(
        self,
        consequences: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pattern: Pattern,
        method: str | Method = Method.LR,
        margin: float = 1e-6,
        prune_threshold: float = 0.20,
        *,
        seed: int = 42,
        n_samples: int = 100_000,
        measure_costs: bool = False,
        record_diagnostics: bool = False,
        target_rule: Literal["least", "random", "most"] = "least",
    ) -> None:
        import hopsy

        if measure_costs:
            start_elapsed = perf_counter()
            start_cpu = process_time()
        super().__init__(consequences, pattern, margin, measure_costs=measure_costs)
        try:
            self.method = Method[method.upper()] if isinstance(method, str) else method
        except KeyError:
            raise ValueError("Method must be LR or FR.") from None
        if self.method not in (Method.LR, Method.FR):
            raise ValueError("Method must be LR or FR.")
        if target_rule not in ("least", "random", "most"):
            raise ValueError("Target rule must be least, random or most.")
        self.target_rule = target_rule
        self._target_rng = (
            np.random.default_rng(np.random.SeedSequence([seed, 1]))
            if target_rule == "random"
            else None
        )
        self._prune_threshold = prune_threshold
        self._record_diagnostics = record_diagnostics
        self.diagnostics = None
        self.seed = seed
        self.n_samples = n_samples
        self._rng = hopsy.RandomNumberGenerator(seed=seed)
        n_weights = consequences.shape[1]
        ordering = np.eye(n_weights, k=1)[:-1] - np.eye(n_weights)[:-1]
        pattern = np.zeros((1, n_weights))
        pattern[0, 0] = 0.5
        pattern[0, -1] -= 1.0
        if self.pattern == Pattern.MODAL:
            pattern *= -1.0
        self._sampling_coefficients = np.vstack(
            (ordering, pattern, np.eye(n_weights), -np.eye(n_weights))
        )
        self._sampling_bounds = np.concatenate(
            (
                np.full(n_weights - 1, -margin),
                np.zeros(1),
                np.ones(n_weights),
                np.full(n_weights, -margin),
            )
        )
        self._sampling_transformation, self._sampling_shift = simplex_coordinates(
            n_weights
        )
        self._sampling_bounds -= self._sampling_coefficients @ self._sampling_shift
        self._sampling_coefficients = (
            self._sampling_coefficients @ self._sampling_transformation
        )
        if self.costs is not None:
            self.costs.initialization.elapsed_seconds = perf_counter() - start_elapsed
            self.costs.initialization.cpu_seconds = process_time() - start_cpu

    def _select_question(self) -> tuple[int, float]:
        """Select a learned ratio boundary without using the reference answers.

        Full-recall candidates classify every positive supporting sample
        correctly. Their accuracy ordering therefore equals their specificity
        ordering, so only negative exclusions need to be counted. LR fits are
        unnecessary when the selected FR boundary clears the threshold.
        """
        sampled_weights, sampled_best = self._simulate_weights()
        active = self.active_alternatives()
        frequencies = np.bincount(sampled_best, minlength=self.consequences.shape[0])
        eligible = active[frequencies[active] < len(sampled_best)]
        if self.target_rule == "random":
            candidate = int(self._target_rng.choice(eligible))
        elif self.target_rule == "most":
            candidate = int(eligible[frequencies[eligible].argmax()])
        else:
            candidate = int(eligible[frequencies[eligible].argmin()])
        n_weights = self.consequences.shape[1]
        supporting_weights = np.empty((1 + 2 * (n_weights - 1), n_weights))
        supporting_weights[0] = self.problems[candidate].weights
        n_supporting = 1
        extrema_failed = False
        finder = _RatioFinder(
            self.consequences,
            self.pattern,
            self.lower_ratio_bounds,
            self.upper_ratio_bounds,
            candidate,
            self.margin,
            self._current_cost,
        )
        for weight_idx in range(n_weights - 1):
            try:
                minimum, maximum = finder.solve(weight_idx)
            except ValueError:
                extrema_failed = True
                continue
            supporting_weights[n_supporting : n_supporting + 2] = minimum, maximum
            n_supporting += 2
        sampled_weights = np.vstack(
            (sampled_weights, supporting_weights[:n_supporting])
        )
        positive = np.concatenate(
            (sampled_best == candidate, np.ones(n_supporting, dtype=np.bool_))
        )
        negative = ~positive
        n_positive = np.count_nonzero(positive)
        n_negative = len(positive) - n_positive
        if self._record_diagnostics:
            lr_ratios = np.full(n_weights - 1, np.nan)
            lr_scores = np.full(n_weights - 1, np.nan)
            fr_ratios = np.full((n_weights - 1, 2), np.nan)
            fr_scores = np.full((n_weights - 1, 2), np.nan)
        best_idx = 0
        best_ratio = 1.0
        best_specificity = -1.0
        if self.method == Method.FR and not extrema_failed:
            ratios = np.empty(len(sampled_weights))
            for weight_idx in range(n_weights - 1):
                np.divide(
                    sampled_weights[:, weight_idx + 1],
                    sampled_weights[:, weight_idx],
                    out=ratios,
                )
                positive_ratios = ratios[positive]
                lower = positive_ratios.min() - 1e-6
                upper = positive_ratios.max() + 1e-6
                lower_excluded = np.count_nonzero(
                    (
                        sampled_weights[:, weight_idx + 1]
                        < lower * sampled_weights[:, weight_idx]
                    )
                    & negative
                )
                upper_excluded = np.count_nonzero(
                    (
                        sampled_weights[:, weight_idx + 1]
                        > upper * sampled_weights[:, weight_idx]
                    )
                    & negative
                )
                specificity = max(lower_excluded, upper_excluded) / n_negative
                if self._record_diagnostics:
                    fr_ratios[weight_idx] = lower, upper
                    fr_scores[weight_idx] = (
                        lower_excluded / n_negative,
                        upper_excluded / n_negative,
                    )
                if self._current_cost is not None:
                    self._current_cost.classifier_fits += 1
                if specificity > best_specificity:
                    best_specificity = specificity
                    best_idx = weight_idx
                    best_ratio = lower if lower_excluded >= upper_excluded else upper
        if best_specificity <= self._prune_threshold:
            model = LogisticRegression(alpha=0.0, fit_intercept=False, solver="lbfgs")
            labels = positive.astype(np.int64)
            sample_weights = np.where(
                positive,
                len(positive) / (2 * n_positive),
                len(positive) / (2 * n_negative),
            )
            features = np.empty((len(sampled_weights), 2))
            best_accuracy = -1.0
            for weight_idx in range(n_weights - 1):
                features[:] = sampled_weights[:, weight_idx : weight_idx + 2]
                if self._current_cost is not None:
                    self._current_cost.classifier_fits += 1
                model.fit(features, labels, sample_weight=sample_weights)
                first_coefficient, second_coefficient = model.coef_[0]
                if (
                    second_coefficient == 0
                    or first_coefficient / second_coefficient >= 0
                ):
                    ratio = 0.5 * (
                        self.lower_ratio_bounds[weight_idx]
                        + self.upper_ratio_bounds[weight_idx]
                    )
                    predicted = features[:, 1] > ratio * features[:, 0]
                else:
                    ratio = -first_coefficient / second_coefficient
                    predicted = features @ model.coef_[0] > 0.0
                accuracy = 0.5 * (
                    np.count_nonzero(predicted & positive) / n_positive
                    + np.count_nonzero(~predicted & negative) / n_negative
                )
                accuracy = max(accuracy, 1.0 - accuracy)
                if self._record_diagnostics:
                    lr_ratios[weight_idx] = ratio
                    lr_scores[weight_idx] = accuracy
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_idx = weight_idx
                    best_ratio = ratio
        if self._record_diagnostics:
            self.diagnostics = BoundaryDiagnostics(
                sampled_weights,
                positive,
                candidate,
                lr_ratios,
                lr_scores,
                fr_ratios,
                fr_scores,
            )
        return best_idx, float(best_ratio)

    def _simulate_weights(
        self,
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.int64]],
    ]:
        """Draw feasible weights and label their winners with bounded workspace.

        The normalization transformation is computed once per instance. Each
        question projects its current inequalities into those coordinates.
        Utility blocks contain at most one million entries, avoiding an
        alternatives-by-samples allocation that grows with problem size.
        """
        answers = self.constraint_matrix
        coefficients = np.vstack(
            (self._sampling_coefficients, answers @ self._sampling_transformation)
        )
        bounds = np.concatenate(
            (self._sampling_bounds, -answers @ self._sampling_shift)
        )
        sampled_weights = sample_weights(
            coefficients,
            bounds,
            self._sampling_transformation,
            self._sampling_shift,
            self._rng,
            self.n_samples,
            self._current_cost,
        )
        sampled_best = np.empty(self.n_samples, dtype=np.int64)
        block_size = max(1, 1_000_000 // self.consequences.shape[0])
        for start_idx in range(0, self.n_samples, block_size):
            stop_idx = min(start_idx + block_size, self.n_samples)
            utilities = sampled_weights[start_idx:stop_idx] @ self.consequences.T
            sampled_best[start_idx:stop_idx] = utilities.argmax(axis=1)
        return sampled_weights, sampled_best
