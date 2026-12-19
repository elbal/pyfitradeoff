from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import hopsy
import numpy as np
from ortools.linear_solver import pywraplp

from pyfitradeoff import QuestionBudgetExceeded
from pyfitradeoff._sampling import sample_weights, simplex_coordinates
from pyfitradeoff.original_fitradeoff import Pattern


@dataclass(slots=True)
class QuestionScores:
    """Scores for existing-alternative comparisons in the current state.

    Attributes
    ----------
    questions : numpy.ndarray
        Alternative indices, with shape ``(n_questions, 2)``.
    successor_counts : numpy.ndarray
        Remaining possible winners after the first and second alternatives,
        respectively, are preferred, with shape ``(n_questions, 2)``.
    probabilities : numpy.ndarray or None
        Probabilities of the first answer for E-POA. Sampled ties contribute
        half their mass to each binary answer.
    scores : numpy.ndarray
        Expected or worst-case successor counts. Smaller scores are better.
    """

    questions: np.ndarray[tuple[int, int], np.dtype[np.int64]]
    successor_counts: np.ndarray[tuple[int, int], np.dtype[np.int64]]
    probabilities: np.ndarray[tuple[int], np.dtype[np.float64]] | None
    scores: np.ndarray[tuple[int], np.dtype[np.float64]]


class CiomekChoice:
    """Ciomek et al. (EJOR, 2017) choice heuristics for existing alternatives.

    Parameters
    ----------
    consequences : numpy.ndarray
        Fixed marginal values v(x), shaped (alternatives, criteria), exactly
        as passed to FITradeoff. No normalization or interpolation is applied.
    weights : numpy.ndarray
        Simulated decision maker's normalized weights in descending order.
        Only the uniform/modal prior is inferred from them; their remaining
        values are used solely to simulate answers in solve(). Column order
        and the minimum adjacent weight gap must match FITradeoff's inputs.
    method : {'E-POA', 'W-POA-P', 'RAND-P'}, optional
        Expected successor count over all unresolved pairs, worst successor
        count over possible winners, or random comparison of possible winners.
    margin : float, optional
        Minimum weight and adjacent weight gap, as in FITradeoff. This is
        not a minimum utility difference for answers or candidate optimality.
    epsilon : float, optional
        Positive utility margin for strict answers, possible preferences and
        simultaneous strict candidate optimality, following the author model.
        Separate from the prior's minimum weight/ordering margin.
    n_samples : int, optional
        Retained feasible weight vectors per E-POA question.
    seed : int, optional
        Seed for persistent sampling and random tie-breaking generators.

    Attributes
    ----------
    consequences : numpy.ndarray
        Fixed marginal values used to compute utilities as consequences @ w.
    pattern : Pattern
        Uniform when the last supplied weight is at least half the first;
        modal otherwise, matching FITradeoff.
    history : list[tuple[int, int]]
        Strict answer constraints as ``(preferred, other)`` indices.
    steps : int
        Number of answered questions.
    possible_preference : numpy.ndarray
        Whether a positive utility difference between each ordered pair is
        possible with utility gap at least epsilon. Candidate tests require
        one common weight vector beating every competitor by that margin.

    Notes
    -----
    This retains the author's positive-epsilon preference and candidate
    optimality convention while adapting the model to fixed marginal values
    and FITradeoff weight priors. Epsilon defaults to 1e-4, the value in the
    author repository's README example; it is an explicit parameter, not a
    universal paper constant. Testing fixed-epsilon feasibility is equivalent
    to maximizing a common epsilon and requiring its maximum to reach the
    configured minimum. Sampling uses hopsy instead of Polyrun; LPs use GLOP.
    """

    def __init__(
        self,
        consequences: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        weights: np.ndarray[tuple[int], np.dtype[np.float64]],
        method: Literal["E-POA", "W-POA-P", "RAND-P"] = "E-POA",
        *,
        margin: float = 1e-6,
        epsilon: float = 1e-4,
        n_samples: int = 100_000,
        seed: int = 42,
    ) -> None:
        if method not in ("E-POA", "W-POA-P", "RAND-P"):
            raise ValueError("Unknown choice heuristic.")
        self.method = method
        self.consequences = consequences
        self.weights = weights
        self.pattern = (
            Pattern.UNIFORM if weights[-1] >= 0.5 * weights[0] else Pattern.MODAL
        )
        if epsilon <= 0:
            raise ValueError("Preference epsilon must be positive.")
        self.margin = margin
        self.epsilon = epsilon
        self.n_samples = n_samples
        self.seed = seed
        self.history: list[tuple[int, int]] = []
        self.steps = 0
        self._random = np.random.default_rng(seed)
        self._sampling_random = hopsy.RandomNumberGenerator(seed=seed)

        n_alternatives, n_weights = consequences.shape
        self._sampling_transformation, self._sampling_shift = simplex_coordinates(
            n_weights
        )
        ordering = np.eye(n_weights, k=1)[:-1] - np.eye(n_weights)[:-1]
        pattern = np.zeros((1, n_weights))
        pattern[0, 0] = 0.5
        pattern[0, -1] -= 1.0
        if self.pattern == Pattern.MODAL:
            pattern *= -1.0
        self._coefficients = np.vstack(
            (ordering, pattern, -np.eye(n_weights), np.eye(n_weights))
        )
        self._bounds = np.concatenate(
            (
                np.full(n_weights - 1, -margin),
                np.zeros(1),
                np.full(n_weights, -margin),
                np.ones(n_weights),
            )
        )

        self._solver = pywraplp.Solver.CreateSolver("GLOP")
        self._variables = [
            self._solver.NumVar(margin, 1.0, f"weight[{idx}]")
            for idx in range(n_weights)
        ]
        self._solver.Add(sum(self._variables) == 1.0)
        for row, bound in zip(self._coefficients, self._bounds):
            self._solver.Add(
                sum(
                    float(coefficient) * variable
                    for coefficient, variable in zip(row, self._variables)
                )
                <= float(bound)
            )
        self._temporary_constraints = [
            self._solver.RowConstraint(
                -self._solver.infinity(), self._solver.infinity(), ""
            )
            for _ in range(n_alternatives)
        ]
        self._solver.Minimize(0.0)
        self.possible_preference = np.ones(
            (n_alternatives, n_alternatives), dtype=np.bool_
        )
        np.fill_diagonal(self.possible_preference, False)
        self._active = np.arange(n_alternatives, dtype=np.int64)
        self._update_candidates()

    def _is_feasible(self, preferences: list[tuple[int, int]]) -> bool:
        """Test strict comparisons, restoring temporary LP rows afterward.

        Parameters
        ----------
        preferences : list[tuple[int, int]]
            Simultaneous epsilon-separated (preferred, other) comparisons. The caller supplies
            at most n_alternatives rows, with the LP objective set to zero.

        Returns
        -------
        bool
            Whether one weight vector satisfies every comparison and the
            current permanent constraints.
        """
        for constraint_idx, (preferred, other) in enumerate(preferences):
            constraint = self._temporary_constraints[constraint_idx]
            row = self.consequences[other] - self.consequences[preferred]
            for variable, coefficient in zip(self._variables, row):
                constraint.SetCoefficient(variable, float(coefficient))
            constraint.SetBounds(-self._solver.infinity(), -self.epsilon)
        try:
            status = self._solver.Solve()
            if status == pywraplp.Solver.INFEASIBLE:
                return False
            if status != pywraplp.Solver.OPTIMAL:
                raise RuntimeError(f"LP solver failed with status {status}.")
            return True
        finally:
            for constraint in self._temporary_constraints[: len(preferences)]:
                constraint.SetBounds(-self._solver.infinity(), self._solver.infinity())

    def _update_candidates(self) -> None:
        """Recompute epsilon-feasible directions and strictly optimal candidates.

        Possible directions attain at least epsilon utility advantage.
        Candidate tests require one common vector beating all competitors by
        at least epsilon, as in the author's common-margin formulation.
        """
        n_alternatives = self.consequences.shape[0]
        for preferred, other in self.history:
            self.possible_preference[other, preferred] = False
        for first_idx in range(n_alternatives):
            for second_idx in range(first_idx + 1, n_alternatives):
                difference = (
                    self.consequences[first_idx] - self.consequences[second_idx]
                )
                for preferred, other, sign in (
                    (first_idx, second_idx, 1.0),
                    (second_idx, first_idx, -1.0),
                ):
                    if not self.possible_preference[preferred, other]:
                        continue
                    self._solver.Maximize(
                        sum(
                            float(sign * coefficient) * variable
                            for coefficient, variable in zip(
                                difference, self._variables
                            )
                        )
                    )
                    status = self._solver.Solve()
                    if status != pywraplp.Solver.OPTIMAL:
                        raise RuntimeError(f"LP solver failed with status {status}.")
                    self.possible_preference[preferred, other] = (
                        self._solver.Objective().Value() >= self.epsilon
                    )
        self._solver.Minimize(0.0)
        active = []
        for alternative_idx in self._active:
            if self._is_feasible(
                [
                    (alternative_idx, other_idx)
                    for other_idx in range(n_alternatives)
                    if other_idx != alternative_idx
                ]
            ):
                active.append(alternative_idx)
        self._active = np.array(active, dtype=np.int64)
        if not active:
            raise ValueError("No possibly optimal alternative is feasible.")

    def active_alternatives(self) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Return candidate indices that can beat every competitor by epsilon.

        Returns
        -------
        numpy.ndarray
            Indices certified by LP, independently of sampled frequencies.
        """
        return self._active.copy()

    def _questions(self) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
        """List eligible pairs for which both strict orderings remain possible."""
        alternatives = (
            range(self.consequences.shape[0])
            if self.method == "E-POA" and self._active.size != 2
            else self._active
        )
        questions = (
            [
                (int(first_idx), int(second_idx))
                for first_idx, second_idx in combinations(alternatives, 2)
                if self.possible_preference[first_idx, second_idx]
                and self.possible_preference[second_idx, first_idx]
            ]
            if self._active.size > 1
            else []
        )
        return np.array(questions, dtype=np.int64).reshape(-1, 2)

    def sample_models(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Sample feasible normalized weights with a uniform target.

        Returns
        -------
        numpy.ndarray
            Retained weights, shaped ``(n_samples, n_criteria)``.
            Generator state advances on every call. Thinning is 10, matching
            optimized FITradeoff.

        Raises
        ------
        ValueError
            No strictly interior sampling start can be found in the reduced
            weight region.
        """
        return sample_weights(
            self._coefficients @ self._sampling_transformation,
            self._bounds - self._coefficients @ self._sampling_shift,
            self._sampling_transformation,
            self._sampling_shift,
            self._sampling_random,
            self.n_samples,
        )

    def question_scores(
        self,
        samples: np.ndarray[tuple[int, int], np.dtype[np.float64]] | None = None,
    ) -> QuestionScores:
        """Evaluate every admissible question for a POA scoring heuristic.

        Parameters
        ----------
        samples : numpy.ndarray or None, optional
            Feasible weights for E-POA probability estimation. When
            omitted, fresh samples are drawn. Supplied samples allow identical
            sample inputs when validating against another implementation.

        Returns
        -------
        QuestionScores
            Candidate pairs, successor counts, probabilities, and final scores.

        Raises
        ------
        ValueError
            RAND-P has no POA scoring rule.
        """
        if self.method == "RAND-P":
            raise ValueError("RAND-P selects questions without POA scores.")
        questions = self._questions()
        counts = np.zeros((len(questions), 2), dtype=np.int64)
        probabilities = None
        if self.method == "E-POA" and len(questions):
            if samples is None:
                samples = self.sample_models()
            sampled_values = samples @ self.consequences.T
            probabilities = np.zeros(len(questions))
        try:
            for candidate in self._active:
                candidate_constraints = iter(self._temporary_constraints[:-1])
                for other_idx in range(self.consequences.shape[0]):
                    if candidate == other_idx:
                        continue
                    constraint = next(candidate_constraints)
                    difference = (
                        self.consequences[other_idx] - self.consequences[candidate]
                    )
                    for variable, coefficient in zip(self._variables, difference):
                        constraint.SetCoefficient(variable, float(coefficient))
                    constraint.SetBounds(-self._solver.infinity(), -self.epsilon)
                answer_constraint = self._temporary_constraints[-1]
                for question_idx, (first, second) in enumerate(questions):
                    difference = self.consequences[second] - self.consequences[first]
                    for answer_idx, sign in enumerate((1.0, -1.0)):
                        for variable, coefficient in zip(self._variables, difference):
                            answer_constraint.SetCoefficient(
                                variable, float(sign * coefficient)
                            )
                        answer_constraint.SetBounds(
                            -self._solver.infinity(), -self.epsilon
                        )
                        status = self._solver.Solve()
                        if status == pywraplp.Solver.OPTIMAL:
                            counts[question_idx, answer_idx] += 1
                        elif status != pywraplp.Solver.INFEASIBLE:
                            raise RuntimeError(
                                f"LP solver failed with status {status}."
                            )
        finally:
            for constraint in self._temporary_constraints:
                constraint.SetBounds(-self._solver.infinity(), self._solver.infinity())
        for question_idx, (first, second) in enumerate(questions):
            if probabilities is not None:
                first_count = np.count_nonzero(
                    sampled_values[:, first] > sampled_values[:, second]
                )
                second_count = np.count_nonzero(
                    sampled_values[:, second] > sampled_values[:, first]
                )
                tied_count = len(samples) - first_count - second_count
                probabilities[question_idx] = (first_count + 0.5 * tied_count) / len(
                    samples
                )
        if self.method == "E-POA":
            scores = np.zeros(len(questions))
            if probabilities is not None:
                scores = (
                    probabilities * counts[:, 0] + (1.0 - probabilities) * counts[:, 1]
                )
        else:
            scores = counts.max(axis=1).astype(np.float64)
        return QuestionScores(questions, counts, probabilities, scores)

    def select_question(self) -> tuple[int, int]:
        """Select a pair, breaking equal-score ties uniformly at random.

        Returns
        -------
        tuple[int, int]
            Existing alternatives whose ordering is still unresolved.

        Raises
        ------
        QuestionBudgetExceeded
            Multiple candidates remain but no informative comparison is left.
        """
        assessment = None if self.method == "RAND-P" else self.question_scores()
        questions = self._questions() if assessment is None else assessment.questions
        if not len(questions):
            raise QuestionBudgetExceeded("No epsilon-informative comparison remains.")
        if assessment is None:
            selected_idx = self._random.integers(len(questions))
        else:
            best = np.flatnonzero(assessment.scores == assessment.scores.min())
            selected_idx = self._random.choice(best)
        return int(questions[selected_idx, 0]), int(questions[selected_idx, 1])

    def answer(self, preferred: int, other: int) -> None:
        """Add U(preferred) >= U(other) + epsilon and update candidates.

        Parameters
        ----------
        preferred : int
            Preferred alternative's index.
        other : int
            Other alternative's index; a strict epsilon-sized gap is imposed.

        Raises
        ------
        ValueError
            The strict answer is incompatible with the current weight region.
        """
        if not self._is_feasible([(preferred, other)]):
            raise ValueError("The answer is incompatible with the current model.")
        row = self.consequences[other] - self.consequences[preferred]
        self._solver.Add(
            sum(
                float(coefficient) * variable
                for coefficient, variable in zip(row, self._variables)
            )
            <= -self.epsilon
        )
        self._coefficients = np.vstack((self._coefficients, row))
        self._bounds = np.append(self._bounds, -self.epsilon)
        self.history.append((preferred, other))
        self.steps += 1
        self._update_candidates()

    def solve(
        self,
        max_questions: int,
    ) -> int:
        """Simulate epsilon-separated strict answers within a question budget.

        Parameters
        ----------
        max_questions : int
            Nonnegative budget of additional questions for this call.

        Returns
        -------
        int
            Index of the sole remaining possible winner.

        Raises
        ------
        QuestionBudgetExceeded
            The budget expires or no informative pair remains while multiple
            candidates survive. State is retained.
        ValueError
            A simulated comparison has a true utility gap below epsilon;
            strict binary answers cannot represent it at this resolution.
        """
        if self._active.size == 1:
            return int(self._active[0])
        utilities = self.consequences @ self.weights
        for _ in range(max_questions):
            first, second = self.select_question()
            if abs(utilities[first] - utilities[second]) < self.epsilon:
                raise ValueError(
                    "True utility difference is smaller than the strict preference epsilon."
                )
            if utilities[first] > utilities[second]:
                self.answer(first, second)
            else:
                self.answer(second, first)
            if self._active.size == 1:
                return int(self._active[0])
        raise QuestionBudgetExceeded(
            f"No unique winner after {max_questions} additional questions; "
            f"{self._active.size} alternatives remain."
        )
