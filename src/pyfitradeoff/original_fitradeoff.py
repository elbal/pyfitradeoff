from collections.abc import Callable
from enum import Enum, auto
from time import perf_counter, process_time

import numpy as np
from ortools.linear_solver import pywraplp

from .costs import CostRecord, SolverCosts
from .questions import TradeoffQuestion


class InconsistentAnswer(Exception):
    """Signal a rejected answer that would empty the feasible weight space."""


class QuestionBudgetExceeded(Exception):
    """Signal that a budgeted driver stopped with multiple possible winners."""


class Pattern(Enum):
    """Uniform means w[-1] >= 0.5 * w[0]; modal uses the reverse bound."""

    UNIFORM = auto()
    MODAL = auto()


class AlternativeEvaluator:
    """Certify whether a candidate can be best, including ties.

    Parameters
    ----------
    consequences : numpy.ndarray
        Fixed marginal values, shaped (alternatives, criteria).
    pattern : Pattern
        Uniform/modal prior on the last weight relative to the first.
    selected_alternative : int
        Candidate required to be at least as good as every competitor.
    margin : float, optional
        Minimum normalized weight and minimum adjacent weight difference.

    Attributes
    ----------
    is_solved : bool
        Whether the current constraints have a solved or cached certificate.
    is_optimal : bool
        Whether the candidate is feasible when is_solved is true.

    Notes
    -----
    Weights sum to one and follow descending criterion order. The objective
    maximizes the candidate's utility to obtain a supporting weight vector.
    Additional constraints use closed inequalities. A cached optimum remains
    valid when it satisfies a newly added constraint, avoiding another solve.
    """

    def __init__(
        self,
        consequences: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pattern: Pattern,
        selected_alternative: int,
        margin: float = 1e-6,
    ) -> None:
        self.consequences = consequences
        self.pattern = pattern
        self.selected_alternative = selected_alternative
        self.margin = margin
        self.is_solved = False
        self.is_optimal = False
        self._witness = None
        self._solver = pywraplp.Solver.CreateSolver("GLOP")
        n_weights = consequences.shape[1]
        self._weights = [
            self._solver.NumVar(margin, 1.0, f"w[{weight_idx}]")
            for weight_idx in range(n_weights)
        ]
        self._solver.Add(sum(self._weights) == 1.0)
        for weight_idx in range(n_weights - 1):
            self._solver.Add(
                self._weights[weight_idx] - self._weights[weight_idx + 1] >= margin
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
        self._solver.Maximize(
            sum(
                float(coefficient) * weight
                for coefficient, weight in zip(
                    consequences[selected_alternative], self._weights
                )
            )
        )

    def add_constraint(
        self, j: int, h: int, a_j: float, a_h: float, b_jh: float
    ) -> pywraplp.Constraint:
        """Add a_j * w[j] + a_h * w[h] <= b_jh and invalidate affected state.

        Parameters
        ----------
        j, h : int
            Distinct weight indices.
        a_j, a_h : float
            Corresponding coefficients.
        b_jh : float
            Closed upper bound.

        Returns
        -------
        ortools.linear_solver.pywraplp.Constraint
            Added row, which the engine can disable if an answer is rejected.

        Notes
        -----
        A cached optimum satisfying the row remains optimal for the unchanged
        objective. Otherwise call solve() before reading the supporting weights.
        """
        constraint = self._solver.RowConstraint(-self._solver.infinity(), b_jh, "")
        constraint.SetCoefficient(self._weights[j], a_j)
        constraint.SetCoefficient(self._weights[h], a_h)
        self.is_solved = (
            self._witness is not None
            and a_j * self._witness[j] + a_h * self._witness[h] <= b_jh
        )
        if not self.is_solved:
            self._witness = None
        return constraint

    def solve(self, costs: CostRecord | None = None) -> None:
        """Update feasibility and the supporting vector, reusing valid optima.

        Parameters
        ----------
        costs : CostRecord or None, optional
            Increment its LP count only when the native solver is called.

        Raises
        ------
        RuntimeError
            The LP reports a status other than optimal or infeasible.
        """
        if self.is_solved:
            return
        if costs is not None:
            costs.lp_solves += 1
        status = self._solver.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.INFEASIBLE):
            raise RuntimeError(f"Candidate LP failed with status {status}.")
        self.is_optimal = status == pywraplp.Solver.OPTIMAL
        self._witness = (
            np.fromiter(
                (weight.solution_value() for weight in self._weights),
                dtype=np.float64,
                count=len(self._weights),
            )
            if self.is_optimal
            else None
        )
        self.is_solved = True

    @property
    def weights(self) -> np.ndarray[tuple[int], np.dtype[np.float64]] | None:
        """Return a copy of the current supporting vector, or None if unavailable.

        Returns
        -------
        numpy.ndarray or None
            Normalized weights certifying candidate optimality. Mutating the
            returned array does not alter the cached LP certificate.
        """
        return self._witness.copy() if self.is_solved and self.is_optimal else None


class FITradeoff:
    """Run the original FITradeoff elicitation engine without input or output.

    Parameters
    ----------
    consequences : numpy.ndarray
        Fixed v_j(x_ij), shaped (alternatives, criteria). Higher values are
        preferred; worst and best reference levels have values 0 and 1.
        Nonlinear criterion functions are supported through evaluated values.
    pattern : Pattern
        Known uniform/modal prior, established before intercriterion
        elicitation. Columns must already follow descending swing-weight order.
    margin : float, optional
        Minimum weight and minimum adjacent weight difference. This is not
        a minimum utility difference for answers or candidate optimality.
    measure_costs : bool, optional
        Enable all timing and operation counts; disabled by default.

    Attributes
    ----------
    pattern : Pattern
        Uniform if the last reference weight is at least half the first;
        modal otherwise. Both LP prior bounds are closed.
    steps : int
        Number of completed questions.
    winner : int or None
        Sole remaining candidate's index, or None while unresolved.
    problems : dict[int, AlternativeEvaluator]
        Supporting LPs for the surviving potentially optimal alternatives.
    lower_ratio_bounds, upper_ratio_bounds : numpy.ndarray
        Current bounds on w[j + 1] / w[j].
    constraint_list : list[numpy.ndarray]
        Answer rows satisfying row @ w <= 0, in question order.
    costs : SolverCosts or None
        Initialization, per-question and total measurements, if enabled.

    Raises
    ------
    ValueError
        The initial weight constraints admit no candidate.

    Notes
    -----
    Call next_question() and supply its answer through answer(). The same
    engine supports real decisions and simulations; no reference solution is
    supplied to it. Value-function construction, simulation, budgets and plots
    belong to callers. Answers and candidate optimality allow equality, so
    boundary ties can prevent a unique remaining candidate.
    """

    def __init__(
        self,
        consequences: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pattern: Pattern,
        margin: float = 1e-6,
        *,
        measure_costs: bool = False,
    ) -> None:
        self.costs = SolverCosts() if measure_costs else None
        self._current_cost = (
            self.costs.initialization if self.costs is not None else None
        )
        if self.costs is not None:
            start_elapsed = perf_counter()
            start_cpu = process_time()
        self.consequences = consequences
        if not isinstance(pattern, Pattern):
            raise TypeError(
                "Supply a Pattern to the engine; reference weights belong to run_simulation()."
            )
        self.margin = margin
        self.pattern = pattern
        self.steps = 0
        self._pending_question = None
        self._question_cost = None
        self.problems = {}
        for alternative_idx in range(consequences.shape[0]):
            problem = AlternativeEvaluator(
                consequences, self.pattern, alternative_idx, margin
            )
            problem.solve(self._current_cost)
            if problem.is_optimal:
                self.problems[alternative_idx] = problem
        self.lower_ratio_bounds = np.zeros(consequences.shape[1] - 1)
        self.upper_ratio_bounds = np.ones(consequences.shape[1] - 1)
        self.constraint_list = []
        if not self.problems:
            raise ValueError("The initial weight constraints are infeasible.")
        self.winner = next(iter(self.problems)) if len(self.problems) == 1 else None
        if self.costs is not None:
            self.costs.initialization.elapsed_seconds = perf_counter() - start_elapsed
            self.costs.initialization.cpu_seconds = process_time() - start_cpu
        self._current_cost = None

    def solve(
        self, respond: Callable[[TradeoffQuestion], bool], max_questions: int
    ) -> int:
        """Run elicitation using a caller-supplied source of answers.

        Parameters
        ----------
        respond : callable
            Receives a TradeoffQuestion and returns whether its first profile
            is at least as good as the second. The caller may use a reference
            solution, a decision maker, or another application for the answer.
        max_questions : int
            Nonnegative number of additional accepted answers allowed.

        Returns
        -------
        int
            Sole remaining candidate, including zero-question completion.

        Raises
        ------
        QuestionBudgetExceeded
            Multiple candidates remain after the budget. State is retained.

        Notes
        -----
        Responding is outside the measured engine operations, so user waiting
        is excluded. Asynchronous applications use next_question()/answer()
        directly instead of blocking inside this convenience loop.
        """
        if self.winner is not None:
            return self.winner
        for _ in range(max_questions):
            winner = self.answer(respond(self.next_question()))
            if winner is not None:
                return winner
        raise QuestionBudgetExceeded(
            f"No unique winner after {max_questions} additional questions; "
            f"{len(self.problems)} alternatives remain."
        )

    def next_question(self) -> TradeoffQuestion:
        """Generate a question, or return the question awaiting an answer.

        Returns
        -------
        TradeoffQuestion
            Two hypothetical profiles in marginal-value coordinates. Call
            only while winner is None. Repeated calls before answer() reuse
            the pending question without sampling, fitting or advancing RNGs.

        Notes
        -----
        Timing excludes time spent waiting for the caller's answer. A failed
        generation attempt retains its measurements when costs are enabled.
        """
        if self._pending_question is not None:
            return self._pending_question
        if self.costs is not None:
            self._current_cost = CostRecord()
            self._question_cost = self._current_cost
            self.costs.questions.append(self._current_cost)
            start_elapsed = perf_counter()
            start_cpu = process_time()
        try:
            self._pending_question = TradeoffQuestion(*self._select_question())
        finally:
            if self._current_cost is not None:
                self._current_cost.elapsed_seconds = perf_counter() - start_elapsed
                self._current_cost.cpu_seconds = process_time() - start_cpu
                self._current_cost = None
        return self._pending_question

    def answer(self, prefer_first: bool) -> int | None:
        """Apply a closed preference to the pending question.

        Parameters
        ----------
        prefer_first : bool
            True means the first hypothetical profile is at least as good
            as the second; False gives the reverse closed comparison.

        Returns
        -------
        int or None
            Sole remaining candidate after this answer, or None if unresolved.

        Raises
        ------
        InconsistentAnswer
            No candidate remains feasible. The answer is rejected and previous
            constraints, candidates and pending question are retained.

        Notes
        -----
        Call after next_question(). The question count increases only after
        an accepted answer. Failed answer attempts retain their costs but do
        not alter the previously accepted preference information.
        """
        question = self._pending_question
        weight_idx, ratio = question.criterion_idx, question.ratio
        first_coefficient, second_coefficient = (
            (-ratio, 1.0) if prefer_first else (ratio, -1.0)
        )
        if self.costs is not None:
            self._current_cost = self._question_cost
            start_elapsed = perf_counter()
            start_cpu = process_time()
        staged = []
        try:
            try:
                for problem in self.problems.values():
                    previous = problem._witness, problem.is_solved, problem.is_optimal
                    constraint = problem.add_constraint(
                        weight_idx,
                        weight_idx + 1,
                        first_coefficient,
                        second_coefficient,
                        0.0,
                    )
                    staged.append((problem, constraint, previous))
                    problem.solve(self._current_cost)
                if not any(problem.is_optimal for problem in self.problems.values()):
                    raise InconsistentAnswer(
                        "This answer contradicts the accepted preference information."
                    )
            except Exception:
                for problem, constraint, previous in staged:
                    constraint.SetBounds(
                        -problem._solver.infinity(), problem._solver.infinity()
                    )
                    problem._witness, problem.is_solved, problem.is_optimal = previous
                raise
            self.problems = {
                candidate: problem
                for candidate, problem in self.problems.items()
                if problem.is_optimal
            }
            if prefer_first:
                self.upper_ratio_bounds[weight_idx] = ratio
            else:
                self.lower_ratio_bounds[weight_idx] = ratio
            row = np.zeros(self.consequences.shape[1])
            row[weight_idx : weight_idx + 2] = first_coefficient, second_coefficient
            self.constraint_list.append(row)
            self.steps += 1
            self._pending_question = None
            self.winner = next(iter(self.problems)) if len(self.problems) == 1 else None
            if self._current_cost is not None:
                self._current_cost.questions += 1
        finally:
            if self._current_cost is not None:
                self._current_cost.elapsed_seconds += perf_counter() - start_elapsed
                self._current_cost.cpu_seconds += process_time() - start_cpu
                self._current_cost = None
        return self.winner

    @property
    def constraint_matrix(self) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        """Return all answer rows as a newly allocated matrix.

        Returns
        -------
        numpy.ndarray
            Shape (steps, criteria), satisfying matrix @ w <= 0. With no
            answers the result has zero rows and the original criterion count.
        """
        return (
            np.array(self.constraint_list)
            if self.constraint_list
            else np.empty((0, self.consequences.shape[1]))
        )

    def active_alternatives(self) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Return surviving candidate indices in original alternative order.

        Returns
        -------
        numpy.ndarray
            Candidates certified by LP, including alternatives that can tie.
        """
        return np.fromiter(self.problems, dtype=np.int64, count=len(self.problems))

    def _select_question(self) -> tuple[int, float]:
        """Choose the original uniform/modal adjacent-ratio search question."""
        lower = self.lower_ratio_bounds
        upper = self.upper_ratio_bounds
        selected_idx = None
        if self.pattern == Pattern.UNIFORM:
            fresh = (upper == 1.0) & (lower == 0.0)
            if fresh.any():
                selected_idx = int(fresh.argmax())
                ratio = 0.75
            halfway = (len(upper) + 1) // 2
            refined = (upper[:halfway] == 1.0) & (lower[:halfway] == 0.75)
            if refined.any():
                selected_idx = int(refined.argmax())
                ratio = 0.875
        if selected_idx is None:
            selected_idx = int((upper - lower).argmax())
            ratio = 0.5 * (upper[selected_idx] + lower[selected_idx])
        return selected_idx, float(ratio)
