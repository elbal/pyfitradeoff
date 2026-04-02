from enum import Enum, auto
import numpy as np
from numpy import typing as npt
from ortools.linear_solver import pywraplp


class BestAlternativeFound(Exception):
    """
    Exception raised if the best alternative has already been found.
    """


class Pattern(Enum):
    """
    Weights vector pattern.

    If it is uniform all the weights are similar, if it is modal the first
    weights are way larger than the last ones.
    """
    UNIFORM = auto()
    MODAL = auto()


class AlternativeEvaluator:
    """
    Optimization problem that, given a set of alternatives, finds if a
    selected alternative can be the best one.

    One alternative (i) can be the best one if, given its consequences C[i, :],
    a weight vector (w) exists such that:

    C[i, :] @ w >= C[k, :] @ w for every other alternative k

    Other constraints:

    sum(w) = 1

    w[j] >= margin

    w[j] >= w[j+1] for every j (weights are ordered)

    And:

    0.5*w[0] <= w[-1] (uniform pattern)

    or

    0.5*w[0] >= w[-1] (modal pattern)


    Constraints of type:

    a[j]*w[j]+a[h]*w[h] <= b[j, h]

    Can also be imposed to restrict the space of feasible weight vectors.

    Parameters
    ----------
    consequences : npt.NDArray[np.float64]
        Matrix of consequences.
    pattern : Pattern
        Pattern type.
    selected_alternative : int
        Index of the selected alternative.

    Attributes
    ----------
    consequences : npt.NDArray[np.float64]
        Matrix of consequences.
    pattern : Pattern
        Pattern type.
    selected_alternative : int
        Index of the selected alternative.
    is_solved : bool
        Has the problem been solved.
    is_optimal : bool
        Is there a weight vector making the selected alternative the best one.
    """
    def __init__(
            self, consequences: npt.NDArray[np.float64], pattern: Pattern,
            selected_alternative: int, margin: float = 1e-6):
        self.consequences = consequences
        self.pattern = pattern
        self.selected_alternative = selected_alternative
        self.margin = margin
        self._solver = pywraplp.Solver.CreateSolver("GLOP")
        self.is_solved = False
        self.is_optimal = False

        n_weights = self.consequences.shape[1]
        self._weights = [
            self._solver.NumVar(self.margin, 1.0, f"w[{j}]")
            for j in range(n_weights)]
        self._solver.Add(sum(self._weights) == 1)
        for i in range(n_weights-1):
            self._solver.Add(
                self._weights[i]-self._weights[i+1] >= self.margin)

        if self.pattern == Pattern.UNIFORM:
            self._solver.Add(0.5 * self._weights[0] - self._weights[-1] <= 0)
        elif self.pattern == Pattern.MODAL:
            self._solver.Add(-0.5 * self._weights[0] + self._weights[-1] <= 0)

        diffs = (
                self.consequences
                - self.consequences[self.selected_alternative])
        for diff in diffs:
            self._solver.Add(
                sum(d*w for d, w in zip(diff, self._weights)) <= 0)

        selected_cons = self.consequences[self.selected_alternative]
        self._solver.Maximize(
            sum(c*w for c, w in zip(selected_cons, self._weights)))

    def add_constraint(
            self, j: int, h: int, a_j: float, a_h: float, b_jh: float):
        """
        Add a constraints of the type a[j]*w[j]+a[h]*w[h] <= b[j, h]

        Parameters
        ----------
        j : int
            Index of the first weight.
        h : int
            Index of the second weight.
        a_j : float
            First weight parameter.
        a_h : float
            Second weight parameter.
        b_jh : float
            Constant component.
        """
        self._solver.Add(self._weights[j]*a_j + self._weights[h]*a_h <= b_jh)
        self.is_solved = False

    def solve(self):
        """
        Solve the optimization problem.
        """
        self.is_optimal = self._solver.Solve() == pywraplp.Solver.OPTIMAL
        self.is_solved = True

    @property
    def weights(self) -> npt.NDArray[np.float64] | None:
        """
        Weight vector making the selected alternative the best one.
        Returns None if the problem has not been solved yet or no weight
        vector can make the selected alternative the best one.

        Returns
        -------
        npt.NDArray[np.float64] | None
            Weight vector making the selected alternative the best one.
        """
        if self.is_optimal and self.is_solved:
            return np.array([w.solution_value() for w in self._weights])
        return None

    def print_problem(self):
        """
        Print the optimization problem's objective function and constraints.
        """
        print(self._solver.ExportModelAsLpFormat(False))


class FITradeoff:
    """
    Elicitation method that, given a set of alternatives, asks a Decision Maker
    (DM) questions to identify the best one.

    One alternative (i) is the best one if, given its consequences C[i, :] and
    the DM weight vector (w):

    C[i, :] @ w >= C[k, :] @ w for every other alternative k

    The questions asked of the DM compare hypothetical alternatives but can be
    rewritten ad questions about the weight vector. They generate linear
    constraints that reduce the space of feasible weight vectors.

    Initial assumptions:

    - The weights are ordered.
    - It is known if all the weights are similar (uniform pattern), or the
      first weights are way larger than the last ones (modal pattern).

    Reference:

    https://www.sciencedirect.com/science/article/pii/S0377221715008140

    Parameters
    ----------
    consequences : npt.NDArray[np.float64]
        Matrix of consequences.
    weights : npt.NDArray[np.float64]
        Weight vector.
    margin : float
        Minimum weight and minimum difference between weights.
    verbose : bool
        Should it print messages and graphs for each question asked.

    Attributes
    ----------
    consequences : npt.NDArray[np.float64]
        Matrix of consequences.
    weights : npt.NDArray[np.float64]
        Weight vector.
    pattern : Pattern
        Pattern type.
    steps: int
        Number of optimization steps that took place.
    problems : Dict[int, AlternativeEvaluator]
        Optimization problems, one for each potentially optimal alternative.
    lower_ratio_bounds : npt.NDArray[np.float64]
        Lower bounds for the ratio between subsequent weights.
    upper_ratio_bounds : npt.NDArray[np.float64]
        Upper bounds for the ratio between subsequent weights.

    Raises
    ------
    ValueError
        Exception raised if the weight vector is not sorted in descending
        order.
    """
    def __init__(
            self, consequences: npt.NDArray[np.float64],
            weights: npt.NDArray[np.float64], margin: float = 1e-6,
            verbose: bool = False):
        self.consequences = consequences
        self._margin = margin
        self._verbose = verbose
        self.steps = 0
        self.weights = weights
        if np.any(self.weights[:-1]-self.weights[1:] < self._margin):
            raise ValueError(
                f"The weight vector must be sorted in descending order with "
                f"at least a difference of _margin ({self._margin}) between "
                f"weights.")
        if self.weights[-1] < self._margin:
            raise ValueError(
                f"The smallest weight must be at least equal to the _margin "
                f"({self._margin}).")

        if self.weights[-1] >= 0.5 * self.weights[0]:
            self.pattern = Pattern.UNIFORM
        else:
            self.pattern = Pattern.MODAL
        n_consequences = consequences.shape[0]
        self.problems = {}
        for i in range(n_consequences):
            self.problems[i] = AlternativeEvaluator(
                consequences=self.consequences, pattern=self.pattern,
                selected_alternative=i, margin=margin)

        n_weights = self.consequences.shape[1]
        self.lower_ratio_bounds = np.zeros(n_weights-1)
        self.upper_ratio_bounds = np.ones(n_weights-1)
        self.constraint_list = []

        for idx in list(self.problems):
            self.problems[idx].solve()
            if not self.problems[idx].is_optimal:
                del self.problems[idx]

    def step(self):
        """
        Ask the DM a question and reduce the set of potentially optimal
        alternatives.

        Raises
        ------
        BestAlternativeFound
            Exception raised if the best alternative has already been found.
        """
        if len(self.problems) == 1:
            raise BestAlternativeFound(
                f"The best alternative "
                f"{self.active_alternatives()[0]} "
                f"has already been found")

        if self._verbose:
            print(f"Step: {self.steps}")
            print(
                f"Potentially optimal alternatives: "
                f"{self.active_alternatives()}")
            print("")

        i, ki = self._select_question()
        a_j, a_h = self._ask_question(i, ki)

        for idx in list(self.problems):
            problem = self.problems[idx]
            problem.add_constraint(i, i+1, a_j, a_h, 0.0)
            problem.solve()
            if not problem.is_optimal:
                del self.problems[idx]

        n_weights = self.consequences.shape[1]
        row = np.zeros(n_weights)
        row[i] = a_j
        row[i+1] = a_h
        self.constraint_list.append(row)

        self.steps += 1

    @property
    def constraint_matrix(self) -> npt.NDArray[np.float64]:
        """
        Return all DM constraints as a matrix A where A @ w <= 0.

        Returns
        -------
        npt.NDArray[np.float64]
            Constraint matrix.
        """
        if not self.constraint_list:
            return np.empty((0, self.consequences.shape[1]))
        return np.array(self.constraint_list)

    def active_alternatives(self) -> npt.NDArray[np.int64]:
        """
        Return the indexes of the potentially optimal alternatives.

        Returns
        -------
        npt.NDArray[np.int64]
            Indexes of the potentially optimal alternatives.
        """
        return np.array(list(self.problems.keys()))

    def _select_question(self) -> tuple[int, float]:
        lb = self.lower_ratio_bounds
        ub = self.upper_ratio_bounds
        i = None
        if self.pattern == Pattern.UNIFORM:
            fresh_mask = (ub == 1.0) & (lb == 0.0)
            if fresh_mask.any():
                i = np.where(fresh_mask)[0][0]
                ki = 0.75

            halfway = (len(ub)+1) // 2
            mid_mask = (ub[:halfway] == 1.0) & (lb[:halfway] == 0.75)
            if mid_mask.any():
                i = np.where(mid_mask)[0][0]
                ki = 0.875

        if i is None:
            i = np.argmax(ub - lb)
            ki = (ub[i]+lb[i]) / 2

        return int(i), float(ki)

    def _ask_question(self, i, ki) -> tuple[float, float]:
        is_below = (ki*self.weights[i]) >= self.weights[i+1]
        if is_below:
            # ki*w[i] >= w[i+1]
            self.upper_ratio_bounds[i] = ki
            a_j = - ki
            a_h = 1.0
        else:
            # ki*w[i] <= w[i+1]
            self.lower_ratio_bounds[i] = ki
            a_j = ki
            a_h = - 1.0

        return float(a_j), float(a_h)
