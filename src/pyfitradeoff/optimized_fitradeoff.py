from enum import Enum, auto
import hopsy
import numpy as np
from numpy import typing as npt
from matplotlib import pyplot as plt
from ortools.linear_solver import pywraplp
import scipy as sp
from sklearn.linear_model import LogisticRegression
from .original_fitradeoff import FITradeoff, Pattern


class _FullRecallClassifier:
    def __init__(self):
        self._epsilon = 1e-6
        self.coef_ = np.full((1, 2), np.nan)

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.bool_]):
        if (X[:, 0] == 0).any():
            raise ValueError(
                "Classification impossible: w_i contains zero values.")

        X_true = X[y]
        all_slopes = X_true[:, 1] / X_true[:, 0]
        candidate_slopes = np.array([
            np.min(all_slopes) - self._epsilon,
            np.max(all_slopes) + self._epsilon])
        candidate_coef = np.stack([-candidate_slopes, np.ones(2)], axis=0)
        candidate_coef[:, 1] *= -1

        predictions = (X @ candidate_coef) >= 0
        accuracies = np.mean(predictions == y[:, None], axis=0)
        self.coef_ = candidate_coef[:, np.argmax(accuracies)][np.newaxis, :]

        return self

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        return (X @ self.coef_[0]) >= 0


class _RatioFinder:
    def __init__(
            self, consequences: npt.NDArray[np.float64], pattern: Pattern,
            lower_ratios: npt.NDArray[np.float64],
            upper_ratios: npt.NDArray[np.float64],
            selected_alternative: int, i: int, margin: float = 1e-6):
        self._solver = pywraplp.Solver.CreateSolver("GLOP")
        n_weights = consequences.shape[1]

        self._y = [
            self._solver.NumVar(0, self._solver.infinity(), f"y[{j}]")
            for j in range(n_weights)]
        self._t = self._solver.NumVar(0, self._solver.infinity(), "t")

        self._solver.Add(sum(self._y) == self._t)

        for j in range(n_weights):
            self._solver.Add(self._y[j] >= margin * self._t)

        for j in range(n_weights-1):
            self._solver.Add(
                self._y[j] - self._y[j+1] >= margin * self._t)
            self._solver.Add(self._y[j+1] >= lower_ratios[j] * self._y[j])
            self._solver.Add(self._y[j+1] <= upper_ratios[j] * self._y[j])

        if pattern == Pattern.UNIFORM:
            self._solver.Add(0.5*self._y[0] - self._y[-1] <= 0)
        elif pattern == Pattern.MODAL:
            self._solver.Add(-0.5*self._y[0] + self._y[-1] <= 0)

        diffs = consequences[selected_alternative] - consequences
        for diff in diffs:
            self._solver.Add(
                sum(d * y_j for d, y_j in zip(diff, self._y)) >= 0)

        self._solver.Add(self._y[i] == 1.0)

        self._objective = self._solver.Objective()
        self._objective.SetCoefficient(self._y[i+1], 1.0)

    def solve(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        self._objective.SetMinimization()
        status = self._solver.Solve()
        if status != pywraplp.Solver.OPTIMAL:
            raise ValueError(
                f"The optimization problem is infeasible, cannot find "
                f"additional weights.")
        t_min = self._t.solution_value()
        weights_min = np.array([y_j.solution_value()/t_min for y_j in self._y])

        self._objective.SetMaximization()
        self._solver.Solve()
        t_max = self._t.solution_value()
        weights_max = np.array([y_j.solution_value()/t_max for y_j in self._y])

        return weights_min, weights_max


class Method(Enum):
    """
    Method used in the Optimized FITradeoff.
    """
    LR = auto()
    FR = auto()


class OptFITradeoff(FITradeoff):
    """
    Elicitation method that, given a set of alternatives, uses machine learning
    methods to ask a Decision Maker (DM) questions to identify the best one.

    Parameters
    ----------
    consequences : npt.NDArray[np.float64]
        Matrix of consequences.
    weights : npt.NDArray[np.float64]
        Weight vector.
    margin : float
        Minimum weight and minimum difference between weights.
    prune_threshold : float
        Minimum specificity required to use the full recall method instead of
        the logistic regression.
    verbose : bool
        Should it print messages and graphs for each question asked.
    plot : bool
        Should it plot the simulated weights and the proposed separation line
        for each question.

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
            weights: npt.NDArray[np.float64], method: str | Method = Method.LR,
            margin: float = 1e-6, prune_threshold: float = 0.20,
            verbose: bool = False, plot: bool = False):
        super().__init__(consequences=consequences, weights=weights,
                         margin=margin, verbose=verbose)
        self._prune_threshold = prune_threshold
        if isinstance(method, str):
            try:
                self.method = Method[method.upper()]
            except KeyError:
                raise ValueError(
                    f"Method must be 'LR' or 'FR', not '{method}'")
        elif isinstance(method, Method):
            self.method = method
        else:
            raise TypeError(
                f"method must be a string or Method Enum, not {type(method)}")
        self._plot = plot
        self._rng = hopsy.RandomNumberGenerator(seed=42)
        self._n_samples = 100_000
        self._last_question = None

        n_weights = consequences.shape[1]
        self._A_eq = np.ones((1, n_weights), dtype=np.float64)
        self._b_eq = np.array([1.0], dtype=np.float64)

        A_blocks = []
        b_blocks = []

        A_order = np.zeros((n_weights-1, n_weights), dtype=np.float64)
        for i in range(n_weights-1):
            A_order[i, i] = - 1.0
            A_order[i, i+1] = 1.0
        A_blocks.append(A_order)
        b_blocks.append(np.full(n_weights - 1, -self._margin, dtype=np.float64))

        A_pattern = np.zeros((1, n_weights), dtype=np.float64)
        if self.pattern == Pattern.UNIFORM:
            A_pattern[0, 0] = 0.5
            A_pattern[0, -1] = - 1.0
        else:
            A_pattern[0, 0] = - 0.5
            A_pattern[0, -1] = 1.0
        A_blocks.append(A_pattern)
        b_blocks.append(np.zeros(1, dtype=np.float64))

        A_blocks.append(np.eye(n_weights, dtype=np.float64))
        b_blocks.append(np.ones(n_weights, dtype=np.float64))

        A_blocks.append(-np.eye(n_weights, dtype=np.float64))
        b_blocks.append(np.full(n_weights, -self._margin, dtype=np.float64))

        self._A_base = np.vstack(A_blocks)
        self._b_base = np.concatenate(b_blocks)

        n_alternatives = consequences.shape[0]
        self._A_extra = []
        self._b_extra = np.zeros(n_alternatives, dtype=np.float64)
        for i in range(n_alternatives):
            self._A_extra.append(consequences - consequences[i])

    def _select_question(self) -> tuple[int, float]:
        simulated_weights, simulated_best = self._simulate_weights(
            A=self._A_base, b=self._b_base)

        active = self.active_alternatives()
        counts = np.bincount(simulated_best, minlength=active.max() + 1)
        least_common_best = active[counts[active].argmin()]

        extra_weights = [self.problems[least_common_best].weights]
        extra_best = [least_common_best]

        ask_again = False
        for i in range(self.weights.size-1):
            finder = _RatioFinder(
                consequences=self.consequences, pattern=self.pattern,
                lower_ratios=self.lower_ratio_bounds,
                upper_ratios=self.upper_ratio_bounds,
                selected_alternative=least_common_best, i=i,
                margin=self._margin)
            try:
                w_min, w_max = finder.solve()

                extra_weights.extend([w_min, w_max])
                extra_best.extend([least_common_best, least_common_best])
            except ValueError:
                ask_again = True

        simulated_weights = np.vstack((simulated_weights, *extra_weights))
        simulated_best = np.append(simulated_best, extra_best)

        best_lr_score = - 1.0
        best_lr_i = 0
        best_lr_ki = 1.0
        y = simulated_best == least_common_best
        model_lr = LogisticRegression(
            C=np.inf, class_weight="balanced", fit_intercept=False)

        best_fr_specificity = - 1.0
        best_fr_i = 0
        best_fr_ki = 1.0
        if self.method == Method.FR:
            model_fr = _FullRecallClassifier()

        n_pos = np.sum(y)
        n_neg = np.sum(~y)
        for i in range(self.weights.size-1):
            X = simulated_weights[:, [i, i+1]]

            model_lr.fit(X=X, y=y)
            a0, a1 = model_lr.coef_[0]
            if a1 == 0 or a0/a1 >= 0:
                ki = self.lower_ratio_bounds[i] + self.upper_ratio_bounds[i]
                ki = ki / 2.0
                y_pred_lr = X[:, 1] > ki * X[:, 0]
            else:
                ki = -a0 / a1
                y_pred_lr = model_lr.predict(X)
            tp_b = np.sum(y_pred_lr & y)
            tn_b = np.sum(~y_pred_lr & ~y)
            score_lr = 0.5 * (tp_b/n_pos+tn_b/n_neg)
            if score_lr < 0.5:
                score_lr = 1.0 - score_lr
            if score_lr > best_lr_score:
                best_lr_score = score_lr
                best_lr_i = i
                best_lr_ki = ki
            if i == self._last_question:
                last_question_ki = ki

            if self.method == Method.FR:
                model_fr.fit(X=X, y=y)
                y_pred_fr = model_fr.predict(X)
                tn_fr = np.sum(~y_pred_fr & ~y)
                specificity_fr = tn_fr / n_neg
                if specificity_fr > best_fr_specificity:
                    a0, a1 = model_fr.coef_[0]
                    if a1 == 0:
                        raise ZeroDivisionError(
                            f"Vertical decision boundary detected for indices "
                            f"({i}, {i+1}) in FR. The coefficient a1 is zero.")
                    ki = - a0 / a1
                    if ki <= 0:
                        raise ValueError(
                            f"Invalid decision boundary detected for indices "
                            f"({i}, {i+1}) in FR. The slope ki must be "
                            f"positive, but got {ki}.")
                    best_fr_specificity = specificity_fr
                    best_fr_i = i
                    best_fr_ki = ki
        select_fr = (
                self.method == Method.FR
                and best_fr_specificity > self._prune_threshold)
        if select_fr:
            best_i = best_fr_i
            best_ki = best_fr_ki
        else:
            best_i = best_lr_i
            best_ki = best_lr_ki
        if ask_again:
            best_i = self._last_question
            best_ki = last_question_ki

        if self._plot:
            self._plot_simulation(
                X=simulated_weights[:, [best_i, best_i+1]], y=y, i=best_i,
                ki=best_ki)

        return int(best_i), float(best_ki)

    def _ask_question(self, i: int, ki: float) -> tuple[float, float]:
        a_j, a_h = super()._ask_question(i, ki)
        self._last_question = i

        row = np.zeros(self.consequences.shape[1])
        row[i] = a_j
        row[i+1] = a_h
        self._A_base = np.vstack([self._A_base, row])
        self._b_base = np.append(self._b_base, 0.0)

        return a_j, a_h

    def _simulate_weights(
            self,
            A: npt.NDArray[np.float64],
            b: npt.NDArray[np.float64]) -> tuple[
                npt.NDArray[np.float64], npt.NDArray[np.int_]]:
        problem = hopsy.Problem(A=A, b=b)
        problem = hopsy.add_equality_constraints(
            problem=problem, A_eq=self._A_eq, b_eq=self._b_eq)

        starting_point_red = self._get_chebyshev_center(
            A=problem.A, b=problem.b)
        chain = hopsy.MarkovChain(
            problem=problem, starting_point=starting_point_red)
        _, simulated_weights = hopsy.sample(
            markov_chains=chain, rngs=self._rng, n_samples=self._n_samples,
            thinning=10)
        simulated_weights = simulated_weights[0]

        simulated_best = self.consequences @ simulated_weights.T
        simulated_best = simulated_best.argmax(axis=0)

        return simulated_weights, simulated_best

    @staticmethod
    def _get_chebyshev_center(
            A: npt.NDArray[np.float64],
            b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        norm_A = np.linalg.norm(A, axis=1, keepdims=True)
        A_ub = np.hstack([A, norm_A])
        b_ub = b

        n_vars = A.shape[1]
        bounds = [(None, None)]*n_vars + [(0, None)]

        c = np.zeros(n_vars + 1)
        c[-1] = - 1.0

        res = sp.optimize.linprog(
            c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            raise ValueError(
                "Could not find a feasible strictly interior starting point. "
                "The polytope might be empty or numerically unstable.")

        return res.x[:-1]

    def _plot_simulation(
            self, X: npt.NDArray[np.float64], y: npt.NDArray[np.bool_],
            i: int, ki: float):
        fig, ax = plt.subplots()

        ax.scatter(
            X[~y, 0], X[~y, 1], marker="x", color="black", label="Others")
        ax.scatter(
            X[y, 0], X[y, 1], marker="x", color="red",
            label="Least common best alternative")
        ax.scatter(
            self.weights[i], self.weights[i + 1], marker="x", color="blue",
            label="True weights")

        x_max = np.max(X[:, 0])
        x_coords = np.array([0, x_max])
        y_coords = ki * x_coords

        ax.plot(x_coords, y_coords, color="blue", linestyle="-")

        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel(rf"Weight $w_{{{i}}}$")
        ax.set_ylabel(rf"Weight $w_{{{i+1}}}$")
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.6)

        fig.tight_layout()
        plt.show()
