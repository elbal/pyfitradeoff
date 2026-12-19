import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from pyfitradeoff import QuestionBudgetExceeded

from .ciomek2017 import CiomekChoice


def reference_candidates(
    consequences: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    weights: np.ndarray[tuple[int], np.dtype[np.float64]],
    preferences: list[tuple[int, int]],
    margin: float,
    epsilon: float = 1e-4,
) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    """Independently certify strict winners by maximizing common epsilon with HiGHS.

    Rebuild each candidate LP from the inputs and answer history rather than
    using the comparison implementation's matrices or reusable GLOP model.

    Parameters
    ----------
    consequences : numpy.ndarray
        Fixed marginal values, with alternatives in rows and criteria in columns.
    weights : numpy.ndarray
        Descending normalized weights, used only to determine the pattern prior.
    preferences : list[tuple[int, int]]
        Permanent and hypothetical strict (preferred, other) comparisons.
    margin : float
        Minimum weight and minimum adjacent weight difference.

    epsilon : float, optional
        Required common positive utility margin.

    Returns
    -------
    numpy.ndarray
        Candidates whose maximum common strict margin reaches epsilon.
    """
    n_alternatives, n_weights = consequences.shape
    candidates = []
    for candidate_idx in range(n_alternatives):
        rows = [
            np.r_[row, 1.0]
            for other_idx, row in enumerate(consequences - consequences[candidate_idx])
            if other_idx != candidate_idx
        ]
        bounds = [0.0] * (n_alternatives - 1)
        for weight_idx in range(n_weights - 1):
            row = np.zeros(n_weights + 1)
            row[weight_idx] = -1.0
            row[weight_idx + 1] = 1.0
            rows.append(row)
            bounds.append(-margin)
        row = np.zeros(n_weights + 1)
        row[0] = 0.5
        row[n_weights - 1] -= 1.0
        if weights[-1] < 0.5 * weights[0]:
            row *= -1.0
        rows.append(row)
        bounds.append(0.0)
        for preferred, other in preferences:
            rows.append(np.r_[consequences[other] - consequences[preferred], 1.0])
            bounds.append(0.0)
        result = linprog(
            np.r_[np.zeros(n_weights), -1.0],
            A_ub=np.array(rows),
            b_ub=np.array(bounds),
            A_eq=np.array([np.r_[np.ones(n_weights), 0.0]]),
            b_eq=np.ones(1),
            bounds=[(margin, 1.0)] * n_weights + [(0.0, None)],
        )
        if result.success:
            if -result.fun >= epsilon:
                candidates.append(candidate_idx)
        else:
            assert result.status == 2, result.message
    return np.array(candidates, dtype=np.int64)


def main() -> None:
    """Verify shared priors, strict branches, sampling, ties and continuation."""
    random = np.random.default_rng(1804)
    fixtures = []
    for path in sorted(
        (Path(__file__).resolve().parents[1] / "examples/case_studies").glob("*.json")
    ):
        data = json.loads(path.read_text())
        weights = np.array(data["weights"], dtype=np.float64)
        order = np.argsort(weights)[::-1]
        fixtures.append(
            (np.array(data["consequences"], dtype=np.float64)[:, order], weights[order])
        )
    for weights in (np.array([0.6, 0.25, 0.15]), np.array([0.4, 0.35, 0.25])):
        fixtures.append((random.uniform(0.1, 0.9, (5, 3)), weights))
    state_count = 0
    score_count = 0
    with threadpool_limits(limits=1):
        for consequences, weights in fixtures:
            for method in ("E-POA", "W-POA-P", "RAND-P"):
                solver = CiomekChoice(
                    consequences, weights, method, n_samples=256, seed=43
                )
                utilities = consequences @ weights
                for _ in range(12):
                    active = solver.active_alternatives()
                    np.testing.assert_array_equal(
                        active,
                        reference_candidates(
                            consequences,
                            weights,
                            solver.history,
                            solver.margin,
                        ),
                    )
                    assert utilities.argmax() in active
                    state_count += 1
                    if len(active) == 1:
                        assert solver.solve(max_questions=0) == utilities.argmax()
                        break
                    if method != "RAND-P":
                        assessment = solver.question_scores()
                        for question_idx, (first, second) in enumerate(
                            assessment.questions
                        ):
                            for answer_idx, answer in enumerate(
                                ((first, second), (second, first))
                            ):
                                expected = reference_candidates(
                                    consequences,
                                    weights,
                                    solver.history + [answer],
                                    solver.margin,
                                )
                                assert assessment.successor_counts[
                                    question_idx, answer_idx
                                ] == len(expected)
                            score_count += 1
                        if assessment.probabilities is not None:
                            np.testing.assert_allclose(
                                assessment.scores,
                                assessment.probabilities
                                * assessment.successor_counts[:, 0]
                                + (1.0 - assessment.probabilities)
                                * assessment.successor_counts[:, 1],
                            )
                        else:
                            np.testing.assert_array_equal(
                                assessment.scores,
                                assessment.successor_counts.max(axis=1),
                            )
                    previous_steps = solver.steps
                    try:
                        solver.solve(max_questions=1)
                    except QuestionBudgetExceeded:
                        if solver.steps == previous_steps:
                            break
                    samples = solver.sample_models()
                    np.testing.assert_allclose(samples.sum(axis=1), 1.0, atol=1e-9)
                    assert np.all(samples >= solver.margin - 1e-9)
                    assert np.all(
                        samples[:, :-1] - samples[:, 1:] >= solver.margin - 1e-9
                    )
                    if weights[-1] >= 0.5 * weights[0]:
                        assert np.all(samples[:, -1] >= 0.5 * samples[:, 0] - 1e-9)
                    else:
                        assert np.all(samples[:, -1] <= 0.5 * samples[:, 0] + 1e-9)
                    sampled_utilities = samples @ consequences.T
                    for preferred, other in solver.history:
                        assert utilities[preferred] >= utilities[other]
                        assert np.all(
                            sampled_utilities[:, preferred]
                            >= sampled_utilities[:, other] + solver.epsilon - 1e-9
                        )
                replica = CiomekChoice(
                    consequences, weights, method, n_samples=256, seed=43
                )
                for preferred, other in solver.history:
                    replica.answer(preferred, other)
                np.testing.assert_array_equal(
                    replica.active_alternatives(), solver.active_alternatives()
                )
        consequences = np.array([[0.75, 0.0], [0.0, 1.0]])
        weights = np.array([0.6, 0.4])
        solver = CiomekChoice(consequences, weights)
        scores = solver.question_scores(np.array([[4.0 / 7.0, 3.0 / 7.0]]))
        np.testing.assert_array_equal(scores.successor_counts, [[1, 1]])
        np.testing.assert_array_equal(scores.probabilities, [0.5])
        np.testing.assert_array_equal(scores.scores, [1.0])
        solver.answer(0, 1)
        np.testing.assert_array_equal(solver.active_alternatives(), [0])
        assert solver.solve(max_questions=0) == 0
        first = CiomekChoice(consequences, weights, seed=11, n_samples=256)
        second = CiomekChoice(consequences, weights, seed=11, n_samples=256)
        np.testing.assert_array_equal(first.sample_models(), second.sample_models())
        for solver in (first, second):
            try:
                solver.solve(max_questions=1)
            except QuestionBudgetExceeded:
                pass
        assert first.history == second.history
        near = CiomekChoice(
            np.array([[0.75002, 0.0], [0.0, 1.0]]), np.array([1.0, 0.75001]) / 1.75001
        )
        try:
            near.solve(max_questions=1)
        except ValueError:
            assert near.steps == 0 and not near.history
        else:
            raise AssertionError(
                "A sub-epsilon positive gap cannot supply a strict answer."
            )
        tied = CiomekChoice(consequences, np.array([4.0 / 7.0, 3.0 / 7.0]))
        try:
            tied.solve(max_questions=1)
        except ValueError:
            assert tied.steps == 0 and not tied.history
        else:
            raise AssertionError(
                "A true tie cannot supply an epsilon-separated strict answer."
            )
        try:
            CiomekChoice(np.array([[0.7, 0.2], [0.7, 0.2]]), np.array([0.6, 0.4]))
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Identical alternatives have no strict possible winner."
            )
    print(
        f"Checked {state_count} states and {score_count} question scores against independent HiGHS LPs."
    )
    print(
        "Shared priors, strict preferences/optimality, tie rejection, sampling and reproducibility checks passed."
    )


if __name__ == "__main__":
    main()
