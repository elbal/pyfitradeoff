import argparse
from pathlib import Path

import numpy as np

from .. import FITradeoff, InconsistentAnswer, OptFITradeoff, Pattern, TradeoffQuestion
from ..problem import LinearProblem


def _choose(prompt: str, choices: tuple[str, ...]) -> str:
    """Read one supported terminal response, retrying unrecognized choices."""
    while True:
        answer = input(prompt).strip().lower()
        if answer in choices:
            return answer
        print(f"Choose {', '.join(choices)}.")


def _show_profiles(
    problem: LinearProblem,
    question: TradeoffQuestion,
    criterion_order: np.ndarray[tuple[int], np.dtype[np.int64]],
) -> None:
    """Print profiles in raw units or supplied marginal-value units."""
    first, second = problem.profiles(question, criterion_order)
    print("Raw criteria use original units; supplied v(x) criteria use value units.")
    for criterion, first_value, second_value in zip(problem.criteria, first, second):
        label = (
            f"{criterion} (value)" if criterion in problem.value_columns else criterion
        )
        print(f"{label}: A = {first_value:g}; B = {second_value:g}.")


def main() -> None:
    """Guide a decision maker from raw CSV data through live elicitation.

    Notes
    -----
    The caller establishes linear value functions, directions, reference
    levels, swing ordering and the initial pattern comparison. No numerical
    criterion weights or precomputed marginal values are requested. Optional
    Qt plots are opened only with --plot. Unresolved sessions exit with status
    two; engine errors propagate. Nonlinear value elicitation is not provided.
    """
    parser = argparse.ArgumentParser(
        description="Interactive FITradeoff from raw criterion performances."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="CSV: alternative names in the first column, criteria in the header.",
    )
    parser.add_argument("--method", choices=("original", "LR", "FR"), default="FR")
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--measure-costs", action="store_true")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="COLUMN",
        help="Ignore a CSV column by name; repeat for several columns.",
    )
    parser.add_argument(
        "--alternative-column",
        metavar="COLUMN",
        help="Alternative-label column; defaults to the first column.",
    )
    parser.add_argument(
        "--values",
        action="append",
        default=[],
        metavar="COLUMN",
        help="Column already containing v(x) in [0, 1]; repeat as needed.",
    )
    arguments = parser.parse_args()
    problem = LinearProblem.from_csv(
        arguments.input,
        exclude=tuple(arguments.exclude),
        alternative_column=arguments.alternative_column,
        value_columns=tuple(arguments.values),
    )
    print(
        "Raw criteria use linear values between your worst and best reference levels."
    )
    print(
        "Values outside these levels are not supported. Weight ordering concerns full worst-to-best improvements."
    )
    for criterion_idx, criterion in enumerate(problem.criteria):
        if criterion in problem.value_columns:
            print(f"{criterion}: using supplied v(x) unchanged.")
            continue
        direction = _choose(
            f"{criterion}: maximize, minimize, or already v(x) [max/min/values]? ",
            ("max", "min", "values"),
        )
        if direction == "values":
            problem.value_columns += (criterion,)
            problem.worst[criterion_idx], problem.best[criterion_idx] = 0.0, 1.0
            continue
        if direction == "min":
            problem.worst[criterion_idx], problem.best[criterion_idx] = (
                problem.best[criterion_idx],
                problem.worst[criterion_idx],
            )
        for label, levels in (("Worst", problem.worst), ("Best", problem.best)):
            supplied = input(
                f"{label} reference level [{levels[criterion_idx]:g}]: "
            ).strip()
            if supplied:
                levels[criterion_idx] = float(supplied)
    for criterion_idx, criterion in enumerate(problem.criteria):
        print(
            f"{criterion_idx + 1}: {criterion}, improvement {problem.worst[criterion_idx]:g} to {problem.best[criterion_idx]:g}."
        )
    while True:
        order = np.array(
            [
                int(value) - 1
                for value in input(
                    "Rank these full improvements, most to least valuable (space-separated numbers): "
                ).split()
            ],
            dtype=np.int64,
        )
        if sorted(order.tolist()) == list(range(len(problem.criteria))):
            break
        print("List every criterion exactly once.")
    values = problem.values(order)
    pattern_question = TradeoffQuestion(0, 0.5)
    pattern_order = np.array([order[0], order[-1]], dtype=np.int64)
    print(
        "Initial comparison: half the best-ranked improvement versus the complete last-ranked improvement."
    )
    _show_profiles(problem, pattern_question, pattern_order)
    preference = _choose("Which profile is at least as good [a/b]? ", ("a", "b"))
    pattern = Pattern.MODAL if preference == "a" else Pattern.UNIFORM
    engine = (
        FITradeoff(values, pattern, measure_costs=arguments.measure_costs)
        if arguments.method == "original"
        else OptFITradeoff(
            values,
            pattern,
            arguments.method,
            seed=arguments.seed,
            n_samples=arguments.samples,
            measure_costs=arguments.measure_costs,
            record_diagnostics=arguments.plot,
        )
    )
    while engine.winner is None:
        if (
            arguments.max_questions is not None
            and engine.steps >= arguments.max_questions
        ):
            break
        question = engine.next_question()
        print(f"Question {engine.steps + 1}.")
        _show_profiles(problem, question, order)
        if arguments.plot:
            from ._qt_plots import show_question

            show_question(
                engine,
                question,
                tuple(problem.criteria[criterion_idx] for criterion_idx in order),
            )
        while True:
            preference = _choose(
                "Which profile is at least as good [a/b], or quit [q]? ",
                ("a", "b", "q"),
            )
            if preference == "q":
                break
            try:
                engine.answer(preference == "a")
            except InconsistentAnswer as error:
                print(f"{error} The previous information is retained.")
            else:
                break
        if preference == "q":
            break
        print(
            f"Remaining candidates: {', '.join(problem.alternatives[candidate] for candidate in engine.active_alternatives())}."
        )
    if engine.costs is not None:
        print(
            f"Computation: {engine.costs.total.elapsed_seconds:.3f} seconds, {engine.costs.total.lp_solves} explicit LP solves."
        )
    if engine.winner is not None:
        print(f"Best alternative: {problem.alternatives[engine.winner]}.")
    else:
        print("Unresolved: multiple potentially optimal alternatives remain.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
