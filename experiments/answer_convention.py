import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from statistics import median

import numpy as np
from ortools.linear_solver import pywraplp

from pyfitradeoff import InconsistentAnswer, original_fitradeoff, weight_pattern
from pyfitradeoff.costs import CostRecord

from .cases import load_case
from .provenance import record_provenance

CLOSED_EVALUATOR = original_fitradeoff.AlternativeEvaluator
CONVENTIONS = ("closed", "strict", "fixed_gap")
SLACK_TOLERANCE = 1e-10
FIXED_GAP = 1e-6


class ConventionEvaluator(CLOSED_EVALUATOR):
    """Candidate evaluator with a strict or fixed-gap reading of the answers.

    Notes
    -----
    Under "strict", every answer row shares one slack variable that the LP
    maximizes; the candidate is feasible only when the optimal slack exceeds
    SLACK_TOLERANCE. Under "fixed_gap", every answer bound is tightened by
    FIXED_GAP. Candidate optimality and the weight margins are unchanged.
    """

    convention = "strict"

    def __init__(
        self,
        consequences: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pattern: original_fitradeoff.Pattern,
        selected_alternative: int,
        margin: float,
    ) -> None:
        super().__init__(consequences, pattern, selected_alternative, margin)
        self._slack = None

    def add_constraint(
        self, j: int, h: int, a_j: float, a_h: float, b_jh: float
    ) -> pywraplp.Constraint:
        if self.convention == "fixed_gap":
            return super().add_constraint(j, h, a_j, a_h, b_jh - FIXED_GAP)
        if self._slack is None:
            self._slack = self._solver.NumVar(0.0, 1.0, "")
            self._solver.Maximize(self._slack)
            self._solver.SetSolverSpecificParametersAsString(
                "primal_feasibility_tolerance: 1e-11\n"
                "dual_feasibility_tolerance: 1e-11\n"
                "solution_feasibility_tolerance: 1e-10\n"
            )
        constraint = super().add_constraint(j, h, a_j, a_h, b_jh)
        constraint.SetCoefficient(self._slack, 1.0)
        # A cached supporting vector need not maximize the common slack.
        self.is_solved = False
        self._witness = None
        return constraint

    def solve(self, costs: CostRecord | None = None) -> None:
        super().solve(costs)
        if self.is_optimal and self._slack is not None:
            self.is_optimal = self._slack.solution_value() > SLACK_TOLERANCE
            if not self.is_optimal:
                self._witness = None


def run_instance(
    job: tuple[str, list[list[float]], list[float], int],
) -> dict[str, object]:
    """Run original FITradeoff on one instance under each answer convention.

    Parameters
    ----------
    job : tuple[str, list[list[float]], list[float], int]
        Instance label, marginal values, descending reference weights and
        question budget.

    Returns
    -------
    dict[str, object]
        Label, reference winner, budget and, for each convention, the
        questions used, winner, remaining candidates, whether an answer was
        rejected and the smallest reference utility gap among the questions.
    """
    label, consequences, reference_weights, budget = job
    values = np.asarray(consequences)
    weights = np.asarray(reference_weights)
    record = {
        "instance": label,
        "expected_winner": int(np.argmax(values @ weights)),
        "budget": budget,
    }
    for convention in CONVENTIONS:
        ConventionEvaluator.convention = convention
        original_fitradeoff.AlternativeEvaluator = (
            CLOSED_EVALUATOR if convention == "closed" else ConventionEvaluator
        )
        engine = original_fitradeoff.FITradeoff(values, weight_pattern(weights))
        minimum_gap = None
        rejected = False
        while engine.winner is None and engine.steps < budget:
            question = engine.next_question()
            criterion_idx = question.criterion_idx
            gap = question.ratio * weights[criterion_idx] - weights[criterion_idx + 1]
            minimum_gap = (
                float(abs(gap))
                if minimum_gap is None
                else min(minimum_gap, float(abs(gap)))
            )
            try:
                engine.answer(bool(gap >= 0.0))
            except InconsistentAnswer:
                rejected = True
                break
        record[convention] = {
            "steps": engine.steps,
            "winner": engine.winner,
            "candidates": sorted(engine.problems),
            "rejected": rejected,
            "minimum_answer_gap": minimum_gap,
        }
    original_fitradeoff.AlternativeEvaluator = CLOSED_EVALUATOR
    return record


def main() -> None:
    """Compare closed, strict and fixed-gap answers for original FITradeoff.

    Notes
    -----
    Uses the generated instances written by the broad study to inputs.json and
    the bundled case files. Generated instances keep the broad-study budget;
    the MAVT cases use thirty questions and the additional cases one hundred.
    The pilot keeps replicate zero of each generated cell. Reference weights
    answer every question outside the engine.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs", type=Path, default=Path("data/experiments/07_broad/inputs.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/experiments/08_answer_convention")
    )
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    manifest = json.loads(arguments.inputs.read_text(encoding="utf-8"))
    jobs = [
        (
            "/".join(
                str(problem[key])
                for key in ("n_alternatives", "n_criteria", "pattern", "run_id")
            ),
            problem["consequences"],
            problem["weights"],
            manifest["budget"],
        )
        for problem in manifest["problems"]
        if not arguments.pilot or problem["run_id"] == 0
    ]
    n_generated = len(jobs)
    root = Path(__file__).resolve().parents[1]
    for folder, budget in (("case_studies", 100), ("mavt_cases", 30)):
        for path in sorted((root / "examples" / folder).glob("*.json")):
            consequences, weights, _ = load_case(path)
            jobs.append((path.stem, consequences.tolist(), weights.tolist(), budget))
    arguments.output.mkdir(parents=True, exist_ok=True)
    record_provenance(
        arguments.output, (Path(__file__), Path(__file__).with_name("cases.py"))
    )
    with Pool(arguments.workers) as pool:
        records = pool.map(run_instance, jobs, chunksize=24)
    (arguments.output / "results.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    summary = {}
    for cohort, selected in (
        ("generated", records[:n_generated]),
        (
            "generated_nontrivial",
            [record for record in records[:n_generated] if record["closed"]["steps"]],
        ),
        ("cases", records[n_generated:]),
    ):
        summary[cohort] = {"instances": len(selected)}
        for convention in CONVENTIONS:
            trials = [record[convention] for record in selected]
            closed = [record["closed"] for record in selected]
            summary[cohort][convention] = {
                "solved": sum(trial["winner"] is not None for trial in trials),
                "wrong_winner": sum(
                    trial["winner"] not in (None, record["expected_winner"])
                    for trial, record in zip(trials, selected, strict=True)
                ),
                "reference_winner_excluded": sum(
                    record["expected_winner"] not in trial["candidates"]
                    for trial, record in zip(trials, selected, strict=True)
                ),
                "rejected_answers": sum(trial["rejected"] for trial in trials),
                "changed_status": sum(
                    (trial["winner"], trial["rejected"])
                    != (reference["winner"], reference["rejected"])
                    for trial, reference in zip(trials, closed, strict=True)
                ),
                "changed_steps": sum(
                    trial["steps"] != reference["steps"]
                    for trial, reference in zip(trials, closed, strict=True)
                ),
                "changed_candidates": sum(
                    trial["candidates"] != reference["candidates"]
                    for trial, reference in zip(trials, closed, strict=True)
                ),
                "median_steps": median(trial["steps"] for trial in trials),
                "answer_gap_below_fixed_gap": sum(
                    trial["minimum_answer_gap"] is not None
                    and trial["minimum_answer_gap"] < FIXED_GAP
                    for trial in trials
                ),
            }
    (arguments.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
