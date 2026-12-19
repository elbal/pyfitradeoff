import argparse
import hashlib
import json
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter, process_time

import hopsy  # noqa: F401 - Warm numerical imports before timing.
import numpy as np
from threadpoolctl import threadpool_limits

from comparisons.ciomek2017 import CiomekChoice
from pyfitradeoff import (
    FITradeoff,
    OptFITradeoff,
    QuestionBudgetExceeded,
    run_simulation,
    weight_pattern,
)

from .cases import load_case
from .provenance import record_provenance

METHODS = ("original", "LR", "FR", "E-POA", "W-POA-P", "RAND-P")
BUDGET = 100
SEED = 42
SAMPLES = 100_000
MARGIN = 1e-6
EPSILON = 1e-4


def run_problem(problem: dict[str, object]) -> list[dict[str, object]]:
    """Evaluate specified methods with matched preference inputs.

    Parameters
    ----------
    problem : dict[str, object]
        Case name, already normalized/reordered consequences and weights.
        Optional methods, budget, sampling_seed, n_samples, epsilon and margin
        select the case or simulated comparison protocol. Defaults match
        the four bundled-case study.

    Returns
    -------
    list[dict[str, object]]
        Steps, completion, candidates, history/constraints and timing for each
        method. Native FITradeoff costs are retained; unavailable Ciomek cost
        counters are null rather than presented as measured zeros. Stalling
        before the cap is distinguished from budget exhaustion.
    """
    values = np.asarray(problem["consequences"], dtype=np.float64)
    weights = np.asarray(problem["weights"], dtype=np.float64)
    order = np.asarray(
        problem.get("criterion_order", np.arange(len(weights))), dtype=np.int64
    )
    seed = problem.get("sampling_seed", SEED)
    samples = problem.get("n_samples", SAMPLES)
    budget = problem.get("budget", BUDGET)
    epsilon = problem.get("epsilon", EPSILON)
    margin = problem.get("margin", MARGIN)
    expected = int((values @ weights).argmax())
    records = []
    with threadpool_limits(limits=1):
        for method in problem.get("methods", METHODS):
            comparator = method in ("E-POA", "W-POA-P", "RAND-P")
            record = {
                "case": problem["case"],
                "method": method,
                "n_alternatives": len(values),
                "n_criteria": len(weights),
                "pattern": weight_pattern(weights).name,
                "seed": seed,
                "samples": samples,
                "budget": budget,
                "margin": margin,
                "expected_winner": expected,
                "criterion_order": order.tolist(),
                "question_type": "existing_alternatives"
                if comparator
                else "hypothetical_profiles",
                "preference_epsilon": epsilon if comparator else None,
                "error": None,
                "reason": None,
                "costs": None,
            }
            engine = None
            started = perf_counter()
            cpu_started = process_time()
            try:
                if comparator:
                    engine = CiomekChoice(
                        values,
                        weights,
                        method=method,
                        seed=seed,
                        n_samples=samples,
                        margin=margin,
                        epsilon=epsilon,
                    )
                    record["initial_candidates"] = engine.active_alternatives().tolist()
                    winner = engine.solve(max_questions=budget)
                else:
                    engine = (
                        FITradeoff(
                            values,
                            weight_pattern(weights),
                            margin=margin,
                            measure_costs=True,
                        )
                        if method == "original"
                        else OptFITradeoff(
                            values,
                            weight_pattern(weights),
                            method,
                            seed=seed,
                            n_samples=samples,
                            margin=margin,
                            measure_costs=True,
                        )
                    )
                    record["initial_candidates"] = engine.active_alternatives().tolist()
                    winner = run_simulation(engine, weights, max_questions=budget)
                record.update(
                    status="solved" if winner == expected else "wrong_winner",
                    winner=winner,
                )
            except QuestionBudgetExceeded as error:
                record.update(
                    status="budget" if engine.steps == budget else "stalled",
                    winner=None,
                    reason=str(error),
                )
            except Exception as error:  # noqa: BLE001 - Preserve computation failures as distinct outcomes.
                record.update(
                    status="error",
                    winner=None,
                    error=f"{type(error).__name__}: {error}",
                )
            record.update(
                wall_seconds=perf_counter() - started,
                cpu_seconds=process_time() - cpu_started,
            )
            if engine is not None:
                record.update(
                    steps=engine.steps, candidates=engine.active_alternatives().tolist()
                )
                if comparator:
                    record["history"] = engine.history
                    record["constraints"] = [
                        (values[other] - values[preferred]).tolist()
                        for preferred, other in engine.history
                    ]
                else:
                    record.update(
                        constraints=engine.constraint_matrix.tolist(),
                        costs=asdict(engine.costs.total),
                        initialization=asdict(engine.costs.initialization),
                        questions=[asdict(cost) for cost in engine.costs.questions],
                    )
            records.append(record)
    return records


def main() -> None:
    """Compare selected methods on the MAVT cases or the additional cases.

    Notes
    -----
    MAVT defaults are thirty questions and Ciomek epsilon 1e-6. The additional
    cases default to one hundred questions and epsilon 1e-4. Both suites use
    the same fixed seed and sample count.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("mavt", "additional"), default="mavt")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.output is None:
        arguments.output = Path("data/experiments") / (
            "06_mavt_cases" if arguments.suite == "mavt" else "04_additional_cases"
        )
    budget = (
        arguments.budget
        if arguments.budget is not None
        else (30 if arguments.suite == "mavt" else BUDGET)
    )
    epsilon = (
        arguments.epsilon
        if arguments.epsilon is not None
        else (1e-6 if arguments.suite == "mavt" else EPSILON)
    )
    root = Path(__file__).resolve().parents[1]
    paths = sorted(
        (
            root
            / "examples"
            / ("mavt_cases" if arguments.suite == "mavt" else "case_studies")
        ).glob("*.json")
    )
    arguments.output.mkdir(parents=True, exist_ok=True)
    cases = []
    for path in paths:
        values, weights, order = load_case(path)
        cases.append(
            {
                "case": path.stem,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "consequences": values.tolist(),
                "weights": weights.tolist(),
                "criterion_order": order.tolist(),
                "methods": arguments.methods,
                "budget": budget,
                "epsilon": epsilon,
                "source": json.loads(path.read_text(encoding="utf-8")),
            }
        )
    manifest = {
        "suite": arguments.suite,
        "methods": arguments.methods,
        "seed": SEED,
        "samples": SAMPLES,
        "margin": MARGIN,
        "budget": budget,
        "fr_threshold": 0.2,
        "ciomek_epsilon": epsilon,
        "answer_semantics": {
            "FITradeoff": "closed inequalities",
            "Ciomek": "strict epsilon-separated preferences and optimality",
        },
        "target_rule": "least",
        "cases": cases,
    }
    path = arguments.output / "inputs.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(
            json.dumps(manifest)
        ):
            raise ValueError(
                "Output folder contains different case inputs or settings."
            )
    else:
        path.write_text(json.dumps(manifest), encoding="utf-8")
    record_provenance(
        arguments.output,
        (
            Path(__file__),
            root / "comparisons/ciomek2017.py",
            Path(__file__).with_name("cases.py"),
        ),
    )
    output_path = arguments.output / "results.jsonl"
    existing = (
        [
            json.loads(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
        ]
        if output_path.exists()
        else []
    )
    pending = [
        path
        for path in paths
        if {row["method"] for row in existing if row["case"] == path.stem}
        != set(arguments.methods)
    ]
    started = perf_counter()
    with (
        output_path.open("a", encoding="utf-8") as output,
        Pool(arguments.workers) as pool,
    ):
        jobs = [
            case for case in cases if any(path.stem == case["case"] for path in pending)
        ]
        for records in pool.imap_unordered(run_problem, jobs):
            output.write("".join(json.dumps(record) + "\n" for record in records))
            output.flush()
            print(
                records[0]["case"]
                + ": "
                + ", ".join(
                    f"{row['method']} {row['status']} {row.get('steps')} steps"
                    for row in records
                ),
                flush=True,
            )
    (arguments.output / "execution.json").write_text(
        json.dumps(
            {"elapsed_seconds": perf_counter() - started, "workers": arguments.workers}
        ),
        encoding="utf-8",
    )
    print(f"Finished in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
