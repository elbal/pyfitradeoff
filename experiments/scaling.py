import argparse
import json
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import hopsy  # noqa: F401 - Warm sampler imports before timed method runs.
import numpy as np
from numpy.random import SeedSequence, default_rng
from threadpoolctl import threadpool_limits

from pyfitradeoff import (
    FITradeoff,
    OptFITradeoff,
    QuestionBudgetExceeded,
    run_simulation,
    weight_pattern,
)

from .provenance import record_provenance

SEED = 43
RUNS_PER_PATTERN = 15
CONFIGURATIONS = ((10, 5), (50, 5), (100, 5), (50, 10), (50, 20))
N_SAMPLES = 100_000
FR_THRESHOLD = 0.2
PATTERNS = ["UNIFORM", "MODAL"]
MARGIN = 1e-6
STEP_CAP = 30


def generate_valid_weights(
    n_criteria: int,
    pattern: str,
    rng: np.random.Generator,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Generate descending normalized reference weights for a requested pattern.

    The pattern describes the last-to-first weight ratio, not a uniform
    probability distribution on the feasible simplex. A small staircase
    guarantees adjacent gaps above MARGIN after normalization.
    """
    staircase_sum = (n_criteria * (n_criteria + 1) / 2) * MARGIN * 1.1
    while True:
        if pattern == "UNIFORM":
            weights = rng.uniform(10, 15, size=n_criteria)
        else:
            weights = rng.exponential(scale=1.0, size=n_criteria)
        weights = np.sort(weights)[::-1]
        weights /= weights.sum()
        weights *= 1.0 - staircase_sum
        for j in range(n_criteria):
            weights[j] += (n_criteria - j) * MARGIN * 1.1

        is_uniform = weights[-1] >= 0.5 * weights[0]
        uniform_check = pattern == "UNIFORM" and is_uniform
        modal_check = pattern == "MODAL" and not is_uniform
        if (
            (uniform_check or modal_check)
            and weights[-1] > MARGIN
            and np.all(np.diff(weights) < -MARGIN)
        ):
            return weights


def generate_all_problems() -> list[dict[str, object]]:
    """Generate the five sizes with fifteen instances of each prior.

    Returns
    -------
    list[dict[str, object]]
        Matched marginal values, true weights and one sampling seed shared
        by LR/FR. The pilot uses run_id zero from each size/prior group.
    """
    seeds = SeedSequence(SEED).spawn(
        len(CONFIGURATIONS) * len(PATTERNS) * RUNS_PER_PATTERN
    )
    problems = []
    seed_idx = 0
    for n_alternatives, n_criteria in CONFIGURATIONS:
        for pattern in PATTERNS:
            for run_id in range(RUNS_PER_PATTERN):
                seed = seeds[seed_idx]
                seed_idx += 1
                rng = default_rng(seed)
                consequences = rng.uniform(0, 1, size=(n_alternatives, n_criteria))
                weights = generate_valid_weights(n_criteria, pattern, rng)
                problems.append(
                    {
                        "n_alternatives": n_alternatives,
                        "n_criteria": n_criteria,
                        "pattern": pattern,
                        "run_id": run_id,
                        "sampling_seed": int(seed.generate_state(1)[0]) % 2_147_483_647,
                        "consequences": consequences,
                        "weights": weights,
                    }
                )
    return problems


def run_worker(problem: dict[str, object]) -> list[dict[str, object]]:
    """Run three matched methods with one native BLAS thread per process.

    Parameters
    ----------
    problem : dict[str, object]
        Generated instance, dimensions, prior and independent sampling seed.
        Optional methods/target_rules select a focused ablation; defaults run
        original, LR and FR with the unchanged least-frequent target rule.
        Optional n_samples/fr_threshold override one setting for sensitivity
        checks; variant identifies that setting in the output.

    Returns
    -------
    list[dict[str, object]]
        Completion/budget/error status, true and reported winners, remaining
        candidates, constraints, wall time and complete initialization,
        per-question and total engine cost measurements for each method.
        Budget exhaustion retains all measurements and does not count as an error.
    """
    records = []
    consequences, weights = problem["consequences"], problem["weights"]
    expected_winner = int((consequences @ weights).argmax())
    with threadpool_limits(limits=1, user_api="blas"):
        configurations = [
            (method, rule)
            for method in problem.get("methods", ("original", "LR", "FR"))
            for rule in problem.get("target_rules", ("least",))
        ]
        for method, target_rule in configurations:
            record = {
                key: problem[key]
                for key in (
                    "n_alternatives",
                    "n_criteria",
                    "pattern",
                    "run_id",
                    "sampling_seed",
                )
            }
            record.update(
                method=method,
                target_rule=target_rule,
                expected_winner=expected_winner,
                error=None,
            )
            record["n_samples"] = problem.get("n_samples", N_SAMPLES)
            record["fr_threshold"] = problem.get("fr_threshold", FR_THRESHOLD)
            if "variant" in problem:
                record["variant"] = problem["variant"]
            engine = None
            started = time.perf_counter()
            try:
                engine = (
                    FITradeoff(
                        consequences,
                        weight_pattern(weights),
                        margin=MARGIN,
                        measure_costs=True,
                    )
                    if method == "original"
                    else OptFITradeoff(
                        consequences,
                        weight_pattern(weights),
                        method,
                        margin=MARGIN,
                        seed=problem["sampling_seed"],
                        n_samples=record["n_samples"],
                        prune_threshold=record["fr_threshold"],
                        measure_costs=True,
                        target_rule=target_rule,
                    )
                )
                winner = run_simulation(engine, weights, max_questions=STEP_CAP)
                record.update(
                    status="solved" if winner == expected_winner else "wrong_winner",
                    winner=winner,
                )
            except QuestionBudgetExceeded:
                record.update(status="budget", winner=None)
            except Exception as error:  # noqa: BLE001 - Record computation failures separately from budget exhaustion.
                record.update(
                    status="error",
                    winner=None,
                    error=f"{type(error).__name__}: {error}",
                )
            record["wall_seconds"] = time.perf_counter() - started
            if engine is not None:
                record.update(
                    steps=engine.steps,
                    candidates=engine.active_alternatives().tolist(),
                    constraints=engine.constraint_matrix.tolist(),
                    initialization=asdict(engine.costs.initialization),
                    questions=[asdict(cost) for cost in engine.costs.questions],
                    costs=asdict(engine.costs.total),
                )
            records.append(record)
    return records


def main() -> None:
    """Run a checkpointed pilot or full study, reusing completed pilot instances.

    Notes
    -----
    Results are appended per completed instance to results.jsonl. Reusing the
    same output folder skips recorded instances; it does not change seeds or
    inputs between pilot and full study. Inputs and settings are saved first.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--output", type=Path, default=Path("data/experiments/01_scaling")
    )
    arguments = parser.parse_args()
    all_problems = generate_all_problems()
    arguments.output.mkdir(parents=True, exist_ok=True)
    manifest_path = arguments.output / "inputs.json"
    manifest = {
        "seed": SEED,
        "configurations": CONFIGURATIONS,
        "runs_per_pattern": RUNS_PER_PATTERN,
        "samples": N_SAMPLES,
        "fr_threshold": FR_THRESHOLD,
        "margin": MARGIN,
        "question_budget": STEP_CAP,
        "problems": [
            {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in problem.items()
            }
            for problem in all_problems
        ],
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != json.loads(
            json.dumps(manifest)
        ):
            raise ValueError(
                "Output folder contains different experiment settings or inputs."
            )
    else:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    record_provenance(arguments.output, (Path(__file__),))
    result_path = arguments.output / "results.jsonl"
    completed = {}
    if result_path.exists():
        for line in result_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            key = tuple(
                record[name]
                for name in ("n_alternatives", "n_criteria", "pattern", "run_id")
            )
            completed.setdefault(key, set()).add(record["method"])
    selected = [
        problem
        for problem in all_problems
        if not arguments.pilot or problem["run_id"] == 0
    ]
    pending = [
        problem
        for problem in selected
        if len(
            completed.get(
                tuple(
                    problem[name]
                    for name in ("n_alternatives", "n_criteria", "pattern", "run_id")
                ),
                set(),
            )
        )
        != 3
    ]
    print(
        f"{len(pending)} instances remaining, {3 * len(pending)} method runs, {arguments.workers} processes.",
        flush=True,
    )
    started = time.perf_counter()
    with (
        result_path.open("a", encoding="utf-8") as output,
        Pool(arguments.workers) as pool,
    ):
        for instance_idx, records in enumerate(
            pool.imap_unordered(run_worker, pending), start=1
        ):
            for record in records:
                output.write(json.dumps(record) + "\n")
            output.flush()
            first = records[0]
            print(
                f"{instance_idx}/{len(pending)}: {first['n_alternatives']}x{first['n_criteria']} {first['pattern']}: "
                + ", ".join(
                    f"{row['method']} {row['status']} {row.get('steps')}q {row['wall_seconds']:.2f}s"
                    for row in records
                )
                + f"; elapsed {time.perf_counter() - started:.1f}s.",
                flush=True,
            )
    print(f"Finished in {time.perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
