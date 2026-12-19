import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from .case_comparison import run_problem
from .provenance import record_provenance

EPSILON = 1e-6
METHODS = ("E-POA", "W-POA-P", "RAND-P")


def main() -> None:
    """Compare direct-alternative heuristics on thirty existing 50-by-10 cases.

    Notes
    -----
    The original/LR/FR baseline records are reused. All runs share the original
    30-question cap and instance sampling seeds. One common Ciomek epsilon is
    checked against every true pairwise utility gap before any comparison.
    Pilot runs are retained and skipped when continuing the full batch.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline", type=Path, default=Path("data/experiments/01_scaling")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/experiments/05_simulated_comparison")
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    arguments = parser.parse_args()
    source = json.loads(
        (arguments.baseline / "inputs.json").read_text(encoding="utf-8")
    )
    selected = [
        problem
        for problem in source["problems"]
        if (problem["n_alternatives"], problem["n_criteria"]) == (50, 10)
        and (not arguments.pilot or problem["run_id"] == 0)
    ]
    source_rows = [
        json.loads(line)
        for line in (arguments.baseline / "results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    baseline = [
        dict(
            row,
            case=f"50x10_{row['pattern']}_{row['run_id']:02d}",
            budget=source["question_budget"],
            seed=row["sampling_seed"],
            samples=source["samples"],
            preference_epsilon=None,
            question_type="hypothetical_profiles",
            provenance=str(arguments.baseline),
        )
        for row in source_rows
        if (row["n_alternatives"], row["n_criteria"]) == (50, 10)
        and (not arguments.pilot or row["run_id"] == 0)
    ]
    assert len(selected) == (2 if arguments.pilot else 30) and len(baseline) == 3 * len(
        selected
    )
    minimum_gap = min(
        float(
            np.diff(
                np.sort(
                    np.array(problem["consequences"]) @ np.array(problem["weights"])
                )
            ).min()
        )
        for problem in selected
    )
    if minimum_gap < EPSILON:
        raise ValueError("Reference utilities contain gaps below the strict epsilon.")
    arguments.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "baseline": str(arguments.baseline),
        "methods": list(METHODS),
        "epsilon": EPSILON,
        "epsilon_rationale": "Fixed before outcomes; all reference pairwise gaps exceed it. Author epsilon is configurable.",
        "minimum_reference_gap": minimum_gap,
        "samples": source["samples"],
        "margin": source["margin"],
        "budget": source["question_budget"],
        "problems": selected,
        "baseline_results_sha256": hashlib.sha256(
            (arguments.baseline / "results.jsonl").read_bytes()
        ).hexdigest(),
    }
    path = arguments.output / "inputs.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(
                "Existing simulated comparison has different inputs or settings."
            )
    else:
        path.write_text(json.dumps(manifest), encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    record_provenance(
        arguments.output,
        (
            Path(__file__),
            Path(__file__).with_name("case_comparison.py"),
            root / "comparisons/ciomek2017.py",
        ),
    )
    result_path = arguments.output / "results.jsonl"
    existing = (
        [
            json.loads(line)
            for line in result_path.read_text(encoding="utf-8").splitlines()
        ]
        if result_path.exists()
        else []
    )
    if not existing:
        result_path.write_text(
            "".join(json.dumps(row) + "\n" for row in baseline), encoding="utf-8"
        )
        existing = baseline
    jobs = []
    for problem in selected:
        if arguments.pilot and problem["run_id"] != 0:
            continue
        name = f"50x10_{problem['pattern']}_{problem['run_id']:02d}"
        pending = tuple(
            method
            for method in METHODS
            if not any(
                row["case"] == name and row["method"] == method for row in existing
            )
        )
        if pending:
            jobs.append(
                dict(
                    problem,
                    case=name,
                    methods=pending,
                    budget=source["question_budget"],
                    n_samples=source["samples"],
                    margin=source["margin"],
                    epsilon=EPSILON,
                )
            )
    print(
        f"{len(jobs)} instances pending, {sum(len(job['methods']) for job in jobs)} new method runs; epsilon {EPSILON:g}.",
        flush=True,
    )
    started = perf_counter()
    with (
        result_path.open("a", encoding="utf-8") as output,
        Pool(arguments.workers) as pool,
    ):
        for case_idx, records in enumerate(
            pool.imap_unordered(run_problem, jobs), start=1
        ):
            output.write(
                "".join(
                    json.dumps(dict(row, provenance="simulated_comparison")) + "\n"
                    for row in records
                )
            )
            output.flush()
            print(
                f"{case_idx}/{len(jobs)}: {records[0]['case']}: "
                + ", ".join(
                    f"{row['method']} {row['status']} {row.get('steps')} steps"
                    for row in records
                )
                + f"; elapsed {perf_counter() - started:.1f}s.",
                flush=True,
            )
    with (arguments.output / "executions.jsonl").open("a", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "pilot": arguments.pilot,
                    "instances": len(jobs),
                    "elapsed_seconds": perf_counter() - started,
                    "workers": arguments.workers,
                }
            )
            + "\n"
        )
    print(f"Finished in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
