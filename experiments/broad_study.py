import argparse
import json
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.random import SeedSequence, default_rng

from .provenance import record_provenance
from .scaling import generate_valid_weights, run_worker


def main() -> None:
    """Run the broad 7200-instance generated-data experiment.

    Notes
    -----
    Uses root seed 43, sizes 5 through 10 inclusive, both priors and 100
    replicates per cell. Sampling seed 42 is fixed for every instance. Pilot
    uses replicate zero from all 72 cells. Original mode optionally runs only
    the original method. Completion includes the thirtieth accepted answer.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("pilot", "original", "full"), default="pilot"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--output", type=Path, default=Path("data/experiments/07_broad")
    )
    arguments = parser.parse_args()
    seeds = SeedSequence(43).spawn(7200)
    problems = []
    for configuration_idx, (n_alternatives, n_criteria, pattern) in enumerate(
        product(range(5, 11), range(5, 11), ("UNIFORM", "MODAL"))
    ):
        for run_id in range(100):
            random = default_rng(seeds[configuration_idx * 100 + run_id])
            values = random.uniform(0, 1, size=(n_alternatives, n_criteria))
            weights = generate_valid_weights(n_criteria, pattern, random)
            problems.append(
                {
                    "n_alternatives": n_alternatives,
                    "n_criteria": n_criteria,
                    "pattern": pattern,
                    "run_id": run_id,
                    "sampling_seed": 42,
                    "consequences": values,
                    "weights": weights,
                }
            )
    arguments.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "root_seed": 43,
        "sampling_seed": 42,
        "samples": 100000,
        "fr_threshold": 0.2,
        "margin": 1e-6,
        "budget": 30,
        "replicates_per_cell": 100,
        "problems": [
            {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in problem.items()
            }
            for problem in problems
        ],
    }
    manifest_path = arguments.output / "inputs.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    record_provenance(
        arguments.output,
        (
            Path(__file__),
            Path(__file__).with_name("scaling.py"),
        ),
    )
    folder = arguments.output / arguments.mode
    folder.mkdir(exist_ok=True)
    result_path = folder / "results.jsonl"
    existing = (
        [json.loads(line) for line in result_path.read_text().splitlines()]
        if result_path.exists()
        else []
    )
    if arguments.mode == "full" and not existing:
        reused = {}
        for source in (
            arguments.output / "original/results.jsonl",
            arguments.output / "pilot/results.jsonl",
        ):
            if source.exists():
                for line in source.read_text().splitlines():
                    row = json.loads(line)
                    identity = tuple(
                        row[name]
                        for name in (
                            "n_alternatives",
                            "n_criteria",
                            "pattern",
                            "run_id",
                            "method",
                        )
                    )
                    reused[identity] = row
        existing = list(reused.values())
        result_path.write_text(
            "".join(json.dumps(row) + "\n" for row in existing), encoding="utf-8"
        )
    identities = ("n_alternatives", "n_criteria", "pattern", "run_id")
    completed = {
        tuple(row[name] for name in (*identities, "method")) for row in existing
    }
    jobs = []
    for problem in problems:
        if arguments.mode == "pilot" and problem["run_id"] != 0:
            continue
        methods = (
            ("original",) if arguments.mode == "original" else ("original", "LR", "FR")
        )
        identity = tuple(problem[name] for name in identities)
        pending = [method for method in methods if (*identity, method) not in completed]
        if pending:
            jobs.append(dict(problem, methods=pending))
    started = perf_counter()
    print(f"{len(jobs)} instances pending; mode {arguments.mode}.", flush=True)
    with (
        result_path.open("a", encoding="utf-8") as output,
        Pool(arguments.workers) as pool,
    ):
        for idx, records in enumerate(pool.imap_unordered(run_worker, jobs), start=1):
            output.write("".join(json.dumps(row) + "\n" for row in records))
            output.flush()
            if idx % 100 == 0 or idx == len(jobs):
                print(
                    f"{idx}/{len(jobs)} instances; elapsed {perf_counter() - started:.1f}s.",
                    flush=True,
                )
    with (folder / "execution.jsonl").open("a", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "instances": len(jobs),
                    "elapsed_seconds": perf_counter() - started,
                    "workers": arguments.workers,
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
