import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from .provenance import record_provenance
from .scaling import FR_THRESHOLD, MARGIN, N_SAMPLES, STEP_CAP, run_worker


def main() -> None:
    """Compare FR target rules on thirty previously generated 50-by-10 instances.

    Notes
    -----
    The least-target control is reused from the scaling study after two fresh
    matched consistency checks. No new problem generation or parameter sweep
    is performed. Raw per-question costs and seeds are retained for all rules.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline", type=Path, default=Path("data/experiments/01_scaling")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/experiments/02_target_ablation")
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    arguments = parser.parse_args()
    inputs = json.loads(
        (arguments.baseline / "inputs.json").read_text(encoding="utf-8")
    )
    assert (
        inputs["samples"],
        inputs["fr_threshold"],
        inputs["margin"],
        inputs["question_budget"],
    ) == (N_SAMPLES, FR_THRESHOLD, MARGIN, STEP_CAP)
    selected = [
        problem
        for problem in inputs["problems"]
        if (problem["n_alternatives"], problem["n_criteria"]) == (50, 10)
        and (not arguments.pilot or problem["run_id"] == 0)
    ]
    baseline = [
        json.loads(line)
        for line in (arguments.baseline / "results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    baseline = [
        dict(row, target_rule="least", provenance=str(arguments.baseline))
        for row in baseline
        if row["method"] == "FR"
        and (row["n_alternatives"], row["n_criteria"]) == (50, 10)
        and (not arguments.pilot or row["run_id"] == 0)
    ]
    expected = 2 if arguments.pilot else 30
    assert len(selected) == len(baseline) == expected
    problems = []
    for original in selected:
        problem = original.copy()
        problem["consequences"] = np.array(problem["consequences"])
        problem["weights"] = np.array(problem["weights"])
        problem["methods"] = ("FR",)
        problems.append(problem)
    arguments.output.mkdir(parents=True, exist_ok=True)
    engine_path = (
        Path(__file__).resolve().parents[1] / "src/pyfitradeoff/optimized_fitradeoff.py"
    )
    manifest = {
        "baseline": str(arguments.baseline),
        "samples": N_SAMPLES,
        "fr_threshold": FR_THRESHOLD,
        "margin": MARGIN,
        "question_budget": STEP_CAP,
        "methods": ["FR"],
        "target_rules": ["least", "random", "most"],
        "target_eligibility": "sample frequency strictly below sample count",
        "frequency_ties": "first original alternative index",
        "problems": selected,
        "baseline_results_sha256": hashlib.sha256(
            (arguments.baseline / "results.jsonl").read_bytes()
        ).hexdigest(),
        "engine_sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest(),
    }
    manifest_path = arguments.output / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Ablation folder contains different inputs or settings.")
    else:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    record_provenance(
        arguments.output,
        (
            Path(__file__),
            Path(__file__).with_name("scaling.py"),
        ),
    )
    started = perf_counter()
    result_path = arguments.output / "results.jsonl"
    checks = [
        dict(problem, target_rules=("least",))
        for problem in problems
        if problem["run_id"] == 0
    ]
    print("Checking least-target controls against the existing runs.", flush=True)
    with Pool(arguments.workers) as pool:
        checked = []
        for records in pool.imap_unordered(run_worker, checks):
            row = records[0]
            previous = next(
                record
                for record in baseline
                if (record["pattern"], record["run_id"])
                == (row["pattern"], row["run_id"])
            )
            assert (row["status"], row["steps"], row["candidates"]) == (
                previous["status"],
                previous["steps"],
                previous["candidates"],
            )
            np.testing.assert_allclose(
                row["constraints"], previous["constraints"], rtol=0, atol=1e-12
            )
            checked.append(row)
        (arguments.output / "control_checks.json").write_text(
            json.dumps(checked), encoding="utf-8"
        )
        print(
            f"Both controls match. Reusing {len(baseline)} least-target runs.",
            flush=True,
        )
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
        pending = []
        for problem in problems:
            rules = tuple(
                rule
                for rule in ("random", "most")
                if not any(
                    (row["pattern"], row["run_id"], row["target_rule"])
                    == (problem["pattern"], problem["run_id"], rule)
                    for row in existing
                )
            )
            if rules:
                pending.append(dict(problem, target_rules=rules))
        with result_path.open("a", encoding="utf-8") as output:
            for instance_idx, records in enumerate(
                pool.imap_unordered(run_worker, pending), start=1
            ):
                output.write(
                    "".join(
                        json.dumps(dict(row, provenance="target_ablation")) + "\n"
                        for row in records
                    )
                )
                output.flush()
                print(
                    f"{instance_idx}/{len(pending)}: "
                    + ", ".join(
                        f"{row['pattern']} {row['target_rule']} {row['status']} {row.get('steps')} steps"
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
