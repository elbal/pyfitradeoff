import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

from .provenance import record_provenance
from .scaling import FR_THRESHOLD, MARGIN, N_SAMPLES, STEP_CAP, run_worker

VARIANTS = (
    ("baseline", 100_000, 0.2),
    ("fewer_samples", 10_000, 0.2),
    ("higher_threshold", 100_000, 0.5),
)


def main() -> None:
    """Run two separate FR parameter perturbations on thirty matched instances.

    Notes
    -----
    Reuse the existing 100000-sample/0.2-threshold control. Vary only sample
    count or threshold per variant. No joint parameter grid is generated.
    The numerical engine is the same version checked in the target ablation.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline", type=Path, default=Path("data/experiments/01_scaling")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/experiments/03_sensitivity")
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--controls",
        type=Path,
        default=Path("data/experiments/02_target_ablation"),
        help="Target-ablation output containing the checked engine hash.",
    )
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
        dict(
            row,
            variant="baseline",
            target_rule="least",
            n_samples=N_SAMPLES,
            fr_threshold=FR_THRESHOLD,
            provenance=str(arguments.baseline),
        )
        for row in baseline
        if row["method"] == "FR"
        and (row["n_alternatives"], row["n_criteria"]) == (50, 10)
        and (not arguments.pilot or row["run_id"] == 0)
    ]
    assert len(selected) == len(baseline) == (2 if arguments.pilot else 30)
    engine_path = (
        Path(__file__).resolve().parents[1] / "src/pyfitradeoff/optimized_fitradeoff.py"
    )
    engine_hash = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    checked_engine = json.loads(
        (arguments.controls / "inputs.json").read_text(encoding="utf-8")
    )["engine_sha256"]
    if engine_hash != checked_engine:
        raise ValueError(
            "The engine has changed since the target-ablation control checks."
        )
    arguments.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "baseline": str(arguments.baseline),
        "variants": [
            {"name": name, "n_samples": samples, "fr_threshold": threshold}
            for name, samples, threshold in VARIANTS
        ],
        "method": "FR",
        "target_rule": "least",
        "question_budget": STEP_CAP,
        "margin": MARGIN,
        "problems": selected,
        "engine_sha256": engine_hash,
        "baseline_results_sha256": hashlib.sha256(
            (arguments.baseline / "results.jsonl").read_bytes()
        ).hexdigest(),
    }
    path = arguments.output / "inputs.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(
                "Output folder contains different sensitivity settings or inputs."
            )
    else:
        path.write_text(json.dumps(manifest), encoding="utf-8")
    record_provenance(
        arguments.output,
        (
            Path(__file__),
            Path(__file__).with_name("scaling.py"),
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
    pending = []
    for name, samples, threshold in VARIANTS[1:]:
        for original in selected:
            if any(
                (row["pattern"], row["run_id"], row["variant"])
                == (original["pattern"], original["run_id"], name)
                for row in existing
            ):
                continue
            problem = dict(
                original,
                methods=("FR",),
                variant=name,
                n_samples=samples,
                fr_threshold=threshold,
            )
            problem["consequences"] = np.array(problem["consequences"])
            problem["weights"] = np.array(problem["weights"])
            pending.append(problem)
    print(
        f"{len(pending)} new FR runs; {len(baseline)} existing baseline records.",
        flush=True,
    )
    started = perf_counter()
    with (
        result_path.open("a", encoding="utf-8") as output,
        Pool(arguments.workers) as pool,
    ):
        for run_idx, records in enumerate(
            pool.imap_unordered(run_worker, pending), start=1
        ):
            row = records[0]
            output.write(json.dumps(dict(row, provenance="sensitivity")) + "\n")
            output.flush()
            print(
                f"{run_idx}/{len(pending)}: {row['variant']} {row['pattern']} {row['status']} {row.get('steps')} steps",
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
