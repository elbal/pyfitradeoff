import json
import os
import signal
import subprocess
from pathlib import Path

import pandas as pd


def run_commands(commands: list[list[str]], root: Path) -> None:
    """Run experiment modules outside Jupyter and stream their progress.

    Parameters
    ----------
    commands : list[list[str]]
        Argument lists beginning with the notebook kernel's Python executable.
    root : pathlib.Path
        Source checkout used as the working directory.

    Notes
    -----
    Limits numerical libraries to one native thread per worker. Interrupting
    stops the owned process tree, preserving completed JSONL records.
    """
    environment = os.environ.copy()
    environment.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    for command in commands:
        print(subprocess.list2cmdline(command), flush=True)
        with subprocess.Popen(
            command,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name != "nt",
        ) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                returncode = process.wait()
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
            except BaseException:
                if process.poll() is None:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                    else:
                        os.killpg(process.pid, signal.SIGTERM)
                raise


def read_results(paths: dict[str, Path]) -> pd.DataFrame:
    """Read compact result fields from explicit study files, skipping absent files.

    Parameters
    ----------
    paths : dict[str, pathlib.Path]
        Study labels and their result files. Other folders are never
        discovered implicitly or combined with the selected results.

    Returns
    -------
    pandas.DataFrame
        One row per method run, including failures and budget outcomes.
    """
    records = []
    for study, path in paths.items():
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                records.append(
                    {
                        "Study": study,
                        "Method": row["method"],
                        "Target rule": row.get("target_rule", "least"),
                        "Variant": row.get("variant", "baseline"),
                        "Case": row.get("case"),
                        "Status": row["status"],
                        "Questions": row.get("steps"),
                        "Error": row.get("error"),
                    }
                )
    return pd.DataFrame(records)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize completion and capped questions without dropping failed cases.

    Parameters
    ----------
    results : pandas.DataFrame
        Nonempty output of read_results. Rows must be unique method runs.

    Returns
    -------
    pandas.DataFrame
        Full instance counts, completion rates, error counts, median questions
        spent and conditional median among solved runs. Timing is excluded.
    """
    data = results.assign(
        Solved=results["Status"].eq("solved"),
        Failed=~results["Status"].isin(["solved", "budget"]),
        **{
            "Solved questions": results["Questions"].where(
                results["Status"].eq("solved")
            )
        },
    )
    summary = data.groupby(
        ["Study", "Method", "Target rule", "Variant"], sort=False
    ).agg(
        Instances=("Status", "size"),
        Solved=("Solved", "sum"),
        Errors=("Failed", "sum"),
        **{
            "Median questions used": ("Questions", "median"),
            "Median among solved": ("Solved questions", "median"),
        },
    )
    summary["Completion (%)"] = 100 * summary["Solved"] / summary["Instances"]
    return summary.round(2)
