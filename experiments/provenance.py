import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path


def record_provenance(folder: Path, sources: tuple[Path, ...]) -> None:
    """Save numerical environment and source snapshots before a batch.

    Parameters
    ----------
    folder : pathlib.Path
        Existing output directory. Previous provenance must match to resume.
    sources : tuple[pathlib.Path, ...]
        Experiment-specific modules in addition to the shared numerical engine.

    Raises
    ------
    ValueError
        Recorded numerical dependencies or source hashes differ. Use a fresh
        output folder rather than mixing implementations in one result file.
    """
    root = Path(__file__).resolve().parents[1]
    paths = (
        *(
            root / "src/pyfitradeoff" / name
            for name in (
                "original_fitradeoff.py",
                "optimized_fitradeoff.py",
                "_sampling.py",
                "costs.py",
                "simulation.py",
                "questions.py",
            )
        ),
        Path(__file__),
        *sources,
    )
    metadata = {
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "scikit-learn",
                "ortools",
                "hopsy",
            )
        },
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
    }
    path = folder / "environment.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != metadata:
        raise ValueError(
            "The numerical environment or sources changed. Use a fresh output folder."
        )
    for source in paths:
        (folder / source.name).write_bytes(source.read_bytes())
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
