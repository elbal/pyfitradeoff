import json
from pathlib import Path
import numpy as np
from numpy import typing as npt
import pandas as pd

from pyfitradeoff import BestAlternativeFound, FITradeoff, OptFITradeoff


def normalize_matrix(
        matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    col_min = matrix.min(axis=0)
    col_max = matrix.max(axis=0)

    col_range = col_max - col_min
    col_range[col_range == 0] = 1.0

    return (matrix-col_min) / col_range


def run_model(model: FITradeoff | OptFITradeoff) -> int:
    while True:
        if model.steps >= 100:
            break
        try:
            model.step()
            print(model.steps)
        except BestAlternativeFound:
            break

    return model.steps


def evaluate_folder(folder_path: str | Path) -> tuple[pd.DataFrame, dict]:
    folder_path = Path(folder_path)
    results = []
    constraints = {}

    for file_path in folder_path.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        consequences = np.array(data["consequences"], dtype=np.float64)
        if not data["normalized consequences"]:
            consequences = normalize_matrix(consequences)

        weights = np.array(data["weights"], dtype=np.float64)
        if not data["normalized weights"]:
            weights = weights / np.sum(weights)

        weights_order = np.argsort(weights)[::-1]
        weights = weights[weights_order]
        consequences = consequences[:, weights_order]

        models = {
            "original": FITradeoff(consequences=consequences, weights=weights),
            "lr": OptFITradeoff(
                consequences=consequences, weights=weights, method="lr"),
            "fr": OptFITradeoff(
                consequences=consequences, weights=weights, method="fr")}

        row = {
            "file": file_path.name,
            "n_weights alternatives": consequences.shape[0],
            "n_weights criteria": consequences.shape[1]}
        for name, model in models.items():
            steps = run_model(model)
            row[f"{name} steps"] = steps

            if model.constraint_list:
                w_cols = [f"w{k+1}" for k in range(consequences.shape[1])]
                df_steps = pd.DataFrame(model.constraint_list, columns=w_cols)
                df_steps["b"] = 0.0
                df_steps.index += 1

                constraints[f"{file_path.stem}_{name}_steps"] = df_steps
        results.append(row)

    return pd.DataFrame(results), constraints


def main():
    folder = "../data/FITradeoff/case studies tests"
    df_metrics, constraints = evaluate_folder(folder)

    for filename, df_steps in constraints.items():
        df_steps.to_csv(f"{folder}/{filename}.csv", index_label="question")

    output_file = folder + "/results.csv"
    df_metrics.to_csv(output_file, index=False)


if __name__ == "__main__":
    main()
