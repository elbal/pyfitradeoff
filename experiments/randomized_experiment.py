from itertools import product
from multiprocessing import Pool
import numpy as np
from numpy.random import SeedSequence, default_rng
import pandas as pd
import time
from pyfitradeoff import BestAlternativeFound, FITradeoff, OptFITradeoff

import warnings

SEED = 43
N_RUNS = 100
ALTERNATIVES_RANGE = range(5, 11)  # 5 to 10
CRITERIA_RANGE = range(5, 11)  # 5 to 10
PATTERNS = ["UNIFORM", "MODAL"]
MARGIN = 1e-6
STEP_CAP = 30


def generate_valid_weights(n_criteria, pattern, rng):
    staircase_sum = (n_criteria*(n_criteria+1)/2) * MARGIN * 1.1
    while True:
        if pattern == "UNIFORM":
            weights = rng.uniform(10, 15, size=n_criteria)
        else:
            weights = rng.exponential(scale=1.0, size=n_criteria)
        weights = np.sort(weights)[::-1]
        weights /= weights.sum()
        weights *= (1.0-staircase_sum)
        for j in range(n_criteria):
            weights[j] += (n_criteria-j) * MARGIN * 1.1

        is_uniform = weights[-1] >= 0.5 * weights[0]
        uniform_check = pattern == "UNIFORM" and is_uniform
        modal_check = pattern == "MODAL" and not is_uniform
        if uniform_check or modal_check:
            if weights[-1] > MARGIN and np.all(np.diff(weights) < -MARGIN):
                return weights


def generate_all_problems():
    ss = SeedSequence(SEED)
    n_runs = (
            len(list(ALTERNATIVES_RANGE)) * len(list(CRITERIA_RANGE)) *
            len(PATTERNS) * N_RUNS)
    seeds = ss.spawn(n_runs)

    problems = []
    seed_idx = 0
    for n_alternatives, n_criteria, pattern in product(ALTERNATIVES_RANGE, CRITERIA_RANGE, PATTERNS):
        for run_id in range(N_RUNS):
            rng = default_rng(seeds[seed_idx])
            seed_idx += 1

            consequences = rng.uniform(0, 1, size=(n_alternatives, n_criteria))
            weights = generate_valid_weights(n_criteria, pattern, rng)
            problems.append({
                "n_alternatives": n_alternatives, "n_criteria": n_criteria,
                "pattern": pattern, "run_id": run_id,
                "consequences": consequences, "weights": weights})
    return problems


def run_worker(problem):
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

    result = {
        "n_alternatives": problem["n_alternatives"],
        "n_criteria": problem["n_criteria"], "pattern": problem["pattern"],
        "run_id": problem["run_id"]}
    consequences = problem["consequences"]
    weights = problem["weights"]
    try:
        original = FITradeoff(
            consequences=consequences, weights=weights, margin=MARGIN)
        for _ in range(STEP_CAP):
            original.step()
        result["original_steps"] = original.steps
        result["original_finished"] = False
    except BestAlternativeFound:
        result["original_steps"] = original.steps
        result["original_finished"] = True
    except Exception:
        result["original_steps"] = None
        result["original_finished"] = False

    try:
        lr = OptFITradeoff(
            consequences=consequences, weights=weights, method="LR",
            margin=MARGIN)
        for _ in range(STEP_CAP):
            lr.step()
        result["lr_steps"] = lr.steps
        result["lr_finished"] = False
    except BestAlternativeFound:
        result["lr_steps"] = lr.steps
        result["lr_finished"] = True
    except Exception:
        result["lr_steps"] = None
        result["lr_finished"] = False

    try:
        solver_fr = OptFITradeoff(
            consequences=consequences, weights=weights, method="FR",
            margin=MARGIN)
        for _ in range(STEP_CAP):
            solver_fr.step()
        result["fr_steps"] = solver_fr.steps
        result["fr_finished"] = False
    except BestAlternativeFound:
        result["fr_steps"] = solver_fr.steps
        result["fr_finished"] = True
    except Exception:
        result["fr_steps"] = None
        result["fr_finished"] = False

    return result


def main():
    start_gen = time.time()
    all_data = generate_all_problems()
    print(
        f"Generated {len(all_data)} problems in {time.time()-start_gen:.2f}s.")

    print(f"Executing {len(all_data)} simulations.")
    start_sim = time.time()
    with Pool() as pool:
        final_results = pool.map(run_worker, all_data)
    df = pd.DataFrame(final_results)

    timestamp = time.strftime("%Y_%m_%d_%H_%M_%S")
    filepath = (
        f"../data/FITradeoff/randomized experiment/"
        f"randomized_experiment_results_{timestamp}.csv")
    df.to_csv(filepath, index=False)
    print(f"Total simulation time: {time.time()-start_sim:.2f}s.")


if __name__ == "__main__":
    main()
