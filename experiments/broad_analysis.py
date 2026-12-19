import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.stats.multitest import multipletests


def main() -> None:
    """Validate the complete broad study and regenerate its analysis.

    Notes
    -----
    Retains all 7200 instances for primary completion rates. Statistical step
    comparisons and median regressions use the 4799 instances requiring a
    question under the initial restrictions. Their outcomes are questions spent under the common cap, not an
    estimate of uncapped convergence time. Multiple-comparison adjustment
    matches the three comparisons within each test family and weight pattern.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("data/experiments/07_broad")
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Save the three publication figures; no windows are opened.",
    )
    arguments = parser.parse_args()
    folder = arguments.output
    manifest = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    identity = ("n_alternatives", "n_criteria", "pattern", "run_id")
    inputs = {tuple(p[k] for k in identity): p for p in manifest["problems"]}
    rows = []
    for line in (
        (folder / "full/results.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        rows.append(json.loads(line))
    assert len(rows) == 21600, len(rows)
    assert len({tuple(row[k] for k in (*identity, "method")) for row in rows}) == 21600
    records = []
    for row in rows:
        problem = inputs[tuple(row[k] for k in identity)]
        weights = np.array(problem["weights"])
        values = np.array(problem["consequences"])
        assert row["status"] in ("solved", "budget") and row["error"] is None
        assert row["expected_winner"] == int((values @ weights).argmax())
        assert row["expected_winner"] in row["candidates"]
        assert np.all(
            np.array(row["constraints"]).reshape(-1, len(weights)) @ weights <= 1e-8
        )
        assert np.max(np.abs(row["constraints"]), initial=0.0) <= 1.0 + 1e-9
        assert row["steps"] == row["costs"]["questions"]
        for metric in ("lp_solves", "sampling_draws", "classifier_fits"):
            assert row["costs"][metric] == row["initialization"][metric] + sum(
                q[metric] for q in row["questions"]
            )
        if row["status"] == "solved":
            assert row["winner"] == row["expected_winner"] and row["candidates"] == [
                row["winner"]
            ]
        else:
            assert row["steps"] == 30 and len(row["candidates"]) > 1
        records.append(
            {
                key: row[key]
                for key in (
                    *identity,
                    "method",
                    "status",
                    "steps",
                    "winner",
                    "expected_winner",
                    "sampling_seed",
                    "wall_seconds",
                )
            }
        )
    data = pd.DataFrame(records)
    data.to_csv(folder / "runs.csv", index=False)
    wide = data.pivot(index=list(identity), columns="method", values="steps")
    nonzero = wide[(wide != 0).all(axis=1)].index
    assert len(nonzero) == 4799
    summaries = []
    for pattern in ("all", "UNIFORM", "MODAL"):
        for cohort in ("all", "nonzero"):
            selected = (
                data
                if cohort == "all"
                else data.set_index(list(identity)).loc[nonzero].reset_index()
            )
            if pattern != "all":
                selected = selected[selected.pattern == pattern]
            for method in ("original", "LR", "FR"):
                group = selected[selected.method == method]
                solved = group[group.status == "solved"]
                summaries.append(
                    {
                        "pattern": pattern,
                        "cohort": cohort,
                        "method": method,
                        "runs": len(group),
                        "solved": len(solved),
                        "budget": len(group) - len(solved),
                        "completion_percent": len(solved) * 100 / len(group),
                        "median_used": float(group.steps.median()),
                        "median_solved": float(solved.steps.median()),
                        "initially_solved": int((group.steps == 0).sum()),
                    }
                )
    summary = pd.DataFrame(summaries)
    summary.to_csv(folder / "summary.csv", index=False)
    tests = []
    regressions = []
    nontrivial = wide.loc[nonzero].reset_index()
    comparisons = [
        ("original", "FR", "greater"),
        ("original", "LR", "greater"),
        ("LR", "FR", "two-sided"),
    ]
    for pattern in ("UNIFORM", "MODAL"):
        group = nontrivial[nontrivial.pattern == pattern]
        friedman = stats.friedmanchisquare(
            *[group[method] for method in ("original", "LR", "FR")]
        )
        for test in ("Wilcoxon", "Sign"):
            raw = []
            for first, second, alternative in comparisons:
                difference = group[first] - group[second]
                result = (
                    stats.wilcoxon(group[first], group[second], alternative=alternative)
                    if test == "Wilcoxon"
                    else stats.binomtest(
                        int((difference > 0).sum()),
                        n=int((difference != 0).sum()),
                        p=0.5,
                        alternative=alternative,
                    )
                )
                raw.append(float(result.pvalue))
            rejected, adjusted, _, _ = multipletests(raw, alpha=0.05, method="holm")
            for idx, (first, second, alternative) in enumerate(comparisons):
                tests.append(
                    {
                        "pattern": pattern,
                        "test": test,
                        "first": first,
                        "second": second,
                        "alternative": alternative,
                        "raw_p": raw[idx],
                        "holm_p": float(adjusted[idx]),
                        "significant": bool(rejected[idx]),
                        "friedman_statistic": float(friedman.statistic),
                        "friedman_p": float(friedman.pvalue),
                    }
                )
        design = np.column_stack([np.ones(len(group)), group.n_criteria.to_numpy()])
        for method in ("original", "LR", "FR"):
            model = QuantReg(group[method].to_numpy(), design).fit(q=0.5, max_iter=5000)
            regressions.append(
                {
                    "pattern": pattern,
                    "method": method,
                    "intercept": float(model.params[0]),
                    "slope": float(model.params[1]),
                    "slope_p": float(model.pvalues[1]),
                    "pseudo_r2": float(model.prsquared),
                }
            )
    pd.DataFrame(tests).to_csv(folder / "statistical_tests.csv", index=False)
    pd.DataFrame(regressions).to_csv(folder / "median_regressions.csv", index=False)
    if arguments.figures:
        figures = folder / "figures"
        figures.mkdir(exist_ok=True)
        plt.rcParams.update(
            {
                "font.size": 11,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "savefig.dpi": 300,
            }
        )
        fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
        ax.boxplot(
            [nontrivial[m] for m in ("original", "LR", "FR")],
            tick_labels=["Original", "LR", "FR"],
            showfliers=False,
            patch_artist=False,
            medianprops={"color": "black", "linewidth": 1.6},
        )
        ax.set(ylabel="Questions used (30-question budget)", ylim=(0, 31))
        ax.set_yticks(range(0, 31, 5))
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(figures / "figure 4.png")
        fig.savefig(figures / "figure 4.pdf")
        plt.close(fig)
        for figure_idx, pattern in [(5, "UNIFORM"), (6, "MODAL")]:
            group = nontrivial[nontrivial.pattern == pattern]
            fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
            for method, label, marker, style in [
                ("original", "Original", "x", "-"),
                ("LR", "LR", "o", "--"),
                ("FR", "FR", "s", ":"),
            ]:
                medians = group.groupby("n_criteria")[method].median()
                r = next(
                    r
                    for r in regressions
                    if r["pattern"] == pattern and r["method"] == method
                )
                x = np.linspace(5, 10, 100)
                ax.plot(
                    x, r["intercept"] + r["slope"] * x, color="black", ls=style, lw=1.4
                )
                ax.scatter(
                    medians.index,
                    medians.to_numpy(),
                    color="black",
                    marker=marker,
                    s=35,
                )
                ax.plot([], [], color="black", ls=style, marker=marker, label=label)
            ax.set(
                xlabel="Number of criteria",
                ylabel="Median questions used",
                xticks=range(5, 11),
                ylim=(0, 31),
            )
            ax.set_yticks(range(0, 31, 5))
            ax.grid(alpha=0.2)
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="outside upper center",
                ncol=3,
                frameon=False,
            )
            fig.savefig(figures / f"figure {figure_idx}.png")
            fig.savefig(figures / f"figure {figure_idx}.pdf")
            plt.close(fig)
    environment = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "native_threads": 1,
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "scikit-learn",
                "statsmodels",
                "ortools",
                "hopsy",
                "matplotlib",
            )
        },
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.glob("*.py")
        },
    }
    (folder / "analysis_environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    (folder / "validation.txt").write_text(
        "21600 unique method records; all 7200 input identities matched. All final records solved or budget; no errors or wrong winners. True reference winner retained and every accepted answer satisfied by reference weights. Native operation counts reconcile. All 7200 included in primary completion rates; the same 4799 nontrivial cases are explicitly identified for capped-step analyses.\n",
        encoding="utf-8",
    )
    print(summary[(summary.pattern == "all")].to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False))


if __name__ == "__main__":
    main()
