# Experiments

From a source checkout:

```bash
uv run --extra notebook jupyter lab notebooks/
```

The notebooks call the modules below using their own Python environment, stream
progress and display compact tables. There are no interactive plotting dependencies
or default plots.

| Notebook | Default |
| --- | --- |
| [Generated experiments](../notebooks/01_generated_experiments.ipynb) | Small scaling pilot; optional full, target, sensitivity, comparator, broad and answer-convention studies. |
| [Case studies](../notebooks/02_case_studies.ipynb) | MAVT cases; the additional cases are selectable. |
| [Worked example](../notebooks/03_worked_example.ipynb) | Three alternatives and criteria, with the actual LR question trace. |

## Protocols

| Study | Design | Module |
| --- | --- | --- |
| Broad generated data | 7200 instances: 5 to 10 alternatives, 5 to 10 criteria, two priors, 100 replicates | `broad_study`, `broad_analysis` |
| Answer convention | Original FITradeoff on the 7200 broad instances and the six case files; closed, strict and fixed-gap answers | `answer_convention` |
| Larger instances | (10,5), (50,5), (100,5), (50,10), (50,20); 30 instances each, split 15/15 by prior | `scaling` |
| Target rule | FR, same thirty (50,10) instances; least/random/most eligible | `target_ablation` |
| Parameter check | Same FR cases; separately 10000 samples or specificity threshold 0.5 | `sensitivity` |
| Simulated comparator | Same thirty (50,10) cases, reused FITradeoff baseline plus three Ciomek heuristics | `simulated_comparison` |
| MAVT cases | Water management and battery chemistries; six methods | `case_comparison --suite mavt` |
| Additional cases | Four further literature cases; six methods | `case_comparison --suite additional` |

All generated studies use root seed 43, a thirty-answer budget, 100000 retained
samples and FR threshold 0.2, except the explicitly varied setting. The broad
study fixes the sampler seed at 42 for every instance. Scaling derives one seed
per instance and matches it across methods. Do not pool these distinct designs.

The target and sensitivity checks retain all alternatives and instances. An
all-sample-winning target is excluded for that question only; zero-frequency
possible winners remain eligible through LP support points. The sensitivity
check varies one parameter at a time, without a joint grid.

MAVT cases use seed 42, thirty answers and Ciomek epsilon 1e-6. The additional
cases use a hundred answers and epsilon 1e-4. The simulated Ciomek comparison
uses epsilon 1e-6 and the same thirty-question cap and per-instance seeds as
scaling. All LPs use GLOP.

The answer-convention check replays original FITradeoff with three readings of
each answer: the closed inequality used by the engines, a strict inequality
tested by maximizing a slack shared by all answers and requiring it to exceed
1e-10, and a fixed utility gap of 1e-6 per answer. It reports, for each reading,
completions, question counts and final candidates, and how many differ from the
closed reading.

Question counts compare original/LR/FR within the same interaction format.
Ciomek compares complete alternatives, so its counts are contextual rather than
equal cognitive-cost measurements. Reference weights answer outside the engines.

## Terminal workflow

Install the notebook extra for pandas, statistical analysis and the Jupyter
kernel. Run from the repository root. Defaults use the numbered folders under
`data/experiments/`:

```bash
uv run --extra notebook python -m experiments.scaling --workers 8
uv run --extra notebook python -m experiments.target_ablation --workers 8
uv run --extra notebook python -m experiments.sensitivity --workers 8
uv run --extra notebook python -m experiments.simulated_comparison --workers 4
uv run --extra notebook python -m experiments.case_comparison --suite mavt --workers 2
uv run --extra notebook python -m experiments.case_comparison --suite additional --workers 4
uv run --extra notebook python -m experiments.broad_study --mode full --workers 8
uv run --extra notebook python -m experiments.broad_analysis
uv run --extra notebook python -m experiments.answer_convention --workers 8
```

Scaling must finish before the three focused simulated studies. Sensitivity
also uses the target-ablation control checks. The answer-convention check reads
the `inputs.json` that the broad study writes in any mode. Custom folders are
supported by `--baseline`, `--controls`, `--inputs` and `--output`; the notebook
supplies these together. Add `--pilot` to scaling, the focused studies and the
answer-convention check for one replicate per prior; use `--mode pilot` for the
broad study. Keep pilot/full dependency chains in separate folders, as the
notebook does. Full broad analysis requires all 21600 method records; pilots
receive descriptive notebook summaries only.

Use `--methods original LR FR` to restrict a case suite to FITradeoff. Case
`--budget` and `--epsilon` are explicit overrides. Broad analysis writes tables
and validation by default. `--figures` additionally saves three publication
figures without opening windows.

## Results and resumption

`inputs.json` records exact values, reference weights, settings and seeds.
`results.jsonl` appends completed runs with status, constraints and full native
cost counters. The broad study separates pilot/original/full record files.
Source snapshots accompany batches. Reusing an unchanged configuration skips
completed records; changing inputs/settings in an existing output folder is
rejected. If an upstream baseline changes, use a fresh dependent-study folder.

Completion rates retain zero-question cases. Budgeted runs contribute the
questions spent, not a successful identification at the cap. Conditional medians
among solved cases must be read with completion rates. Errors and wrong winners
are reported separately. The broad paired tests and median regressions use the
common 4799 nontrivial cases, with Holm correction within test family and prior.
Timings remain diagnostics, not the performance ranking.

Generated results stay ignored under `data/`.
