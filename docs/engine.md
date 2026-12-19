# Engine API

The engine receives fixed marginal values $v_j(x_{ij})$, the descending
criterion order, and the known uniform/modal prior. It does not receive a
reference solution, construct value functions, read input, print progress,
or open plots.

```python
import numpy as np
from pyfitradeoff import OptFITradeoff, Pattern

values = np.array([[0.8, 0.0], [0.0, 1.0]])
engine = OptFITradeoff(values, Pattern.UNIFORM, method="FR", seed=42)

if engine.winner is None:
    question = engine.next_question()
    print(question)
    # The application supplies the decision maker's answer.
    winner = engine.answer(prefer_first=True)
else:
    winner = engine.winner
```

`next_question()` returns a `TradeoffQuestion(criterion_idx, ratio)`. Profile A
improves criterion `criterion_idx` from its worst reference level to marginal
value `ratio`; profile B improves the next criterion to its best reference
level. Every other criterion is at its worst in both profiles.

`answer(True)` imposes `ratio * w[j] >= w[j + 1]`; `answer(False)` imposes the
reverse closed inequality. It returns the sole remaining candidate's index,
or `None`. `engine.winner` also handles completion during initialization.
Calling `next_question()` repeatedly before answering returns the same pending
question without advancing the sampler or fitting another model.

An inconsistent answer raises `InconsistentAnswer`. The rejected answer does
not change accepted constraints, candidates, question count, or the pending
question. This is contradiction detection, not automatic preference repair.

## Preference assumptions

- Criterion values represent preference, with worst = 0 and best = 1.
  They may come from linear or nonlinear criterion value functions.
- Overall preference is additive: `values @ weights`.
- Weights sum to one. Each weight and adjacent descending weight difference
  is at least `margin`, default 1e-6.
- `Pattern.UNIFORM` imposes `w[-1] >= 0.5 * w[0]`; `Pattern.MODAL` imposes
  the reverse closed bound. This describes weight structure, not a sampling
  distribution.
- Answers and candidate optimality allow equality. A unique true winner can
  still leave boundary co-winners in the feasible region. The engine reports
  a winner only when one candidate remains.

## LR and FR

Choose one method per engine. LR selects the adjacent-pair boundary with
greatest balanced accuracy. FR evaluates the two boundaries enclosing all
target-supporting points and chooses the one with greatest specificity. It
uses that boundary only when specificity exceeds `prune_threshold` (default
0.20); otherwise it fits LR. LR is also the fallback when a ratio-extremum LP
cannot be solved. Unnecessary LR models are not trained for an FR question.

Both optimized methods use `n_samples=100_000` retained weights per question,
thinning 10, and one persistent generator seeded by `seed=42`. Reproducibility
requires the same inputs, settings and numerical environment. Seeded
trajectories and question counts of version 1 are not reproduced by version 2.

## Simulations with a known solution

Reference weights belong to the simulation driver, outside the engine:

```python
import numpy as np
from pyfitradeoff import (
    OptFITradeoff,
    QuestionBudgetExceeded,
    run_simulation,
    weight_pattern,
)

values = np.array([[0.8, 0.0], [0.0, 1.0]])
weights = np.array([0.6, 0.4])
engine = OptFITradeoff(values, weight_pattern(weights), method="LR")
try:
    winner = run_simulation(engine, weights, max_questions=30)
except QuestionBudgetExceeded:
    print(engine.active_alternatives())
```

The budget counts additional accepted answers. Initialization may use zero
questions; completion on the final permitted question counts as success.
After exhaustion, the same engine can be continued with another driver call.
Other computational errors propagate.

`engine.solve(respond, max_questions)` provides the complete run loop when
the caller supplies an answer function. The same method works with simulated
or live answers. Asynchronous interfaces use `next_question()`/`answer()`.
Constructors accept a `Pattern` rather than known weights;
`run_simulation()` supplies the reference-weight answer function.

## Preparing CSV data

`LinearProblem` keeps the source criterion order and converts values once,
before engine construction. Excluded columns are omitted before numeric
conversion, so a CSV can retain text notes and identifiers.

```python
from pathlib import Path
import numpy as np
from pyfitradeoff import LinearProblem

problem = LinearProblem.from_csv(
    Path("performances.csv"),
    alternative_column="Alternative",
    exclude=("Notes",),
    value_columns=("Quality",),
)
cost_idx = problem.criteria.index("Cost")
problem.worst[cost_idx], problem.best[cost_idx] = (
    problem.best[cost_idx],
    problem.worst[cost_idx],
)
order = np.array([1, 0])  # Full improvements, most to least valuable.
values = problem.values(order)
```

Raw criteria initially use their observed minimum/maximum as anchors. Set
`worst` and `best` explicitly when the preference-model reference levels
differ; `best < worst` expresses a cost. Columns named in `value_columns`
already contain preference values in [0, 1] and retain zero/one anchors.
They are not rescaled to their observed range, and may contain values from
nonlinear marginal functions. Their displayed profiles use value units.
`problem.criteria` and `problem.profiles(question, order)` keep labels and
profiles aligned with the same order. Reference weights, if used in a
simulation, must follow that order too.

## Costs and diagnostics

`measure_costs=True` enables all metrics together: elapsed seconds, process
CPU seconds, completed questions, explicit LP solves, MCMC draws including
thinning, and fitted classifiers. `engine.costs` exposes initialization,
per-question records, and a total snapshot. Generation and answer times are
combined without counting time spent waiting for the decision maker.
Failed attempts retain their computational costs. Internal dependency solves
are excluded; process CPU time can include concurrent work in the process.

With measurement disabled, timers and cost-record allocations are skipped.
`OptFITradeoff(..., record_diagnostics=True)` separately retains numeric
`BoundaryDiagnostics` for the current question. It does not import Qt or a
plotting backend. Treat diagnostic arrays as read-only.
