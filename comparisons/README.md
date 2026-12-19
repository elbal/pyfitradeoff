# Ciomek choice comparison

This folder implements three question-selection heuristics from Ciomek,
Kadzinski, and Tervonen, *European Journal of Operational Research* 262(2),
693–707 (2017), [DOI: 10.1016/j.ejor.2017.04.021](https://doi.org/10.1016/j.ejor.2017.04.021),
adapted to FITradeoff's preference model. The related ranking paper is in
*Omega* 71, 27–45 (2017), [DOI: 10.1016/j.omega.2016.08.012](https://doi.org/10.1016/j.omega.2016.08.012).

The independent Python code is separate from the package API and wheel, and
uses the project's existing dependencies. No Java installation is required.

## Heuristics

| Method | Paper notation | Question selection |
| --- | --- | --- |
| `E-POA` | H E-POA-N | Minimize the expected number of possible winners, considering every unresolved pair. |
| `W-POA-P` | H W-POA-P | Minimize the worst-case number of possible winners, comparing possible winners. |
| `RAND-P` | H RAND-P | Randomly compare two possible winners. |

When two possible winners remain, only their pair is considered. A pair is
informative only when both strict orderings are still possible somewhere in
the feasible weight region. This is checked by maximizing utility differences;
a preference must attain the configured positive epsilon. Equal best scores are broken randomly.

## Preference model

Use the same `consequences`, reference `weights`, and `margin` as in the
FITradeoff simulation. The FITradeoff engine receives the inferred pattern;
its simulation driver supplies the reference weights for answers:

- `consequences` contains the already evaluated marginal values v(x). There is
  no column normalization, knot interpolation, or marginal-function estimation.
- Columns follow descending weight order. Weights sum to one, each weight is
  at least `margin`, and each adjacent difference is at least `margin`.
- The uniform prior imposes the last weight >= half the first weight. The
  modal prior imposes the reverse inequality. As in FITradeoff, the supplied
  weights determine which prior is known to the elicitation procedure.
- Ciomek answers impose U(preferred) >= U(other) + epsilon. A possible winner
  must beat every competitor by epsilon under one common feasible vector.
  These retain the author model's strict preference/optimality convention.
  FITradeoff continues to store closed answers and weak candidate optimality;
  this difference must be disclosed when reporting comparisons.

The weight margin is 1e-6. The separate utility epsilon defaults to 1e-4,
the value shown in the [author README example](https://github.com/kciomek/vfeqs).
It is configurable, not claimed as a universal paper constant. The author
maximizes common epsilon and tests whether its maximum reaches the configured
minimum. Fixed-epsilon feasibility is equivalent for these checks. All LPs
use GLOP, as does FITradeoff; sampling uses hopsy instead of Polyrun.
Simulated comparisons with true utility gaps below epsilon are rejected rather
than treated as valid strict answers. True weights are used to infer the prior and
simulate answers; they are not supplied to the question-selection LPs or MCMC.

These are adaptations of the original setting. The
[author implementation](https://github.com/kciomek/vfeqs) estimates monotone
marginal functions and uses a positive epsilon for strict preferences and
strict candidate optimality. The comparison here retains the POA selection
objectives while aligning the feasible weight model with FITradeoff. It is
not a reproduction of the original paper's complete experimental setting.
Questions still compare whole existing alternatives, whereas FITradeoff asks
about hypothetical profiles involving two criteria.

## Usage

Run from the repository root after installing the project:

```python
import numpy as np
from comparisons.ciomek2017 import CiomekChoice
from pyfitradeoff import QuestionBudgetExceeded

consequences = np.array(
    [
        [0.8, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.45, 0.45, 0.45],
    ]
)
weights = np.array([0.6, 0.25, 0.15])
solver = CiomekChoice(consequences, weights, method="E-POA", seed=42)
try:
    winner = solver.solve(max_questions=30)
    print(f"Best alternative: {winner}.")
except QuestionBudgetExceeded:
    print(f"Unresolved candidates: {solver.active_alternatives()}.")
```

`solve()` counts additional questions and retains state for continuation.
It returns only when one possible winner remains. `QuestionBudgetExceeded`
also reports cases where multiple candidates remain but no informative pair
is left. Even a unique true winner can leave boundary-tied candidates under
closed answer constraints. Such cases must be reported as unresolved in
experiments. The procedure does not select an arbitrary winner or keep
repeating an answered pair.

Simulation treats an exact utility tie as a valid closed answer in favor of
the first question alternative; it does not infer an equality constraint.
For external answers, call `select_question()` and `answer(preferred, other)`.

`question_scores()` exposes pairs, both successor candidate counts,
probabilities, and final scores. Hypothetical answers and successor optimality
use the same closed inequalities as actual answers. `sample_models()` returns
feasible normalized weights. E-POA uses uniform-target hopsy sampling with
100,000 retained samples and thinning 10 by default, matching optimized
FITradeoff's settings. Sampled ties split probability equally between the two
binary answers. Supplied samples can be passed to `question_scores()` for
deterministic score checks. Seeded streams are reproducible in Python; they
are not intended to reproduce the authors' Java streams.

## Verification

```bash
python -m comparisons.verify_ciomek2017
```

The checks independently rebuild candidate LPs in SciPy/HiGHS, maximizing a
common strict utility margin. They verify candidates, both hypothetical
successor counts, scores, sampling feasibility and reproducibility on the
four additional cases under `examples/case_studies` and uniform/modal
synthetic inputs. Additional tests
confirm that a strict answer removes a boundary co-winner, and that true ties
and insufficient utility gaps cannot silently become strict answers.
No graphics are opened. This verifies the fixed-v(x) adaptation, not
equivalence with the authors' Java implementation of the full
marginal-function model. No author source is incorporated into this
implementation.

FRAI entropy variants, ranking methods, and lookahead extensions are not
implemented here.
