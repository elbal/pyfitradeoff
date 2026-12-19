# MAVT cases

| File | Alternatives | Criteria | Source |
| --- | ---: | ---: | --- |
| `water_management.json` | 5 | 11 | [Psomas et al., Table 7](https://doi.org/10.1007/s12351-018-0436-8) |
| `battery_chemistries.json` | 7 | 8 | [Cellura et al., Tables 2–5](https://doi.org/10.1016/j.enconman.2024.119312) |

Water values are the published marginal values, without observed-range
rescaling. The rounded source weights sum to 1.013 and are normalized. The
second member of each tied pair receives a declared 2e-6 reduction after the
first normalization; renormalization then preserves the required strict gap.

Battery values reconstruct linear marginal values from the rounded physical
performances, using observed min/max anchors. Benefits are energy density,
cycle lifetime, safety and recycling; manufacturing cost, GWP, resource depletion
and supply risk are costs. Domain weights use the source S3 configuration
(0.8/0.2), multiplied by its within-domain weights and normalized. This stated
reconstruction does not claim to reproduce every source index.

Each file lists alternatives and source criterion IDs in engine order, with
both values and weights reordered together. Source notes record the choices.
Default comparison: seed 42, 100000 samples, thirty answers and strict Ciomek
epsilon 1e-6. FITradeoff retains closed answer constraints. All six methods run
from `python -m experiments.case_comparison --suite mavt` or the notebook.

The values belong to the cited studies and are reproduced here only for the
experiments.
