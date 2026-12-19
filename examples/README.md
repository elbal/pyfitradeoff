# Example data

`decision_problem.csv` is a synthetic raw-performance table for the CLI and Qt
interface. Select criterion columns, directions, reference levels and swing
ordering during setup; numerical reference weights are not needed.

| Folder | Purpose |
| --- | --- |
| [mavt_cases](mavt_cases/README.md) | Water-management and battery-chemistry illustrations based on additive MAVT studies. |
| [case_studies](case_studies/README.md) | Four additional literature cases. |

The case files reproduce numerical values published in the cited studies. The
data remain the work of their authors: cite the original study when using a
case, and refer to it for the authoritative values. The files are included only
to reproduce the experiments; the project licence covers the code and the
synthetic `decision_problem.csv`.

Case JSON files store benefit-oriented `consequences`, descending simulation
`weights`, normalization flags, source provenance and explicit criterion labels.
The additional cases also retain their source-order matrices, weights and
criterion mapping. Both value and weight arrays move with the same permutation.
Already evaluated marginal values must not be rescaled to observed extremes.

`pyfitradeoff.LinearProblem` reads raw CSVs for application workflows;
`experiments.cases.load_case` reads these fixed-value experiment inputs.
The distinction is deliberate: the numerical engine receives evaluated values,
while reference weights belong to the external simulated decision maker.

Run either suite through [the experiment notebook](../notebooks/02_case_studies.ipynb)
or `python -m experiments.case_comparison --suite mavt` (or `additional`).
Inputs are included in the source distribution; the wheel contains the library.
Generated outputs stay outside these folders.
