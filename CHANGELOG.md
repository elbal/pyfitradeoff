# Changelog

## 2.0.1 - 2026-12-31

Documentation and packaging only. The engines, interfaces, experiments and their
results are identical to version 2.0.0.

- Use full addresses for the README links, so that they also work on PyPI.
- Add the repository, documentation, changelog and issue-tracker links, keywords and
  the SPDX licence expression to the package metadata.
- Describe the strict answer convention of the comparison heuristics consistently.
- Add this changelog and a citation file.

## 2.0.0 - 2026-12-31

- Rework the original, LR and FR engines around weight patterns, question budgets and
  cost records. Engines receive the uniform or modal weight pattern instead of reference
  weights, so code written for version 1.0.0 needs updating.
- Reject inconsistent answers without changing the accepted preference information.
- Prepare linear value problems from CSV tables with `LinearProblem`.
- Add the terminal interface and the optional Qt interface in `pyfitradeoff.app`.
- Add the question-selection heuristics of Ciomek, Kadziński and Tervonen for comparison.
- Add the experiment runners, notebooks and case-study inputs.
- Require scikit-learn 1.10 or later.

## 1.0.0 - 2026-04-02

- First release, with the original, LR and FR methods.
