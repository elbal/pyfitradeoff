# pyfitradeoff

Python implementation of the Flexible and Interactive Tradeoff (FITradeoff) method for
multiple-criteria choice problems with an additive value model. The decision maker
answers simple tradeoff questions between two hypothetical consequences; the method
stops when a single alternative can still be the best one.

The package provides three ways of selecting the next question:

| Method | Class | Question selection |
| --- | --- | --- |
| Original | `FITradeoff` | Midpoint heuristic of de Almeida et al. (2016). |
| LR | `OptFITradeoff(method="LR")` | Samples the feasible weights, targets the least frequent potentially optimal alternative and separates it with a class-balanced logistic regression. |
| FR | `OptFITradeoff(method="FR")` | Same sampling and target, with a full-recall boundary chosen by specificity and LR as fallback. |

The repository also contains the choice heuristics of Ciomek, Kadziński and Tervonen
(2017) as comparators, the inputs and runners of the experiments in the accompanying
paper, and two interactive applications for trying the methods on your own data.

## Installation

Python 3.12 or later is required.

```bash
pip install pyfitradeoff
```

This installs the engines only. The Qt interface is optional:

```bash
pip install "pyfitradeoff[gui]"
```

The experiments, notebooks and example data are in the
[source repository](https://github.com/elbal/pyfitradeoff):

```bash
git clone https://github.com/elbal/pyfitradeoff.git
```

Changes between versions are listed in the
[changelog](https://github.com/elbal/pyfitradeoff/blob/main/CHANGELOG.md).

## Quick start

The engine receives the marginal values of the alternatives, with criteria in
descending order of weight, and the known weight pattern. It returns one question at a
time and accepts the answer.

```python
import numpy as np
from pyfitradeoff import OptFITradeoff, Pattern

values = np.array([[0.8, 0.0], [0.0, 1.0]])
engine = OptFITradeoff(values, Pattern.UNIFORM, method="FR", seed=42)

while engine.winner is None:
    question = engine.next_question()
    # Profile A raises criterion question.criterion_idx to marginal value
    # question.ratio; profile B raises the next criterion to its best level.
    prefer_first = True  # The decision maker's answer.
    engine.answer(prefer_first)

print(engine.winner)
```

To simulate a decision maker with known weights:

```python
import numpy as np
from pyfitradeoff import FITradeoff, run_simulation, weight_pattern

values = np.array([[0.8, 0.0], [0.0, 1.0]])
weights = np.array([0.6, 0.4])
engine = FITradeoff(values, weight_pattern(weights))
winner = run_simulation(engine, weights, max_questions=30)
```

The [engine guide](https://github.com/elbal/pyfitradeoff/blob/main/docs/engine.md)
covers the preference assumptions, the LR and FR settings, inconsistent answers, CSV
preparation and cost records.

## Interactive use

From a source checkout, which contains the example table:

```bash
pyfitradeoff examples/decision_problem.csv --method FR
pyfitradeoff-gui
```

Both applications start from a table of raw performances, ask for criterion directions
and the ranking of the criteria, and then run the original, LR or FR method on the same
problem, so the three can be compared question by question. See the
[interface guide](https://github.com/elbal/pyfitradeoff/blob/main/docs/interfaces.md).

## Repository layout

| Path | Content | Available from |
| --- | --- | --- |
| `src/pyfitradeoff/` | Engines, questions, cost records, simulation driver and CSV preparation. | `pip install pyfitradeoff` |
| `src/pyfitradeoff/app/` | Terminal and Qt interfaces. Importing `pyfitradeoff` does not load them. | The `gui` extra, for Qt |
| `comparisons/` | Ciomek, Kadziński and Tervonen choice heuristics and their verification. See [its guide](https://github.com/elbal/pyfitradeoff/blob/main/comparisons/README.md). | Source checkout |
| `examples/` | Example decision problem and the case-study inputs. See [its guide](https://github.com/elbal/pyfitradeoff/blob/main/examples/README.md). | Source checkout |
| `experiments/` | Runners of the generated-data and case-study experiments. See [its guide](https://github.com/elbal/pyfitradeoff/blob/main/experiments/README.md). | Source checkout |
| `notebooks/` | JupyterLab notebooks that call the runners. | Source checkout, `notebook` extra |

## Reproducing the experiments

From a source checkout, with [uv](https://docs.astral.sh/uv/):

```bash
uv run --extra notebook jupyter lab notebooks/
```

| Notebook | Content |
| --- | --- |
| [Generated experiments](https://github.com/elbal/pyfitradeoff/blob/main/notebooks/01_generated_experiments.ipynb) | Broad 7200-instance study, larger instances, target and parameter checks, comparator and answer-convention check. |
| [Case studies](https://github.com/elbal/pyfitradeoff/blob/main/notebooks/02_case_studies.ipynb) | Water-management and battery illustrations, and four additional literature cases. |
| [Worked example](https://github.com/elbal/pyfitradeoff/blob/main/notebooks/03_worked_example.ipynb) | The three-alternative example, question by question. |

All inputs are generated from fixed seeds or read from `examples/`. The same runners
work from the terminal; the
[experiment guide](https://github.com/elbal/pyfitradeoff/blob/main/experiments/README.md)
lists the protocols, settings and commands. Results are written under the ignored `data/` folder.

## Citation

If you use this library in your research, please cite:

> Balugani, E., Zhao, Q., Lolli, F., & Gamberini, R. (2026). Efficient preference
> elicitation in flexible and interactive tradeoff using sampling and machine learning
> for query selection. Manuscript submitted for publication.

```bibtex
@unpublished{balugani2026fitradeoff,
  author = {Balugani, Elia and Zhao, Qian and Lolli, Francesco and Gamberini, Rita},
  title = {Efficient preference elicitation in flexible and interactive tradeoff using sampling and machine learning for query selection},
  year = {2026},
  note = {Manuscript submitted for publication},
}
```

Please also cite the original FITradeoff method (de Almeida et al., 2016), on which this
library builds. If you use the E-POA, W-POA-P or RAND-P heuristics in `comparisons/`, cite
Ciomek et al. (2017) as well. The full references are listed below.

## References

This is an independent implementation. It is not affiliated with or endorsed by the
authors of the works listed here or of the studies cited under `examples/`.

The original FITradeoff method:

> de Almeida, A. T., de Almeida, J. A., Costa, A. P. C. S., & de Almeida-Filho, A. T.
> (2016). A new method for elicitation of criteria weights in additive models: Flexible
> and interactive tradeoff. *European Journal of Operational Research*, 250(1), 179–191.
> <https://doi.org/10.1016/j.ejor.2015.08.058>

The comparison heuristics in `comparisons/`:

> Ciomek, K., Kadziński, M., & Tervonen, T. (2017). Heuristics for selecting pair-wise
> elicitation questions in multiple criteria choice problems. *European Journal of
> Operational Research*, 262(2), 693–707. <https://doi.org/10.1016/j.ejor.2017.04.021>

> Ciomek, K., Kadziński, M., & Tervonen, T. (2017). Heuristics for prioritizing
> pair-wise elicitation questions with additive multi-attribute value models. *Omega*,
> 71, 27–45. <https://doi.org/10.1016/j.omega.2016.08.012>

The case-study inputs under `examples/` reproduce values published in the studies
cited in that folder. They remain the work of their authors and are included only to
reproduce the experiments.

## License

The code is released under the
[MIT License](https://github.com/elbal/pyfitradeoff/blob/main/LICENSE).
The licence does not extend to the case-study data described above. Optional third-party
dependencies, including Qt through PySide6, retain their own licences.
