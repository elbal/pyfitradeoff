# Additional case inputs

Each file contains source-order data and a descending-weight version used by the experiment runners. `original criteria` identifies the source columns; `criteria` identifies the reordered columns. Every weight moves with its criterion values. Supplied `consequences` are benefit-oriented values: larger means preferred.

| File | Source input | Transformation |
| --- | --- | --- |
| `consequences_01.json` | [Wu et al., Table 5](https://doi.org/10.1016/j.jclepro.2021.129233) | Retain the published benefit-oriented normalized scores. |
| `consequences_02.json` | [Haktanır and Kahraman, Table 11](https://doi.org/10.1016/j.eswa.2023.122382) | Reverse the four cost columns with `1-x`; retain conformability. |
| `consequences_03.json` | [Alamri et al., Table 2](https://doi.org/10.1016/j.ijhydene.2023.10.324) | Observed min-max scaling; reverse CO₂ emissions, capital, fixed operating, variable operating, feedstock and annual costs. |
| `consequences_04.json` | [Bulut and Özcan, Table 13](https://doi.org/10.1016/j.est.2021.102376) | Observed min-max scaling; reverse the six environmental/economic costs and retain technological performance and maturity. |

The Alamri source treats its CO₂ indicator as a benefit despite calling it an emissions indicator. This input uses the opposite convention: CO₂ production is minimized, and energy efficiency is maximized.

Rounded reference-weight adjustments are stated in each file. These inputs provide fixed marginal values for FITradeoff; their source methods are not all additive MAVT models. The values belong to the cited studies and are reproduced here only for the experiments.
