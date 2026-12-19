# Interactive interfaces

Both interfaces live in `pyfitradeoff.app` and use the same engine operations as the
API. Importing `pyfitradeoff` does not load them. The Qt interface needs the `gui`
extra: `pip install "pyfitradeoff[gui]"`.

## Terminal

Start from a raw numeric CSV, with alternative names in the first column and
criterion names, optionally including units, in the header:

```bash
pyfitradeoff examples/decision_problem.csv --method FR --no-plot
```

The CLI asks for criterion directions and worst/best reference levels, the
ranking of full criterion improvements, an initial tradeoff comparison, and
subsequent preferences between raw-outcome profiles. It does not ask for
weights or a precomputed value matrix. The CLI uses linear value functions;
nonlinear function elicitation is not implemented.

Use `--method original`, `--method LR`, or `--method FR`. `--plot` opens the
optional Qt boundary viewer. Plotting is disabled by default. `--samples`,
`--seed`, `--max-questions`, and `--measure-costs` configure the session.
Without `--max-questions`, elicitation continues until completion or quitting.
Quitting or exhausting the selected budget without a winner exits with
status two. Module execution also works: `python -m pyfitradeoff.app.cli ...`.

Use `--exclude Notes` to omit a CSV column, `--alternative-column Name` to
choose the label column, and `--values Quality` for an already evaluated
criterion. Repeat `--exclude` and `--values` for additional columns. The CLI
also offers the supplied-value option when asking about each criterion.

## Qt interface

```bash
pyfitradeoff-gui
```

The GUI always opens an empty setup. Use `Open CSV` to load a table (for example,
`examples/decision_problem.csv`), or enter data directly. The launcher takes no
input-file argument.
CSV import lets you choose alternative names, raw criteria, already evaluated
`v(x)` columns and ignored columns. Raw criteria use linear functions between
the worst and best reference levels. `Already v(x)` keeps zero/one anchors
and shows profiles in value units. `Reset to observed ranges` updates raw
criteria only, respecting the selected direction.

Data and criterion directions/reference levels share the first screen. The
second screen asks which complete worst-to-best improvement the decision maker
would choose first, with all other criteria at their worst. Drag the concrete
improvements into order or use `Move up` / `Move down`. The dragged card follows
the pointer while other cards animate into their new positions. `Reset order`
restores the original criterion-column order. This orders swing weights,
not criterion importance independently of the stated ranges.

Each screen blocks continuation until its required inputs are complete and
identifies missing or invalid values inline. Choose original, LR or FR and
start answering questions in raw criterion units. The initial prior comparison
uses the same inline profile table and answer buttons as subsequent questions;
it does not open a popup. Graphs remain visible during elicitation. Before the
initial comparison is answered, no weight region has been established and the
graph explains that it is waiting for this answer.

`Stop session` discards all elicitation answers and returns to setup, retaining
the raw data, reference levels and criterion order. If computation is running,
stopping waits for the current operation and releases the engine on its owner
thread. Starting again creates a fresh session. After completion the same button
reads `Start again`.

The GUI uses 100,000 samples per question, seed 42 and no performance counters;
experiment settings remain available through the engine API and CLI. Blue
identifies current candidates/questions, amber identifies running operations,
and green marks a completed decision. Completion shows the best alternative
prominently and removes the answer controls. A fixed
light palette keeps text and editors readable with a dark operating-system
theme. Content scrolls when space is limited, while answer buttons and setup
navigation remain outside the scrolling content.

The geometry viewer shows only adjacent criterion pairs in the established
weight order, because only these pairs can be used for questions. Use the
arrows, left/right keys, or pair selector to browse the sample points. The pair used
by the current question is colored red in the selector. For adjacent criteria,
the plot shows the current lower and upper ratio bounds, summarizing accepted
answers. These are feasible-model bounds, not FR classifier cutoffs. The new
bound proposed by the current question is red. At completion, no bound remains
red; the lower and upper bounds retain their normal colors. Older answer lines and diagnostic classifier lines are
not shown in the GUI; classifier diagnostics remain available through the API.

The legend has fixed slots for lower bound, upper bound, new bound, other
candidates and target candidate. Missing entries leave their slots empty.
Lines involving hidden variables are not drawn; their effect remains in the
sampled region. Axes stay within nonnegative weight ranges. Rendering is capped
at 5,000 points per class without reducing engine samples. Original FITradeoff
shows its LP supporting vectors rather than a uniform sample.

Completion reports the number of elicitation steps, excluding the initial
comparison used to establish the uniform/modal prior.

Boundary inspection does not train models that the selected method did not
need. A single computation thread owns the engine; Qt's main thread displays
independent snapshots. Answer and setup controls are disabled while computing,
and the previous snapshot remains available for inspection.
