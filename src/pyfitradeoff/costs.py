from dataclasses import dataclass, field


@dataclass(slots=True)
class CostRecord:
    """Computational costs for initialization or one question attempt.

    Attributes
    ----------
    elapsed_seconds : float
        Wall-clock seconds spent inside the measured operation.
    cpu_seconds : float
        Process CPU seconds, including work on native worker threads.
    questions : int
        Number of completed elicitation questions.
    lp_solves : int
        Explicit LP solver calls, including ratio extrema and sampling centers.
        Internal optimization performed by dependencies is not counted.
    sampling_draws : int
        Requested MCMC draws, including those discarded by thinning.
    classifier_fits : int
        Fitted logistic regression or closed-form full-recall classifiers.
    """

    elapsed_seconds: float = 0.0
    cpu_seconds: float = 0.0
    questions: int = 0
    lp_solves: int = 0
    sampling_draws: int = 0
    classifier_fits: int = 0


@dataclass(slots=True)
class SolverCosts:
    """Cumulative measurements for a solver instance.

    Attributes
    ----------
    initialization : CostRecord
        Costs of constructing the solver and evaluating initial candidates.
    questions : list[CostRecord]
        One record per generated question, including failed generation attempts.
        Answer costs are added to the same record, excluding caller wait time.
        Operation counts include attempted calls when an operation raises.
        Records are updated before an exception leaves either engine operation.
    """

    initialization: CostRecord = field(default_factory=CostRecord)
    questions: list[CostRecord] = field(default_factory=list)

    @property
    def total(self) -> CostRecord:
        """Return a snapshot summing initialization and question costs.

        Returns
        -------
        CostRecord
            Totals across the lifetime of this solver, excluding idle time
            between API calls. CPU time is process-wide and may include other
            concurrent work in the same process.
        """
        total = CostRecord(
            elapsed_seconds=self.initialization.elapsed_seconds,
            cpu_seconds=self.initialization.cpu_seconds,
            questions=self.initialization.questions,
            lp_solves=self.initialization.lp_solves,
            sampling_draws=self.initialization.sampling_draws,
            classifier_fits=self.initialization.classifier_fits,
        )
        for question in self.questions:
            total.elapsed_seconds += question.elapsed_seconds
            total.cpu_seconds += question.cpu_seconds
            total.questions += question.questions
            total.lp_solves += question.lp_solves
            total.sampling_draws += question.sampling_draws
            total.classifier_fits += question.classifier_fits
        return total
