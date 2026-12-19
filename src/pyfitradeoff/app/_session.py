from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .. import FITradeoff, InconsistentAnswer, OptFITradeoff, Pattern
from ._views import EngineView, engine_view


@dataclass(slots=True)
class SessionResult:
    """A worker result containing only numeric presentation data and error text."""

    view: EngineView | None
    error: str | None = None
    rejected: bool = False


class ComputeSession:
    """Own one engine exclusively on a single persistent computation thread.

    Notes
    -----
    All methods are called by the same executor worker. Engine objects and
    exception tracebacks never cross to Qt; only independent numeric views do.
    """

    def __init__(self) -> None:
        self.engine = None
        self.question = None

    def begin(
        self,
        values: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pattern: Pattern,
        method: str,
        samples: int,
        seed: int,
        measure_costs: bool,
    ) -> SessionResult:
        """Construct an engine and generate its first presentation snapshot.

        Parameters
        ----------
        values : numpy.ndarray
            Marginal values in descending swing-weight order.
        pattern : Pattern
            Prior established by the initial decision-maker comparison.
        method : str
            One of original, LR or FR.
        samples : int
            Retained MCMC samples per question for LR and FR.
        seed : int
            Initial sampler seed for LR and FR.
        measure_costs : bool
            Enable all engine cost metrics together.

        Returns
        -------
        SessionResult
            Independent view or error text. Replaces the previous engine on
            the persistent owner thread; no native solver objects leave it.
        """
        try:
            self.engine = (
                FITradeoff(values, pattern, measure_costs=measure_costs)
                if method == "original"
                else OptFITradeoff(
                    values,
                    pattern,
                    method,
                    n_samples=samples,
                    seed=seed,
                    measure_costs=measure_costs,
                    record_diagnostics=True,
                )
            )
            self.question = None
            return self._advance()
        except Exception as error:  # noqa: BLE001 — Return text rather than transporting native-owner tracebacks.
            return SessionResult(None, f"{type(error).__name__}: {error}")

    def answer(self, prefer_first: bool) -> SessionResult:
        """Apply a pending answer and generate the next numeric view.

        Parameters
        ----------
        prefer_first : bool
            Whether the first hypothetical profile is at least as good.

        Returns
        -------
        SessionResult
            Next question or winner snapshot. An inconsistent answer returns
            the unchanged pending view and rejected=True. Other failures
            return error text without transporting exception tracebacks.
        """
        try:
            self.engine.answer(prefer_first)
            return self._advance()
        except InconsistentAnswer as error:
            return SessionResult(
                engine_view(self.engine, self.question), str(error), rejected=True
            )
        except Exception as error:  # noqa: BLE001 — Return text rather than transporting native-owner tracebacks.
            return SessionResult(None, f"{type(error).__name__}: {error}")

    def _advance(self) -> SessionResult:
        """Generate and snapshot a question without exposing the owned engine."""
        with threadpool_limits(limits=1, user_api="blas"):
            if self.engine.winner is None:
                self.question = self.engine.next_question()
            return SessionResult(engine_view(self.engine, self.question))

    def close(self) -> None:
        """Destroy native solver state on its owning thread before executor exit."""
        self.engine = None
        self.question = None
