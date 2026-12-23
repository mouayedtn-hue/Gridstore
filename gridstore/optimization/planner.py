"""Choose the right solver for a day: the fast LP first, the exact mixed-integer model only when needed."""
from __future__ import annotations

import numpy as np

from ..storage import Storage
from .dispatch import DispatchProblem
from .exclusive import ExclusiveDispatchProblem
from .plan import DispatchPlan


class DayDispatcher:
    """Role: return a usable plan for one day.

    Solves the LP. If that plan charges and discharges in the same hour (this can pay at negative prices),
    the day is solved again with `ExclusiveDispatchProblem`. Both solvers are built once and re-used.
    """

    def __init__(self, tech: Storage, hours: int = 24):
        self.tech = tech
        self._fast = DispatchProblem(tech, hours)
        self._exact = ExclusiveDispatchProblem(tech, hours)

    def solve(self, prices: np.ndarray, soc_start_mwh: float, soc_end_min_mwh: float = 0.0,
              terminal_value: float | None = None) -> DispatchPlan:
        """Best plan for `prices` (one per hour) that a real store could carry out."""
        plan = self._fast.solve(prices, soc_start_mwh, soc_end_min_mwh, terminal_value)
        if plan.charges_and_discharges_together:
            return self._exact.solve(prices, soc_start_mwh, soc_end_min_mwh, terminal_value)
        return plan
