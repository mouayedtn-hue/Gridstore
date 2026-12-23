"""Daily dispatch that forbids charging and discharging in the same hour (mixed-integer program)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, identity, vstack

from ..storage import Storage
from .dispatch import DispatchProblem
from .plan import DispatchPlan


class ExclusiveDispatchProblem(DispatchProblem):
    """Role: solve the daily problem exactly, with a yes/no variable per hour.

    Extra variable m_t (1 = this hour may charge, 0 = this hour may discharge) and the rules
        c_t <= power * m_t      d_t <= power * (1 - m_t)
    keep the two directions apart. Slower than the plain LP, so it is only used when the LP answer is not usable.
    Variables are ordered [charge (n), discharge (n), state of charge (n), mode (n)].
    """

    def __init__(self, tech: Storage, hours: int = 24):
        super().__init__(tech, hours)
        self._exclusive_constraints = self._build_exclusive_constraints()

    def solve(self, prices: np.ndarray, soc_start_mwh: float, soc_end_min_mwh: float = 0.0,
              terminal_value: float | None = None) -> DispatchPlan:
        """Best plan without simultaneous charging and discharging. Raises RuntimeError if the solver fails."""
        if len(prices) != self.hours:
            raise ValueError(f"expected {self.hours} prices, got {len(prices)}")
        n = self.hours
        result = milp(c=np.concatenate([self._cost(prices, terminal_value), np.zeros(n)]),
                      integrality=np.concatenate([np.zeros(3 * n), np.ones(n)]),
                      bounds=self._bounds_with_mode(soc_end_min_mwh),
                      constraints=self._constraints(soc_start_mwh))
        if not result.success or result.x is None:
            raise RuntimeError(f"Storage optimisation failed: {result.message}")
        return DispatchPlan(result.x[:n], result.x[n:2 * n], result.x[2 * n:3 * n])

    def _build_exclusive_constraints(self) -> LinearConstraint:
        n, power = self.hours, self.tech.power_mw
        zeros = csr_matrix((n, n))
        eye = identity(n, format="csr")
        charge_needs_mode = hstack([eye, zeros, zeros, -power * eye])
        discharge_needs_no_mode = hstack([zeros, eye, zeros, power * eye])
        matrix = vstack([charge_needs_mode, discharge_needs_no_mode]).tocsr()
        return LinearConstraint(matrix, np.full(2 * n, -np.inf), np.concatenate([np.zeros(n), np.full(n, power)]))

    def _constraints(self, soc_start_mwh: float) -> list[LinearConstraint]:
        n = self.hours
        balance = hstack([self._balance_matrix, csr_matrix((n, n))]).tocsr()
        rhs = self._balance_rhs(soc_start_mwh)
        constraints = [LinearConstraint(balance, rhs, rhs), self._exclusive_constraints]
        if self._cycle_row is not None:
            row = hstack([self._cycle_row, csr_matrix((1, n))]).tocsr()
            constraints.append(LinearConstraint(row, -np.inf, self._cycle_limit()[0]))
        return constraints

    def _bounds_with_mode(self, soc_end_min_mwh: float) -> Bounds:
        n = self.hours
        bounds = self._bounds_with_end_floor(soc_end_min_mwh)
        return Bounds(np.concatenate([bounds[:, 0], np.zeros(n)]), np.concatenate([bounds[:, 1], np.ones(n)]))
