"""Storage dispatch for ONE day as a linear program (LP).

Choose hourly charge c_t, discharge d_t (MW) and state of charge s_t (MWh) to maximise
    sum( price_t * (d_t - c_t) ) - wear cost (+ value of leftover energy)   subject to
    s_t = (1 - self_discharge) * s_{t-1} + eff_c * c_t - d_t / eff_d
    0 <= c_t, d_t <= power,   soc_min*E <= s_t <= soc_max*E,
    optional: sum(d_t) <= max_cycles_per_day * E.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, hstack, identity

from ..storage import Storage
from .plan import DispatchPlan


class DispatchProblem:
    """Role: solve the daily LP for one storage.

    The LP does not forbid charging and discharging in the same hour. That is harmless in normal hours, but at
    negative prices it can pay to waste energy this way. `DayDispatcher` therefore checks the answer.

    The matrices only depend on the storage, so they are built once in __init__ and re-used
    for every day. This is what makes a simulation of hundreds of days fast.
    Variables are ordered [charge (n), discharge (n), state of charge (n)].
    """

    def __init__(self, tech: Storage, hours: int = 24):
        self.tech = tech
        self.hours = hours
        self._balance_matrix = self._build_balance_matrix()
        self._bounds = self._build_bounds()
        self._cycle_row = self._build_cycle_limit_row()

    def solve(self, prices: np.ndarray, soc_start_mwh: float, soc_end_min_mwh: float = 0.0,
              terminal_value: float | None = None) -> DispatchPlan:
        """Best plan for `prices` (one per hour). If the LP has no solution the storage stays idle."""
        if len(prices) != self.hours:
            raise ValueError(f"expected {self.hours} prices, got {len(prices)}")
        result = linprog(self._cost(prices, terminal_value), A_ub=self._cycle_row, b_ub=self._cycle_limit(),
                         A_eq=self._balance_matrix, b_eq=self._balance_rhs(soc_start_mwh),
                         bounds=self._bounds_with_end_floor(soc_end_min_mwh), method="highs")
        if result.status != 0:
            return self._idle_plan(soc_start_mwh)
        n = self.hours
        return DispatchPlan(result.x[:n], result.x[n:2 * n], result.x[2 * n:])

    # ---- fixed parts, built once ----
    def _build_balance_matrix(self) -> csr_matrix:
        n, tech = self.hours, self.tech
        keep = 1 - tech.self_discharge_per_h
        soc_part = identity(n) - keep * diags([np.ones(n - 1)], [-1], shape=(n, n))
        return hstack([-tech.eff_charge * identity(n), identity(n) / tech.eff_discharge, soc_part]).tocsr()

    def _build_bounds(self) -> np.ndarray:
        n, tech = self.hours, self.tech
        lower = np.concatenate([np.zeros(2 * n), np.full(n, tech.soc_min * tech.energy_mwh)])
        upper = np.concatenate([np.full(2 * n, tech.power_mw), np.full(n, tech.soc_max * tech.energy_mwh)])
        return np.column_stack([lower, upper])

    def _build_cycle_limit_row(self) -> csr_matrix | None:
        if not self.tech.max_cycles_per_day:
            return None
        n = self.hours
        return csr_matrix(np.concatenate([np.zeros(n), np.ones(n), np.zeros(n)])[None, :])

    # ---- parts that change from day to day ----
    def _cost(self, prices: np.ndarray, terminal_value: float | None) -> np.ndarray:
        wear = self.tech.degradation_eur_per_mwh
        cost = np.concatenate([prices + wear, -prices + wear, np.zeros(self.hours)])
        if terminal_value is not None:
            cost[-1] -= terminal_value                  # reward energy left in the store at the end of the day
        return cost

    def _balance_rhs(self, soc_start_mwh: float) -> np.ndarray:
        rhs = np.zeros(self.hours)
        rhs[0] = (1 - self.tech.self_discharge_per_h) * soc_start_mwh
        return rhs

    def _cycle_limit(self) -> list[float] | None:
        if self._cycle_row is None:
            return None
        return [self.tech.max_cycles_per_day * self.tech.energy_mwh]

    def _bounds_with_end_floor(self, soc_end_min_mwh: float) -> np.ndarray:
        bounds = self._bounds.copy()
        highest_possible = self.tech.soc_max * self.tech.energy_mwh
        bounds[-1, 0] = max(bounds[-1, 0], min(soc_end_min_mwh, highest_possible))
        return bounds

    def _idle_plan(self, soc_mwh: float) -> DispatchPlan:
        zeros = np.zeros(self.hours)
        return DispatchPlan(zeros, zeros.copy(), np.full(self.hours, soc_mwh))
