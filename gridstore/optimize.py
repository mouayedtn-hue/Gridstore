"""Storage dispatch as a mixed-integer linear program (MILP), solved day by day.

The binary operating-mode variable prevents a store from charging and discharging
at the same time. This matters especially during negative-price intervals, where
a continuous LP relaxation can otherwise create artificial revenue by wasting energy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, diags, hstack, identity, vstack

from .storage import Storage

END_RULES = ("value", "strict")


def solve_day(
    prices: np.ndarray,
    tech: Storage,
    soc0: float,
    soc_floor: float = 0.0,
    terminal_value: float | None = None,
):
    """Return charge MW, discharge MW and end-of-hour state of charge (MWh)."""
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    if n == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    if not np.isfinite(prices).all():
        raise ValueError("prices must contain only finite values")

    sd = tech.self_discharge_per_h
    E = tech.energy_mwh
    P = tech.power_mw

    # Variable order: charge[n], discharge[n], SOC[n], charge_mode_binary[n].
    cost = np.concatenate([
        prices + tech.degradation_eur_per_mwh,
        -prices + tech.degradation_eur_per_mwh,
        np.zeros(n),
        np.zeros(n),
    ])
    if terminal_value is not None:
        cost[3 * n - 1] -= terminal_value

    S = identity(n, format="csr") - (1 - sd) * diags(
        [np.ones(n - 1)], [-1], shape=(n, n), format="csr"
    )
    zeros = csr_matrix((n, n))
    A_eq = hstack([
        -tech.eff_charge * identity(n, format="csr"),
        identity(n, format="csr") / tech.eff_discharge,
        S,
        zeros,
    ], format="csr")
    b_eq = np.zeros(n)
    b_eq[0] = (1 - sd) * soc0

    # Charge <= P * mode; discharge <= P * (1 - mode).
    # mode=1 permits charging; mode=0 permits discharging.
    A_charge_mode = hstack([
        identity(n, format="csr"), zeros, zeros,
        -P * identity(n, format="csr"),
    ], format="csr")
    A_discharge_mode = hstack([
        zeros, identity(n, format="csr"), zeros,
        P * identity(n, format="csr"),
    ], format="csr")
    A_ub_parts = [A_charge_mode, A_discharge_mode]
    b_ub_parts = [np.zeros(n), np.full(n, P)]

    if tech.max_cycles_per_day is not None:
        A_cycles = csr_matrix(np.concatenate([
            np.zeros(n), np.ones(n), np.zeros(2 * n)
        ])[None, :])
        A_ub_parts.append(A_cycles)
        b_ub_parts.append(np.array([tech.max_cycles_per_day * E]))

    A_ub = vstack(A_ub_parts, format="csr")
    b_ub = np.concatenate(b_ub_parts)
    A = vstack([A_eq, A_ub], format="csr")
    lower = np.concatenate([b_eq, np.full(A_ub.shape[0], -np.inf)])
    upper = np.concatenate([b_eq, b_ub])

    lo = np.concatenate([
        np.zeros(2 * n),
        np.full(n, tech.soc_min * E),
        np.zeros(n),
    ])
    hi = np.concatenate([
        np.full(2 * n, P),
        np.full(n, tech.soc_max * E),
        np.ones(n),
    ])
    lo[3 * n - 1] = max(lo[3 * n - 1], min(soc_floor, tech.soc_max * E))

    integrality = np.concatenate([np.zeros(3 * n, dtype=int), np.ones(n, dtype=int)])
    result = milp(
        c=cost,
        integrality=integrality,
        bounds=Bounds(lo, hi),
        constraints=LinearConstraint(A, lower, upper),
        options={"presolve": True},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"Storage optimisation failed: {result.message}")

    return result.x[:n], result.x[n:2 * n], result.x[2 * n:3 * n]


def run_strategy(
    actual: pd.Series,
    forecast: pd.Series,
    tech: Storage,
    end_rule: str = "value",
) -> pd.DataFrame:
    """Plan each day on forecast prices, settle on actual prices, carry SOC forward."""
    if end_rule not in END_RULES:
        raise ValueError(f"end_rule must be one of {END_RULES}")
    if not actual.index.is_monotonic_increasing or actual.index.has_duplicates:
        raise ValueError("actual prices must have a sorted, unique DatetimeIndex")

    soc = tech.soc_start * tech.energy_mwh
    fc = forecast.reindex(actual.index)
    cols = ["price", "forecast", "charge_mw", "discharge_mw", "soc_mwh", "revenue"]
    parts = []
    for _, day in actual.groupby(actual.index.normalize()):
        f = fc.loc[day.index]
        if len(day) != 24 or f.isna().any() or day.isna().any():
            continue
        if end_rule == "value":
            c, d, state = solve_day(
                f.values, tech, soc, 0.0,
                terminal_value=float(f.mean()) * tech.eff_discharge,
            )
        else:
            c, d, state = solve_day(f.values, tech, soc, soc)
        revenue = day.values * (d - c) - tech.degradation_eur_per_mwh * (c + d)
        parts.append(pd.DataFrame({
            "price": day.values,
            "forecast": f.values,
            "charge_mw": c,
            "discharge_mw": d,
            "soc_mwh": state,
            "revenue": revenue,
        }, index=day.index))
        soc = state[-1]
    return pd.concat(parts) if parts else pd.DataFrame(columns=cols)


def summarize(sim: pd.DataFrame, tech: Storage) -> dict:
    days = max(len(sim) / 24, 1e-9)
    total = float(sim["revenue"].sum())
    return {
        "total_eur": total,
        "eur_per_mw_year": total / tech.power_mw * 365 / days,
        "full_cycles_per_year": float(
            sim["discharge_mw"].sum() / tech.energy_mwh * 365 / days
        ),
    }
