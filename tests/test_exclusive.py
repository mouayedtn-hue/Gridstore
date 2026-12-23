import numpy as np
import pytest
from helpers import lossless

from gridstore.optimization import DispatchProblem, ExclusiveDispatchProblem
from gridstore.storage import PRESETS


def negative_price_day():
    prices = np.full(24, 50.0)
    prices[:3] = -100.0
    return prices


def test_exclusive_plan_never_charges_and_discharges_together():
    tech = lossless(round_trip_eff=0.5, soc_start=1.0)
    plan = ExclusiveDispatchProblem(tech).solve(negative_price_day(), soc_start_mwh=1.0)
    assert not plan.charges_and_discharges_together


def test_plain_lp_wastes_energy_at_negative_prices_but_the_exclusive_model_does_not():
    tech = lossless(round_trip_eff=0.5, soc_start=1.0)
    prices = negative_price_day()
    lp = DispatchProblem(tech).solve(prices, soc_start_mwh=1.0)
    exact = ExclusiveDispatchProblem(tech).solve(prices, soc_start_mwh=1.0)
    assert lp.charges_and_discharges_together

    def revenue(plan):
        return (plan.discharge_mw - plan.charge_mw) @ prices

    assert revenue(exact) < revenue(lp)                                        # the LP's extra money was not real


def test_exclusive_model_finds_the_normal_arbitrage_profit():
    prices = np.array([10, 100] + [50] * 22, float)
    plan = ExclusiveDispatchProblem(lossless()).solve(prices, soc_start_mwh=0.0)
    assert (plan.discharge_mw - plan.charge_mw) @ prices == pytest.approx(90.0, abs=1e-3)


def test_exclusive_model_respects_limits_cycle_cap_and_end_floor():
    tech = PRESETS["Lithium-ion battery"]
    cycle_limited = lossless(duration_h=2, max_cycles_per_day=1.0)
    plan = ExclusiveDispatchProblem(cycle_limited).solve(np.tile([0.0, 100.0], 12), soc_start_mwh=0.0)
    assert plan.discharge_mw.sum() <= 1.0 * cycle_limited.energy_mwh + 1e-6
    floor = ExclusiveDispatchProblem(tech).solve(np.random.default_rng(1).normal(60, 40, 24), 1.0, soc_end_min_mwh=1.0)
    assert floor.soc_mwh[-1] >= 1.0 - 1e-6
    assert floor.soc_mwh.min() >= tech.soc_min * tech.energy_mwh - 1e-7 and floor.charge_mw.max() <= tech.power_mw + 1e-7


def test_exclusive_model_rewards_leftover_energy_with_the_terminal_value():
    tech = lossless(duration_h=2)
    prices = np.full(24, 50.0)
    kept = ExclusiveDispatchProblem(tech).solve(prices, soc_start_mwh=2.0, terminal_value=100.0)
    assert kept.soc_mwh[-1] == pytest.approx(tech.energy_mwh, abs=1e-6)


def test_exclusive_model_rejects_a_wrong_number_of_prices():
    with pytest.raises(ValueError):
        ExclusiveDispatchProblem(lossless()).solve(np.zeros(10), soc_start_mwh=0.0)


def test_exclusive_model_raises_when_the_problem_is_infeasible():
    tech = lossless(duration_h=1, soc_start=0.0)
    with pytest.raises(RuntimeError, match="optimisation failed"):
        ExclusiveDispatchProblem(tech).solve(np.zeros(24), soc_start_mwh=5.0, soc_end_min_mwh=0.0)
