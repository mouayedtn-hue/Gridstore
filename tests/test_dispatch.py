import numpy as np
import pytest
from helpers import lossless

from gridstore.optimization import DispatchProblem
from gridstore.storage import PRESETS


def test_simple_arbitrage_profit():
    # 1 MWh battery without losses: buy 1 MWh at 10, sell at 100 -> profit 90
    prices = np.array([10, 100] + [50] * 22, float)
    plan = DispatchProblem(lossless()).solve(prices, soc_start_mwh=0.0)
    assert (plan.discharge_mw - plan.charge_mw) @ prices == pytest.approx(90.0, abs=1e-6)


def test_losses_make_flat_prices_unprofitable():
    prices = np.full(24, 50.0)
    plan = DispatchProblem(lossless(round_trip_eff=0.8)).solve(prices, soc_start_mwh=0.5, soc_end_min_mwh=0.5)
    assert (plan.discharge_mw - plan.charge_mw) @ prices <= 1e-6


def test_power_and_charge_level_stay_within_bounds():
    tech = PRESETS["Lithium-ion battery"]
    prices = np.random.default_rng(1).normal(60, 40, 24)
    start = tech.soc_start * tech.energy_mwh
    plan = DispatchProblem(tech).solve(prices, start, soc_end_min_mwh=start)
    assert plan.charge_mw.max() <= tech.power_mw + 1e-7 and plan.discharge_mw.max() <= tech.power_mw + 1e-7
    assert plan.soc_mwh.min() >= tech.soc_min * tech.energy_mwh - 1e-7
    assert plan.soc_mwh.max() <= tech.energy_mwh + 1e-7


def test_cycle_limit_is_respected():
    tech = lossless(duration_h=2, max_cycles_per_day=1.0)
    plan = DispatchProblem(tech).solve(np.tile([0.0, 100.0], 12), soc_start_mwh=0.0)
    assert plan.discharge_mw.sum() <= 1.0 * tech.energy_mwh + 1e-6


def test_terminal_value_controls_ending_charge():
    tech = lossless(duration_h=2)
    problem, prices = DispatchProblem(tech), np.full(24, 50.0)
    valuable = problem.solve(prices, soc_start_mwh=2.0, terminal_value=100.0)
    worthless = problem.solve(prices, soc_start_mwh=2.0, terminal_value=0.0)
    assert valuable.soc_mwh[-1] == pytest.approx(tech.energy_mwh, abs=1e-6)
    assert worthless.soc_mwh[-1] <= 2.0


def test_end_floor_forces_a_full_store_at_midnight():
    tech = lossless(duration_h=2)
    plan = DispatchProblem(tech).solve(np.full(24, 50.0), soc_start_mwh=0.0, soc_end_min_mwh=1.5)
    assert plan.soc_mwh[-1] >= 1.5 - 1e-6


def test_wrong_number_of_prices_is_rejected():
    with pytest.raises(ValueError):
        DispatchProblem(lossless()).solve(np.zeros(10), soc_start_mwh=0.0)


def test_problem_can_be_reused_for_many_days():
    problem = DispatchProblem(lossless())
    cheap_first = np.array([10, 100] + [50] * 22, float)
    first = problem.solve(cheap_first, 0.0)
    second = problem.solve(cheap_first, 0.0)
    assert np.allclose(first.charge_mw, second.charge_mw)


def test_infeasible_problem_returns_idle_plan():
    # the store must end above its maximum charge level -> no solution -> do nothing
    tech = lossless(duration_h=1)
    problem = DispatchProblem(tech)
    problem._bounds[-1] = [2.0, 1.0]            # lower bound above upper bound: impossible
    plan = problem.solve(np.full(24, 50.0), soc_start_mwh=0.5)
    assert plan.charge_mw.sum() == 0 and plan.discharge_mw.sum() == 0 and (plan.soc_mwh == 0.5).all()
