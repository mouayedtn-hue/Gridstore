import numpy as np
import pytest
from helpers import lossless

from gridstore.optimization import DayDispatcher, DispatchProblem, ExclusiveDispatchProblem
from gridstore.storage import PRESETS


def test_dispatcher_returns_the_lp_answer_when_it_is_usable():
    tech = PRESETS["Lithium-ion battery"]
    prices = np.random.default_rng(3).normal(60, 40, 24)
    start = tech.soc_start * tech.energy_mwh
    fast = DispatchProblem(tech).solve(prices, start)
    chosen = DayDispatcher(tech).solve(prices, start)
    assert np.allclose(fast.charge_mw, chosen.charge_mw) and np.allclose(fast.discharge_mw, chosen.discharge_mw)


def test_dispatcher_falls_back_to_the_exact_model_when_the_lp_cheats():
    tech = lossless(round_trip_eff=0.5, soc_start=1.0)
    prices = np.full(24, 50.0)
    prices[:3] = -100.0
    plan = DayDispatcher(tech).solve(prices, soc_start_mwh=1.0)
    exact = ExclusiveDispatchProblem(tech).solve(prices, soc_start_mwh=1.0)
    assert not plan.charges_and_discharges_together
    assert (plan.discharge_mw - plan.charge_mw) @ prices == pytest.approx((exact.discharge_mw - exact.charge_mw) @ prices)


def test_dispatcher_exposes_the_storage_for_the_end_of_day_value():
    tech = lossless()
    assert DayDispatcher(tech).tech is tech
