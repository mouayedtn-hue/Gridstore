import numpy as np

from gridstore.optimization import DispatchPlan


def plan(charge, discharge):
    return DispatchPlan(np.array(charge, float), np.array(discharge, float), np.zeros(len(charge)))


def test_plan_with_charging_and_discharging_in_the_same_hour_is_detected():
    assert plan([1.0, 0.0], [1.0, 0.0]).charges_and_discharges_together


def test_plan_that_alternates_between_the_directions_is_fine():
    assert not plan([1.0, 0.0], [0.0, 1.0]).charges_and_discharges_together


def test_numerical_noise_is_not_mistaken_for_simultaneous_operation():
    assert not plan([1.0, 1e-12], [1e-12, 1.0]).charges_and_discharges_together
