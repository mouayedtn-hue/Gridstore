import pytest
from helpers import lossless

from gridstore.storage import PRESETS, Storage


def test_energy_is_power_times_duration():
    assert lossless(power_mw=2, duration_h=3).energy_mwh == 6


def test_efficiencies_multiply_to_round_trip_efficiency():
    tech = lossless(round_trip_eff=0.64)
    assert tech.eff_charge * tech.eff_discharge == pytest.approx(0.64)


def test_self_discharge_per_hour_adds_up_to_per_day():
    tech = lossless(self_discharge_per_day=0.1)
    assert (1 - tech.self_discharge_per_h) ** 24 == pytest.approx(0.9)


@pytest.mark.parametrize("bad", [dict(power_mw=0), dict(duration_h=-1), dict(round_trip_eff=1.5),
                                 dict(self_discharge_per_day=1.0), dict(soc_min=0.6, soc_max=0.5),
                                 dict(max_cycles_per_day=0), dict(soc_start=0.9, soc_max=0.8)])
def test_invalid_storage_is_rejected(bad):
    with pytest.raises(ValueError):
        lossless(**bad)


def test_all_presets_are_valid_and_named_by_their_key():
    assert len(PRESETS) == 6
    assert all(isinstance(tech, Storage) and name == tech.name for name, tech in PRESETS.items())
