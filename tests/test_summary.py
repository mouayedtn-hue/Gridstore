import pandas as pd
import pytest
from helpers import lossless

from gridstore.optimization import summarize


def test_summary_scales_to_one_year_and_one_megawatt():
    tech = lossless(power_mw=2, duration_h=1)                          # 2 MWh
    simulation = pd.DataFrame({"revenue": [10.0] * 24, "discharge_mw": [1.0] * 24})   # one day
    summary = summarize(simulation, tech)
    assert summary.total_eur == 240.0
    assert summary.eur_per_mw_year == pytest.approx(240 / 2 * 365)
    assert summary.full_cycles_per_year == pytest.approx(24 / 2 * 365)


def test_summary_of_empty_simulation_is_zero():
    summary = summarize(pd.DataFrame({"revenue": [], "discharge_mw": []}), lossless())
    assert summary.total_eur == 0 and summary.eur_per_mw_year == 0
