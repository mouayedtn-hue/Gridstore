"""Direct tests of the small helper methods that the public functions are built from."""
import numpy as np
import pandas as pd
import pytest
from contexts import fake_comparison
from helpers import lossless

from gridstore.optimization import DayDispatcher, DispatchProblem, ExclusiveDispatchProblem
from gridstore.optimization.strategy import _plan_day, _settle_day
from gridstore.providers.disk_cache import DiskCache
from gridstore.providers.http_client import HttpClient, ProviderError
from gridstore.providers.prices import EnergyChartsPriceProvider, _to_local_hourly
from gridstore.providers.weather import WEATHER_POINTS, OpenMeteoWeatherProvider
from gridstore.services.analysis import _eur_per_mw_year
from gridstore.storage import PRESETS, _p
from gridstore.ui.charts import _legend_below
from gridstore.ui.messages import Notice, _verdict

N = 24


# ---------------- DispatchProblem ----------------
def test_balance_matrix_links_charge_discharge_and_charge_level():
    tech = lossless(round_trip_eff=0.81, self_discharge_per_day=0.1)
    matrix = DispatchProblem(tech)._build_balance_matrix().toarray()
    keep = 1 - tech.self_discharge_per_h
    assert matrix.shape == (N, 3 * N)
    assert matrix[3, 3] == pytest.approx(-0.9) and matrix[3, N + 3] == pytest.approx(1 / 0.9)
    assert matrix[3, 2 * N + 3] == 1 and matrix[3, 2 * N + 2] == pytest.approx(-keep) and matrix[0, 2 * N - 1] == 0


def test_bounds_limit_power_and_charge_level():
    tech = PRESETS["Lithium-ion battery"]
    bounds = DispatchProblem(tech)._build_bounds()
    assert bounds.shape == (3 * N, 2)
    assert bounds[0].tolist() == [0, tech.power_mw] and bounds[N].tolist() == [0, tech.power_mw]
    assert bounds[2 * N].tolist() == [tech.soc_min * tech.energy_mwh, tech.energy_mwh]


def test_cycle_limit_row_exists_only_when_a_limit_is_set():
    assert DispatchProblem(lossless())._build_cycle_limit_row() is None
    row = DispatchProblem(lossless(max_cycles_per_day=1.0))._build_cycle_limit_row().toarray()
    assert row.shape == (1, 3 * N) and row[0, N:2 * N].sum() == N and row.sum() == N


def test_cost_charges_buying_rewards_selling_and_adds_wear():
    prices = np.arange(N, dtype=float)
    cost = DispatchProblem(lossless(degradation_eur_per_mwh=2.0))._cost(prices, terminal_value=None)
    assert cost[5] == 5 + 2 and cost[N + 5] == -5 + 2 and not cost[2 * N:].any()


def test_cost_rewards_energy_left_in_the_store_at_the_end():
    cost = DispatchProblem(lossless())._cost(np.zeros(N), terminal_value=30.0)
    assert cost[-1] == -30.0 and not cost[2 * N:-1].any()


def test_balance_rhs_only_carries_the_starting_charge_into_the_first_hour():
    tech = lossless(self_discharge_per_day=0.1)
    rhs = DispatchProblem(tech)._balance_rhs(soc_start_mwh=0.8)
    assert rhs[0] == pytest.approx((1 - tech.self_discharge_per_h) * 0.8) and not rhs[1:].any()


def test_cycle_limit_is_cycles_times_capacity_or_none():
    assert DispatchProblem(lossless())._cycle_limit() is None
    assert DispatchProblem(lossless(duration_h=2, max_cycles_per_day=1.5))._cycle_limit() == [3.0]


def test_end_floor_raises_the_last_lower_bound_but_never_above_capacity():
    problem = DispatchProblem(lossless(duration_h=2))
    assert problem._bounds_with_end_floor(1.5)[-1, 0] == 1.5
    assert problem._bounds_with_end_floor(99.0)[-1, 0] == 2.0
    assert problem._bounds[-1, 0] == 0.0                              # the stored bounds are not changed


def test_idle_plan_keeps_the_charge_and_does_nothing():
    plan = DispatchProblem(lossless())._idle_plan(0.4)
    assert not plan.charge_mw.any() and not plan.discharge_mw.any() and (plan.soc_mwh == 0.4).all()


def test_an_impossible_start_makes_the_plain_lp_return_the_idle_plan():
    plan = DispatchProblem(lossless()).solve(np.zeros(N), soc_start_mwh=5.0)
    assert not plan.charge_mw.any() and (plan.soc_mwh == 5.0).all()


# ---------------- ExclusiveDispatchProblem ----------------
def test_exclusive_constraints_tie_each_hour_to_one_direction():
    constraint = ExclusiveDispatchProblem(lossless(power_mw=2))._build_exclusive_constraints()
    assert constraint.A.shape == (2 * N, 4 * N)
    assert constraint.A[0, 0] == 1 and constraint.A[0, 3 * N] == -2
    assert constraint.A[N, N] == 1 and constraint.A[N, 3 * N] == 2
    assert constraint.ub.tolist() == [0.0] * N + [2.0] * N


def test_exclusive_problem_collects_balance_and_mode_rules_and_the_optional_cycle_limit():
    assert len(ExclusiveDispatchProblem(lossless())._constraints(0.0)) == 2
    limited = ExclusiveDispatchProblem(lossless(max_cycles_per_day=1.0))._constraints(0.0)
    assert len(limited) == 3 and limited[2].A.shape == (1, 4 * N)


def test_exclusive_bounds_add_a_yes_no_variable_per_hour():
    bounds = ExclusiveDispatchProblem(lossless())._bounds_with_mode(0.0)
    assert len(bounds.lb) == 4 * N and bounds.lb[3 * N:].tolist() == [0.0] * N and bounds.ub[3 * N:].tolist() == [1.0] * N


# ---------------- strategy ----------------
def test_plan_day_with_the_value_rule_keeps_energy_when_leftovers_are_worth_more_than_selling():
    dispatcher = DayDispatcher(lossless(duration_h=2, soc_start=0.5))
    rising = np.linspace(10, 100, N)                                  # the average price is far above today's early prices
    plan = _plan_day(dispatcher, rising, soc=0.0, soc_target=0.0, end_rule="value")
    assert plan.soc_mwh[-1] >= 0.0 and len(plan.charge_mw) == N


def test_plan_day_with_the_strict_rule_returns_to_the_lower_of_target_and_start():
    dispatcher = DayDispatcher(lossless(duration_h=2))
    flat = np.full(N, 50.0)
    assert _plan_day(dispatcher, flat, soc=1.0, soc_target=1.5, end_rule="strict").soc_mwh[-1] >= 1.0 - 1e-6
    assert _plan_day(dispatcher, flat, soc=2.0, soc_target=1.5, end_rule="strict").soc_mwh[-1] >= 1.5 - 1e-6


def test_settle_day_pays_the_plan_at_real_prices_minus_wear():
    tech = lossless(degradation_eur_per_mwh=1.0)
    plan = DispatchProblem(tech)._idle_plan(0.0)
    charge, discharge = np.zeros(N), np.zeros(N)
    charge[0], discharge[1] = 1.0, 1.0
    plan = type(plan)(charge, discharge, np.zeros(N))
    real = np.r_[10.0, 100.0, np.full(N - 2, 50.0)]
    rows = _settle_day(real, real, plan, tech)
    assert rows.shape == (N, 6) and rows[0, 5] == -11.0 and rows[1, 5] == 99.0 and rows[2:, 5].sum() == 0


# ---------------- providers ----------------
class Response:
    def __init__(self, headers=None, payload=None, invalid=False):
        self.headers, self._payload, self._invalid = headers or {}, payload, invalid

    def json(self):
        if self._invalid:
            raise ValueError("no json")
        return self._payload


def test_backoff_doubles_with_every_attempt():
    assert [HttpClient._backoff_s(attempt) for attempt in (1, 2, 3)] == [2.0, 4.0, 8.0]


def test_retry_after_follows_the_server_but_never_waits_more_than_90_seconds():
    assert HttpClient._retry_after_s(Response({"Retry-After": "12"}), default=5.0) == 12.0
    assert HttpClient._retry_after_s(Response({"Retry-After": "500"}), default=5.0) == 90.0
    assert HttpClient._retry_after_s(Response(), default=5.0) == 5.0
    assert HttpClient._retry_after_s(Response({"Retry-After": "soon"}), default=5.0) == 5.0


def test_decode_returns_json_or_a_readable_error():
    assert HttpClient._decode(Response(payload={"a": 1})) == {"a": 1}
    with pytest.raises(ProviderError, match="not valid JSON"):
        HttpClient._decode(Response(invalid=True))


def test_cache_entry_is_fresh_only_if_the_file_exists_and_is_young(tmp_path):
    now = [1_000_000.0]
    cache = DiskCache(tmp_path, clock=lambda: now[0])
    path = tmp_path / "x.csv"
    assert cache._is_fresh(path, max_age_s=3600) is False
    path.write_text("a")
    import os
    os.utime(path, (now[0] - 100, now[0] - 100))
    assert cache._is_fresh(path, max_age_s=3600) is True
    assert cache._is_fresh(path, max_age_s=50) is False


def test_local_hourly_conversion_uses_berlin_time_without_a_zone_marker():
    index = pd.to_datetime(["2024-07-01T00:00Z", "2024-07-01T00:30Z"])
    result = _to_local_hourly(index, [10.0, 20.0])
    assert result.index[0] == pd.Timestamp("2024-07-01 02:00") and result.iloc[0] == 15.0 and result.index.tz is None


class OneAnswer:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def get_json(self, url, params):
        self.calls.append(params)
        return self.payload


def test_price_chunk_downloads_parses_and_caches_one_period(tmp_path):
    payload = {"data": [{"timestamp": "2026-01-01T00:00:00+01:00", "values": {"price": 10.0}}]}
    client = OneAnswer(payload)
    provider = EnergyChartsPriceProvider(client, DiskCache(tmp_path), pause=lambda seconds: None)
    first, last = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")
    table = provider._fetch_chunk(first, last, "DE-LU")
    provider._fetch_chunk(first, last, "DE-LU")
    expected_request = {"bzn": "DE-LU", "start": "2026-01-01", "end": "2026-01-02"}
    assert list(table.columns) == ["price"] and client.calls == [expected_request]


def test_weather_request_parameters_cover_all_points_and_start_one_day_early():
    provider = OpenMeteoWeatherProvider(OneAnswer(None), DiskCache("unused"), pause=lambda seconds: None)
    params = provider._request_params(pd.Timestamp("2026-03-10"), pd.Timestamp("2026-03-12"))
    assert params["start_date"] == "2026-03-09" and params["end_date"] == "2026-03-12" and params["timezone"] == "UTC"
    assert len(params["latitude"].split(",")) == len(WEATHER_POINTS)


def test_weather_chunk_downloads_parses_and_caches_one_period(tmp_path):
    times = ["2026-01-01T00:00", "2026-01-01T01:00"]
    location = {"hourly": {"time": times, "temperature_2m": [1, 1], "wind_speed_100m": [5, 5],
                           "shortwave_radiation": [0, 0]}}
    client = OneAnswer([location] * len(WEATHER_POINTS))
    provider = OpenMeteoWeatherProvider(client, DiskCache(tmp_path), pause=lambda seconds: None)
    first, last = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")
    table = provider._fetch_chunk(first, last)
    provider._fetch_chunk(first, last)
    assert "wx_wind" in table.columns and len(client.calls) == 1


# ---------------- services, storage, ui helpers ----------------
def test_eur_per_mw_year_takes_the_revenue_summary_of_one_simulation():
    tech = lossless(power_mw=2.0)
    simulation = pd.DataFrame({"revenue": [1.0] * 48, "discharge_mw": [0.0] * 48})
    seen = []

    def simulate(actual, plan, storage, end_rule):
        seen.append(end_rule)
        return simulation

    prices = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=48, freq="h"))
    assert _eur_per_mw_year(simulate, prices, prices, tech, "strict") == pytest.approx(48 / 2.0 * 365 / 2)
    assert seen == ["strict"]


def test_preset_builder_creates_a_one_megawatt_storage_with_the_given_values():
    storage = _p("Test", 4, 0.8, 0.01, 2.5, "A test plant", soc_min=0.1)
    assert (storage.name, storage.power_mw, storage.duration_h, storage.soc_min) == ("Test", 1.0, 4, 0.1)
    assert storage.description == "A test plant"


def test_legend_sits_below_the_chart():
    assert _legend_below() == {"orientation": "h", "y": -0.2} and _legend_below(0.5)["y"] == -0.5


def test_verdict_is_a_single_notice_for_the_selected_model():
    notice = _verdict(fake_comparison(), "hgb_resid")
    assert isinstance(notice, Notice) and notice.level == "success"
