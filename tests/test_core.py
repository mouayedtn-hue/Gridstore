import numpy as np, pandas as pd, pytest
from gridstore.storage import Storage, PRESETS
from gridstore.optimize import solve_day, run_strategy
from gridstore.forecast import build_features
from gridstore.data import synthetic_market


def lossless(**kw):
    base = dict(name="t", power_mw=1, duration_h=1, round_trip_eff=1.0, self_discharge_per_day=0.0,
                degradation_eur_per_mwh=0.0, soc_start=0.0)
    return Storage(**{**base, **kw})


def test_simple_arbitrage_profit():
    # 1 MWh battery, free of losses: buy 1 MWh at 10, sell at 100 -> 90
    tech = lossless()
    p = np.array([10, 100] + [50] * 22, float)
    c, d, s = solve_day(p, tech, 0.0, 0.0)
    assert (d - c) @ p == pytest.approx(90.0, abs=1e-6)


def test_losses_make_flat_prices_unprofitable():
    tech = lossless(round_trip_eff=0.8, soc_start=0.5)
    c, d, s = solve_day(np.full(24, 50.0), tech, 0.5, 0.5)
    assert (d - c) @ np.full(24, 50.0) <= 1e-6


def test_soc_and_power_bounds():
    tech = PRESETS["Lithium-ion battery"]
    p = np.random.default_rng(1).normal(60, 40, 24)
    c, d, s = solve_day(p, tech, tech.soc_start * tech.energy_mwh, tech.soc_start * tech.energy_mwh)
    assert c.max() <= tech.power_mw + 1e-7 and d.max() <= tech.power_mw + 1e-7
    assert s.min() >= tech.soc_min * tech.energy_mwh - 1e-7 and s.max() <= tech.energy_mwh + 1e-7


def test_perfect_foresight_beats_naive():
    df = synthetic_market(days=60, seed=3)
    tech = PRESETS["Lithium-ion battery"]
    perfect = run_strategy(df["price"], df["price"], tech)["revenue"].sum()
    naive = run_strategy(df["price"], df["price"].shift(24), tech)["revenue"].sum()
    assert perfect >= naive - 1e-6 and perfect > 0


def test_no_leakage_in_features():
    df = synthetic_market(days=30, seed=1)
    t = 400
    f1 = build_features(df).iloc[t]
    df2 = df.copy()
    df2.iloc[t - 23:, df2.columns.get_loc("price")] = 999.0   # change prices from t-23 on
    f2 = build_features(df2).iloc[t]
    pd.testing.assert_series_equal(f1, f2)


def test_invalid_storage_rejected():
    with pytest.raises(ValueError):
        Storage("x", 1, 2, 1.5, 0, 0)


# ---------------- v0.2 tests ----------------
import io
from gridstore.optimize import END_RULES
from gridstore.forecast import walk_forward, metrics
from gridstore.data import load_prices_csv, data_report
from gridstore import providers as pv


def test_cycle_limit_respected():
    tech = lossless(duration_h=2, max_cycles_per_day=1.0, soc_start=0.0)
    p = np.tile([0.0, 100.0], 12)
    c, d, s = solve_day(p, tech, 0.0, 0.0)
    assert d.sum() <= 1.0 * tech.energy_mwh + 1e-6


def test_terminal_value_controls_ending_charge():
    tech = lossless(duration_h=2, soc_start=0.5)
    p = np.full(24, 50.0)
    _, _, s_hi = solve_day(p, tech, 1.0, 0.0, terminal_value=100.0)
    _, _, s_lo = solve_day(p, tech, 1.0, 0.0, terminal_value=0.0)
    assert s_hi[-1] == pytest.approx(tech.energy_mwh, abs=1e-6) and s_lo[-1] <= 1.0


def test_end_rules_run_and_invalid_rejected():
    df = synthetic_market(days=20, seed=2)
    tech = PRESETS["Lithium-ion battery"]
    for rule in END_RULES:
        assert len(run_strategy(df["price"], df["price"], tech, end_rule=rule)) > 0
    with pytest.raises(ValueError):
        run_strategy(df["price"], df["price"], tech, end_rule="nonsense")


def test_walk_forward_models_and_metrics():
    df = synthetic_market(days=200, seed=4)
    fc = walk_forward(df, min_train_days=100, retrain_days=30)
    assert {"naive_weekday", "hgb", "hgb_resid"} <= set(fc.columns) and fc["hgb_resid"].notna().any()
    m = metrics(df["price"], fc)
    assert (m["MAE (€/MWh)"] > 0).all()


def test_walk_forward_survives_gaps():
    df = synthetic_market(days=150, seed=5).drop(index=pd.date_range("2023-03-01 02:00", periods=5, freq="h"))
    assert walk_forward(df, min_train_days=90)["naive_weekday"].notna().any()


def test_smard_style_csv_loader():
    idx = pd.date_range("2024-01-01", periods=48, freq="h")
    lines = ["Datum von;Datum bis;Deutschland/Luxemburg [€/MWh] Originalauflösungen;DE/LU Nachbarn [€/MWh]"]
    for i, t in enumerate(idx):
        lines.append(f"{t:%d.%m.%Y %H:%M};{t + pd.Timedelta(hours=1):%d.%m.%Y %H:%M};{50 + i},5;{10 + i},0")
    df = load_prices_csv(io.BytesIO("\n".join(lines).encode("utf-8")))
    assert len(df) == 48 and df["price"].iloc[0] == pytest.approx(50.5) and df.index[0] == idx[0]
    assert data_report(df)["missing_hours"] == 0


def test_parse_energy_charts_price():
    payload = {"data": [{"timestamp": "2026-01-01T00:00:00+01:00", "values": {"price": 10.0}},
                        {"timestamp": "2026-01-01T00:15:00+01:00", "values": {"price": 20.0}},
                        {"timestamp": "2026-01-01T01:00:00+01:00", "values": {"price": None}},
                        {"timestamp": "2026-01-01T02:00:00+01:00", "values": {"price": 30.0}}]}
    s = pv.parse_energy_charts_price(payload)
    assert s.iloc[0] == pytest.approx(15.0) and s.index[0] == pd.Timestamp("2026-01-01 00:00") and len(s) == 2
    with pytest.raises(pv.ProviderError):
        pv.parse_energy_charts_price({"data": []})


def test_parse_open_meteo_multi_location():
    t = ["2026-01-01T00:00", "2026-01-01T01:00"]
    def loc(w): return {"hourly": {"time": t, "temperature_2m": [1, 1], "wind_speed_100m": [w, w], "shortwave_radiation": [0, 100]}}
    out = pv.parse_open_meteo([loc(10), loc(6), loc(2), loc(2), loc(2), loc(2)])
    assert out["wx_wind_north"].iloc[0] == pytest.approx(8.0) and out["wx_wind"].iloc[0] == pytest.approx(4.0)
    assert out["wx_radiation"].iloc[1] == 100 and out.index[0] == pd.Timestamp("2026-01-01 01:00")


def test_provider_http_errors_are_readable(monkeypatch):
    class R:  status_code = 500; text = "boom"; headers = {}
    monkeypatch.setattr(pv.requests, "get", lambda *a, **k: R())
    with pytest.raises(pv.ProviderError, match="HTTP 500"):
        pv._get("https://example.org/x", {})



def test_negative_prices_do_not_allow_simultaneous_charge_and_discharge():
    tech = lossless(soc_start=0.0)
    prices = np.full(24, 50.0)
    prices[0] = -100.0
    charge, discharge, soc = solve_day(prices, tech, 0.0, 0.0)
    assert np.all((charge < 1e-8) | (discharge < 1e-8))
    assert charge[0] == pytest.approx(1.0, abs=1e-6)
    assert discharge[0] == pytest.approx(0.0, abs=1e-6)


def test_empty_price_vector_returns_empty_arrays():
    tech = lossless()
    c, d, s = solve_day(np.array([]), tech, 0.0)
    assert len(c) == len(d) == len(s) == 0



def test_strict_end_rule_preserves_each_days_starting_soc():
    from gridstore.optimize import run_strategy

    tech = lossless(soc_start=0.5)
    idx = pd.date_range("2024-01-01", periods=48, freq="h")
    actual = pd.Series(np.tile(np.array([10.0, 100.0] + [50.0] * 22), 2), index=idx)
    sim = run_strategy(actual, actual, tech, end_rule="strict")
    first_day_start = tech.soc_start * tech.energy_mwh
    for _, day in sim.groupby(sim.index.normalize()):
        assert day["soc_mwh"].iloc[-1] >= first_day_start - 1e-6
