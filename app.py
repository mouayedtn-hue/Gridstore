"""GridStore GUI v0.2.  Run with:  streamlit run app.py"""
import dataclasses
import datetime as dt
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gridstore.data import data_report, load_prices_csv, synthetic_market
from gridstore.forecast import MODELS, metrics, walk_forward
from gridstore.optimize import run_strategy, summarize
from gridstore.providers import fetch_prices, fetch_weather
from gridstore.storage import PRESETS
from gridstore.uploads import clear_last_upload, last_upload_info, load_last_upload, save_last_upload

VERSION = "0.4"
INK, TEAL, AMBER, BLUE, GREY = "#14202B", "#0B6E6E", "#D98E04", "#2563EB", "#8A97A3"
LABEL = {"perfect": "Perfect foresight", "model": "Selected forecast", "naive": "Naive benchmark"}
COLOR = {"perfect": GREY, "model": TEAL, "naive": AMBER}
MODEL_CHOICES = ["hgb_resid", "hgb", "naive_weekday", "naive_day", "naive_week"]
END_RULES = {"Value leftover energy (recommended)": "value", "Return to starting charge": "strict"}

st.set_page_config(page_title="GridStore", page_icon="⚡", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;600;700&display=swap');
html, body, [class*="css"] {font-family:'Public Sans',sans-serif;}
h1 {font-weight:700; letter-spacing:-0.02em; margin-bottom:0;}
div[data-testid="stMetric"] {background:#fff; border-left:4px solid #0B6E6E; padding:12px 16px; border-radius:4px;}
</style>""", unsafe_allow_html=True)


# ---------------- cached helpers ----------------
@st.cache_data(show_spinner="Generating market data…")
def get_synthetic(days, seed, wind, solar, gas):
    return synthetic_market(days, seed, wind_scale=wind, solar_scale=solar, gas_level=gas)


@st.cache_data(show_spinner="Reading file…")
def parse_csv(raw: bytes):
    return load_prices_csv(io.BytesIO(raw))


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading day-ahead prices from Energy-Charts (the first load can take a few minutes)…")
def get_live_prices(start: str, end: str):
    return fetch_prices(start, end).to_frame("price")


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading weather from Open-Meteo…")
def get_weather(start: str, end: str):
    return fetch_weather(start, end)


@st.cache_data(show_spinner="Training forecast models (walk-forward). The first run takes a while…")
def get_forecasts(df, min_train, retrain):
    return walk_forward(df, min_train_days=min_train, retrain_days=retrain)


@st.cache_data(show_spinner="Optimising storage schedule…")
def simulate(actual, forecast, tech, end_rule):
    return run_strategy(actual, forecast, tech, end_rule)


def add_weather(df):
    try:
        wx = get_weather(str(df.index[0].date()), str(df.index[-1].date()))
        return df.join(wx, how="left")
    except Exception as e:                      # keep the app usable without weather
        st.sidebar.error(f"Weather could not be loaded, continuing without it.\n\n{e}")
        return df


def card(col, label, value, note="", **kw):
    col.metric(label, value, **kw)
    if note:
        col.caption(note)


# ---------------- sidebar ----------------
sb = st.sidebar
sb.caption(f"GridStore v{VERSION}")
sb.header("1. Market data")
source = sb.radio("Source", ["Synthetic demo market", "Live data (Energy-Charts + Open-Meteo)", "Upload CSV (SMARD or own)"])
attribution = ""
if source.startswith("Synthetic"):
    days = sb.slider("History length (days)", 300, 900, 540, 30)
    seed = sb.number_input("Random seed", 0, 999, 0)
    with sb.expander("Weather & market scenario"):
        wind = sb.slider("Wind capacity ×", 0.3, 2.5, 1.0, 0.1)
        solar = sb.slider("Solar capacity ×", 0.3, 2.5, 1.0, 0.1)
        gas = sb.slider("Gas price level ×", 0.5, 3.0, 1.0, 0.1)
    data = get_synthetic(days, seed, wind, solar, gas)
elif source.startswith("Live"):
    today = dt.date.today()
    rng = sb.date_input("Period to download", (today - dt.timedelta(days=730), today - dt.timedelta(days=1)),
                        max_value=today - dt.timedelta(days=1))
    with_wx = sb.checkbox("Include weather (Open-Meteo)", value=True)
    if sb.button("Load / refresh data", type="primary") and len(rng) == 2:
        st.session_state["live"] = (str(rng[0]), str(rng[1]), with_wx)
    if "live" not in st.session_state:
        st.title("GridStore")
        st.info("Choose a period (at least 12 months, ideally 2 years) and press **Load / refresh data** in the sidebar. "
                "Prices come from Energy-Charts (Fraunhofer ISE), weather from Open-Meteo. "
                "The price service allows only a few requests per minute, so the first load can take a few minutes.")
        st.stop()
    a, b, wx_on = st.session_state["live"]
    try:
        data = get_live_prices(a, b)
    except Exception as e:
        st.title("GridStore")
        st.error(f"Could not load prices.\n\n{e}\n\nYou can download a CSV from SMARD instead and use *Upload CSV*.")
        st.stop()
    if wx_on:
        data = add_weather(data)
    attribution = ("Prices: Bundesnetzagentur | SMARD.de (CC BY 4.0), via Energy-Charts / Fraunhofer ISE. "
                   "Weather: Weather data by Open-Meteo.com (CC BY 4.0), DWD ICON model.")
else:
    # Keep the most recent valid upload on disk so it survives app restarts.
    saved_info = last_upload_info()
    if saved_info:
        saved_name = saved_info.get("filename", "last_upload.csv")
        saved_when = saved_info.get("uploaded_at", "Unknown")
        sb.caption(f"Saved on this computer: **{saved_name}** · {saved_when}")
        csv_choice = sb.radio(
            "CSV to use",
            ["Use saved CSV", "Upload a new CSV"],
            index=0,
            key="csv_upload_choice",
        )
        if sb.button("Forget saved CSV", help="Deletes the locally saved copy from this project folder."):
            clear_last_upload()
            st.rerun()
    else:
        csv_choice = "Upload a new CSV"
        sb.caption("No previously uploaded CSV is saved on this computer yet.")

    wx_up = sb.checkbox("Add weather (Open-Meteo, needs internet)", value=False)
    if csv_choice == "Use saved CSV":
        raw_csv = load_last_upload()
        if raw_csv is None:
            st.warning("The saved CSV could not be found. Please upload it again.")
            st.stop()
        try:
            data = parse_csv(raw_csv)
        except Exception as e:
            st.error(f"The saved CSV could not be read: {e}. Choose **Upload a new CSV** to replace it.")
            st.stop()
    else:
        up = sb.file_uploader("Upload CSV", type="csv", key="market_csv_upload")
        if up is None:
            st.title("GridStore")
            st.info("Upload a SMARD day-ahead price export, or a CSV with columns `timestamp, price` "
                    "(optional: `load_fc, wind_fc, solar_fc`). Use at least 12 months of data, ideally 2 years. "
                    "After a successful upload, GridStore saves a local copy and offers to reuse it next time.")
            st.stop()
        raw_csv = up.getvalue()
        try:
            # Validate first: a broken upload must not overwrite the last good file.
            data = parse_csv(raw_csv)
        except Exception as e:
            st.title("GridStore")
            st.error(f"Could not read the file: {e}")
            st.stop()
        try:
            save_last_upload(raw_csv, up.name)
            st.sidebar.success(f"Saved **{up.name}** for your next visit.")
        except OSError as e:
            st.sidebar.warning(f"CSV loaded, but could not be saved for next time: {e}")

    if wx_up:
        data = add_weather(data)
    attribution = "Prices: Bundesnetzagentur | SMARD.de (CC BY 4.0)." + (" Weather data by Open-Meteo.com (CC BY 4.0)." if wx_up else "")

report = data_report(data)
if report["days"] < 300:
    st.title("GridStore")
    st.error(f"Only {report['days']:.0f} days of data. Use at least about 300 days (the model needs training history plus a test period).")
    st.stop()

sb.header("2. Forecast")
model_key = sb.selectbox("Model used for planning", MODEL_CHOICES, format_func=MODELS.get)
min_train = sb.slider("Minimum training history (days)", 60, 365, 180, 30,
                      help="The ML model sees no data before this. Prices differ strongly between seasons, so more is better.")
retrain = sb.select_slider("Retrain every (days)", [7, 14, 30, 60], 30)

sb.header("3. Storage")
techs = sb.multiselect("Technologies to compare", list(PRESETS), ["Lithium-ion battery", "Pumped hydro"])
if not techs:
    st.warning("Select at least one storage technology in the sidebar.")
    st.stop()
primary_name = sb.selectbox("Technology to inspect in detail", techs)
base = PRESETS[primary_name]
with sb.expander("Customise this technology", expanded=True):
    power = sb.number_input("Power (MW)", 0.1, 1000.0, 1.0, 0.5)
    duration = sb.slider("Duration at full power (h)", 0.5, 72.0, float(base.duration_h), 0.5)
    rte = sb.slider("Round-trip efficiency (%)", 20, 100, int(base.round_trip_eff * 100)) / 100
    sdis = sb.slider("Self-discharge (% per day)", 0.0, 10.0, base.self_discharge_per_day * 100, 0.05) / 100
    wear = sb.slider("Wear cost (€/MWh moved)", 0.0, 20.0, base.degradation_eur_per_mwh, 0.5)
    cycles = sb.slider("Max full cycles per day (0 = no limit)", 0.0, 4.0, 0.0, 0.5)
    soc0 = sb.slider("Starting charge (%)", 10, 90, 50) / 100
end_rule = END_RULES[sb.radio("End-of-day rule", list(END_RULES),
                              help="Strict: the store must end each day at least as full as it began, which can force "
                                   "expensive evening purchases. Value: leftover energy counts as worth the day's average price.")]
primary = dataclasses.replace(base, power_mw=power, duration_h=duration, round_trip_eff=rte,
                              self_discharge_per_day=sdis, degradation_eur_per_mwh=wear,
                              soc_start=min(max(soc0, base.soc_min), base.soc_max),
                              max_cycles_per_day=cycles or None)

fc = get_forecasts(data, min_train, retrain)
actual_all = data["price"].asfreq("h").loc[fc.index]
sb.header("4. Period")
d0, d1 = fc.index[0].date(), fc.index[-1].date()
period = sb.date_input("Simulate from … to", (d0, d1), min_value=d0, max_value=d1)
if len(period) != 2:
    st.stop()
mask = (fc.index.date >= period[0]) & (fc.index.date <= period[1])
actual, fcw = actual_all[mask], fc[mask]
if fcw[model_key].isna().all():
    st.error("Not enough training data for this model in the chosen period. Lower the minimum training history.")
    st.stop()

# ---------------- simulate ----------------
plans = {"perfect": actual, "naive": fcw["naive_weekday"], "model": fcw[model_key]}
sims = {k: simulate(actual, f, primary, end_rule) for k, f in plans.items()}
res = {k: summarize(v, primary) for k, v in sims.items()}
n_days = max(len(sims["model"]) / 24, 1)
cap = res["model"]["total_eur"] / res["perfect"]["total_eur"] if res["perfect"]["total_eur"] > 0 else float("nan")
gain = res["model"]["total_eur"] - res["naive"]["total_eur"]
gain_mw = gain / primary.power_mw * 365 / n_days

st.title("GridStore")
st.caption(f"What is a better price forecast worth to a storage plant?  ·  {primary.name}, {primary.power_mw:g} MW / "
           f"{primary.energy_mwh:g} MWh  ·  {period[0]} to {period[1]}  ·  {n_days:.0f} days simulated")

if report["days"] < 450:
    st.warning(f"Your data covers {report['days']:.0f} days. With less than about 15 months the ML model has never seen "
               "some seasons (for example a whole summer) and can lose to simple benchmarks. More history usually helps.")
if not [c for c in data.columns if c != "price"]:
    st.info("The data has prices only. Adding weather (live data or the weather option for uploads) usually improves the forecast.")

if model_key.startswith("naive"):
    st.info("You selected a naive method for planning, so the selected forecast and the benchmark are nearly the same.")
elif gain < 0:
    st.warning(f"In this period the selected forecast earns **€{-gain:,.0f} less** than the naive benchmark. This is a valid result, not "
               "an error. Check the *Forecast quality* tab and the notes in *Method & limits* for likely reasons.")
else:
    st.success(f"In this period the selected forecast earns **€{gain:,.0f} more** than the naive benchmark "
               f"(€{gain_mw:,.0f} per MW-year) and captures {cap:.0%} of the theoretical maximum.")

k = st.columns(4)
card(k[0], "Theoretical maximum", f"€{res['perfect']['total_eur']:,.0f}", "Perfect foresight of prices (impossible).")
card(k[1], "With selected forecast", f"€{res['model']['total_eur']:,.0f}", f"{cap:.0%} of the maximum.")
card(k[2], "Naive benchmark", f"€{res['naive']['total_eur']:,.0f}", "Copies yesterday (Tue-Fri) or last week (Sat-Mon).")
card(k[3], "Forecast value vs benchmark", f"€{gain:,.0f}", "Positive means the forecast pays.",
     delta=f"{gain_mw:+,.0f} € per MW-year")

tabs = st.tabs(["Overview", "Daily schedule", "Forecast quality", "Compare technologies", "Sizing", "Data", "Method & limits"])
tab_over, tab_sched, tab_fc, tab_tech, tab_size, tab_data, tab_info = tabs

with tab_over:
    f1 = go.Figure()
    for key in ("perfect", "model", "naive"):
        cum = sims[key]["revenue"].resample("D").sum().cumsum()
        f1.add_trace(go.Scatter(x=cum.index, y=cum.values, name=LABEL[key], line=dict(color=COLOR[key], width=3 if key == "model" else 2)))
    f1.update_layout(height=380, plot_bgcolor="white", yaxis_title="Cumulative revenue (€)", margin=dict(t=30),
                     title="Money earned over time", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(f1, width="stretch")
    monthly = pd.DataFrame({LABEL[k_]: v["revenue"].resample("MS").sum() for k_, v in sims.items()})
    f2 = go.Figure()
    for key in ("perfect", "model", "naive"):
        f2.add_bar(x=monthly.index.strftime("%b %Y"), y=monthly[LABEL[key]], name=LABEL[key], marker_color=COLOR[key])
    f2.update_layout(barmode="group", height=340, plot_bgcolor="white", yaxis_title="€ per month", margin=dict(t=30),
                     title="Revenue per month (first and last month may be partial)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f2, width="stretch")
    summ = pd.DataFrame({LABEL[k_]: res[k_] for k_ in res}).T
    summ.columns = ["Total (€)", "€ per MW-year", "Full cycles per year"]
    st.dataframe(summ.style.format("{:,.0f}"), width="stretch")

with tab_sched:
    sim = sims["model"]
    default_day = sim.index[len(sim) // 2].date()
    day = st.date_input("Day", default_day, min_value=sim.index[0].date(), max_value=sim.index[-1].date())
    d = sim[sim.index.date == day]
    if d.empty:
        st.info("No complete day in range. Pick another date.")
    else:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.45, 0.3, 0.25], vertical_spacing=0.06,
                            subplot_titles=("Price (€/MWh)", "Power (MW): below zero = charging, above = discharging", "Charge level (%)"))
        fig.add_trace(go.Scatter(x=d.index, y=d["price"], name="Actual price", line=dict(color=INK, width=2)), 1, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d["forecast"], name="Forecast", line=dict(color=AMBER, dash="dot")), 1, 1)
        fig.add_trace(go.Bar(x=d.index, y=-d["charge_mw"], name="Charging", marker_color=BLUE), 2, 1)
        fig.add_trace(go.Bar(x=d.index, y=d["discharge_mw"], name="Discharging", marker_color=TEAL), 2, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d["soc_mwh"] / primary.energy_mwh * 100, name="Charge level",
                                 fill="tozeroy", line=dict(color=TEAL)), 3, 1)
        fig.update_layout(height=620, barmode="relative", margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.08),
                          plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        fig.update_yaxes(range=[0, 100], row=3, col=1)
        st.plotly_chart(fig, width="stretch")
        c = st.columns(3)
        for col, key in zip(c, ("perfect", "model", "naive")):
            s_ = sims[key]
            col.metric(LABEL[key] + " (this day)", f"€{s_[s_.index.date == day]['revenue'].sum():,.0f}")
    st.download_button("Download full schedule (CSV)", sim.to_csv().encode(), "schedule.csv", "text/csv")

with tab_fc:
    mt = metrics(actual, fcw)
    st.dataframe(mt.style.format({"MAE (€/MWh)": "{:.2f}", "RMSE (€/MWh)": "{:.2f}",
                                  "Daily shape correlation": "{:.2f}", "hours": "{:d}"}), width="stretch")
    st.caption("MAE/RMSE: average size of the price error (lower is better). Daily shape correlation: do the forecast's cheap and "
               "expensive hours come in the right order (1 is perfect). A battery earns from the *shape* of the day, so a model "
               "can have a low error and still plan badly.")
    wk = st.slider("Week to display (start day #)", 0, max(len(actual) // 24 - 7, 0), 0)
    s = slice(wk * 24, wk * 24 + 168)
    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=actual.index[s], y=actual.values[s], name="Actual", line=dict(color=INK, width=2)))
    for col, colr in [("naive_weekday", GREY), (model_key, AMBER)]:
        f3.add_trace(go.Scatter(x=fcw.index[s], y=fcw[col].values[s], name=MODELS[col], line=dict(color=colr)))
    f3.update_layout(height=380, plot_bgcolor="white", margin=dict(t=20), yaxis_title="€/MWh", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f3, width="stretch")
    err = (fcw[model_key] - actual).abs().groupby(actual.index.hour).mean()
    f4 = go.Figure(go.Bar(x=err.index, y=err.values, marker_color=TEAL))
    f4.update_layout(height=280, title="Average error by hour of day (selected model)", plot_bgcolor="white",
                     xaxis_title="Hour", yaxis_title="MAE €/MWh", margin=dict(t=50))
    st.plotly_chart(f4, width="stretch")

with tab_tech:
    st.write("Every technology uses your power rating, the same prices and the same end-of-day rule. Durations, efficiencies and "
             "costs are the presets (the selected technology uses your customised values).")
    rows = []
    for name in techs:
        t = primary if name == primary_name else dataclasses.replace(PRESETS[name], power_mw=power, max_cycles_per_day=cycles or None)
        p_ = summarize(simulate(actual, actual, t, end_rule), t)
        m_ = summarize(simulate(actual, fcw[model_key], t, end_rule), t)
        rows.append({"Technology": name, "Duration (h)": t.duration_h, "Round-trip eff.": t.round_trip_eff,
                     "Max € / MW-year": p_["eur_per_mw_year"], "Forecast € / MW-year": m_["eur_per_mw_year"],
                     "Captured": m_["eur_per_mw_year"] / p_["eur_per_mw_year"] if p_["eur_per_mw_year"] > 0 else np.nan,
                     "Full cycles / year": m_["full_cycles_per_year"]})
    tt = pd.DataFrame(rows).set_index("Technology")
    st.dataframe(tt.style.format({"Duration (h)": "{:.1f}", "Round-trip eff.": "{:.0%}", "Max € / MW-year": "{:,.0f}",
                                  "Forecast € / MW-year": "{:,.0f}", "Captured": "{:.0%}", "Full cycles / year": "{:.0f}"}),
                 width="stretch")
    f5 = go.Figure()
    f5.add_bar(x=tt.index, y=tt["Max € / MW-year"], name="Perfect foresight", marker_color=GREY)
    f5.add_bar(x=tt.index, y=tt["Forecast € / MW-year"], name="Selected forecast", marker_color=TEAL)
    f5.update_layout(barmode="group", height=360, plot_bgcolor="white", yaxis_title="€ per MW per year", margin=dict(t=20),
                     legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f5, width="stretch")
    st.caption("Revenue is day-ahead energy arbitrage only, before investment cost. It says nothing about whether a plant pays off.")
    st.download_button("Download comparison (CSV)", tt.to_csv().encode(), "technology_comparison.csv", "text/csv")

with tab_size:
    st.write(f"How much does extra storage duration add for **{primary_name}**? Uses your other settings and the last 180 days of the period.")
    if st.button("Run sizing analysis (about 10-40 seconds)"):
        cut = actual.index[-1] - pd.Timedelta(days=180)
        a_, f_ = actual[actual.index > cut], fcw[model_key][actual.index > cut]
        rows_ = []
        with st.spinner("Simulating different durations…"):
            for h in [1, 2, 4, 6, 8, 12, 24]:
                t = dataclasses.replace(primary, duration_h=float(h))
                rows_.append({"Duration (h)": h,
                              "Perfect foresight": summarize(simulate(a_, a_, t, end_rule), t)["eur_per_mw_year"],
                              "Selected forecast": summarize(simulate(a_, f_, t, end_rule), t)["eur_per_mw_year"]})
        st.session_state["sizing"] = (primary_name, pd.DataFrame(rows_).set_index("Duration (h)"))
    if "sizing" in st.session_state:
        nm, sz = st.session_state["sizing"]
        st.caption(f"Result for {nm} (re-run after changing settings).")
        f6 = go.Figure()
        f6.add_trace(go.Scatter(x=sz.index, y=sz["Perfect foresight"], name="Perfect foresight", line=dict(color=GREY), mode="lines+markers"))
        f6.add_trace(go.Scatter(x=sz.index, y=sz["Selected forecast"], name="Selected forecast", line=dict(color=TEAL, width=3), mode="lines+markers"))
        f6.update_layout(height=360, plot_bgcolor="white", xaxis_title="Duration at full power (h)", yaxis_title="€ per MW-year",
                         margin=dict(t=20), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(f6, width="stretch")
        marg = sz["Selected forecast"].diff() / pd.Series(sz.index, index=sz.index).diff()
        st.dataframe(pd.DataFrame({"€ per MW-year": sz["Selected forecast"], "Extra € per extra hour": marg}).style.format("{:,.0f}", na_rep="-"),
                     width="stretch")
        st.caption("Each extra hour of storage adds less than the one before (diminishing returns). Compare the extra revenue with "
                   "the extra cost of building that hour of capacity to find a sensible size.")

with tab_data:
    c = st.columns(4)
    c[0].metric("History", f"{report['days']:.0f} days")
    c[1].metric("Missing hours", f"{report['missing_hours']}")
    c[2].metric("Average price", f"€{report['mean']:.1f}/MWh")
    c[3].metric("Negative-price hours", f"{report['negative_share']:.1%}")
    st.write(f"**Period:** {report['start']:%Y-%m-%d} to {report['end']:%Y-%m-%d}.  "
             f"**Price range:** €{report['min']:.0f} to €{report['max']:.0f}.  "
             f"**Model inputs besides price history:** {', '.join(report['features']) or 'none'}.")
    if report["missing_hours"] > 0:
        st.warning("Some hours are missing. Days with gaps are skipped in the simulation.")
    hm = data["price"].groupby([data.index.hour, data.index.month]).mean().unstack()
    f7 = go.Figure(go.Heatmap(z=hm.values, x=[pd.Timestamp(2000, m, 1).strftime("%b") for m in hm.columns], y=hm.index,
                              colorscale=[[0, BLUE], [0.5, "#F2F5F7"], [1, AMBER]], zmid=float(data["price"].mean()),
                              colorbar=dict(title="€/MWh")))
    f7.update_layout(height=420, title="Average price by hour of day and month (the shape the storage earns from)",
                     yaxis_title="Hour of day", margin=dict(t=50))
    st.plotly_chart(f7, width="stretch")
    st.dataframe(data.tail(48), width="stretch")
    st.download_button("Download the cleaned data (CSV)", data.to_csv().encode(), "gridstore_data.csv", "text/csv")
    if attribution:
        st.caption(attribution)

with tab_info:
    st.markdown("""
**Method.** Forecasts for each hour use only information available the day before: prices at least 24 hours old, calendar and holiday
information, and (if present) weather or load/wind/solar forecasts. Models are retrained on an expanding window and tested on the following
block (*walk-forward*), so no future data leaks into training. Each day the storage schedule is solved as a linear program on the *forecast*
prices and then paid at the *actual* prices.

**Benchmark.** Copy yesterday (Tuesday to Friday) or last week (Saturday to Monday). This is the standard benchmark in price-forecasting
research. A forecast only has value if it beats it.

**End-of-day rule.** *Strict* forces the store to end each day at least as full as it began, which can make it buy at expensive hours just before
midnight. *Value* lets it end at any level but credits leftover energy at the day's average forecast price times the discharge efficiency.
Leftover energy at the very end of the simulation is not valued.

**Why an ML forecast can lose to the naive one.**
- Too little history: if training never included a summer, the model cannot know the midday price collapse.
- Price-only inputs: without weather or generation data the model can only guess from past prices.
- Smoothing: models that minimise average error predict *averages*, which flatten the daily shape that a battery needs.

**Known limits (state these in your report).**
- Synthetic data is a toy market. Its numbers show how the tool works, not what a real plant earns.
- Day-ahead market only: no intraday or balancing revenue, grid fees, taxes, financing or capacity limits.
- Planning horizon is one day, so seasonal storage such as hydrogen is undervalued.
- Efficiency is constant and losses are split evenly between charging and discharging. Wear is a flat cost per MWh.
- The storage is a price taker: its own trades do not move prices.
- Weather inputs come from archived model forecasts (not strictly day-ahead lead times), which can make results slightly optimistic.
- Clock changes (daylight saving) are handled simply: the repeated autumn hour is averaged and the missing spring hour is interpolated.
- Preset storage parameters are illustrative. Replace them with sourced values.
""")
    if attribution:
        st.caption(attribution)
