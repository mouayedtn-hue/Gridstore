# GridStore

**What is a better day-ahead price forecast worth to an energy-storage plant?**

GridStore forecasts German day-ahead electricity prices, plans the daily charge/discharge schedule of a storage plant
with linear programming, and measures how much extra money a forecast earns compared with a simple benchmark and with
perfect foresight. It supports lithium-ion and flow batteries, pumped hydro, compressed air, hydrogen and thermal
storage, and comes with an interactive Streamlit app.

## Quick start

    python -m venv .venv
    .venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

The app opens at http://localhost:8501. Without any download it starts with a **synthetic demo market**; the first
training run takes a few seconds. Developed and tested with Python 3.12 (CI also runs 3.11).

## Using the app

| Data source | What it does |
|---|---|
| Synthetic demo market | Toy market with German-like patterns. Wind, solar and gas sliders show how scenarios change prices. |
| Live data | Day-ahead prices from Energy-Charts and weather from Open-Meteo for a chosen period (at least 12 months). |
| Upload CSV | A SMARD day-ahead export, or any CSV with the columns `timestamp, price` (optional: `load_fc, wind_fc, solar_fc`). |

Then choose a forecast model, the storage technologies (power, duration, efficiency, wear and cycle limit can be
changed) and the simulated period. The tabs show the overview, a single day's schedule, forecast quality, a comparison
of technologies, a sizing analysis, the data quality, and the method and its limits.

## How it works

1. **Forecast** - features use only information known the day before (prices at least 24 h old, calendar and holidays,
   weather and load/wind/solar forecasts). Gradient boosting is retrained on an expanding window and tested on the next
   block (*walk-forward*), so no future data leaks into training. The standard benchmark copies yesterday (Tue-Fri) or
   last week (Sat-Mon).
2. **Plan** - each day a linear program finds the best schedule for the *forecast* prices. If the schedule would charge
   and discharge in the same hour (possible at negative prices), the day is solved again as a mixed-integer program.
3. **Settle** - the schedule is paid at the *actual* prices, and the charge level is carried into the next day.
4. **Compare** - perfect foresight, the selected forecast and the benchmark are simulated on exactly the same days.

## Architecture

Each layer only uses the layers below it.

    app.py                      entry point (about 50 lines)
    gridstore/ui/               sidebar (inputs) -> market_loading / messages (plain logic) -> headline + tabs/ -> charts
    gridstore/services/         analysis.py: forecast value, technology comparison, sizing (no GUI code)
    gridstore/optimization/     dispatch (LP) / exclusive (MILP) / planner (chooses) -> strategy (many days) -> summary
    gridstore/forecast/         naive -> features -> models -> walk_forward -> evaluation
    gridstore/data/             synthetic market, CSV loader, data report
    gridstore/providers/        http_client (retries) / disk_cache / prices / weather
    gridstore/storage.py        storage parameters and illustrative presets
    tests/                      pytest suite, mirrors the modules

| Class / function | One role |
|---|---|
| `HttpClient` | download JSON with retries and rate-limit handling |
| `DiskCache` | keep finished downloads as CSV files |
| `EnergyChartsPriceProvider`, `OpenMeteoWeatherProvider` | turn a period into a price series / weather table |
| `DispatchProblem` | solve the daily linear program for one storage |
| `ExclusiveDispatchProblem` | solve the same day exactly, without simultaneous charging and discharging |
| `DayDispatcher` | use the LP, and the exact model only when the LP plan is not physically possible |
| `run_strategy` | plan on forecasts, settle at real prices, carry the charge level forward |
| `compare_strategies` | simulate perfect, model and naive plans on common days and derive the gain |
| `walk_forward` | train on the past, predict the next block, move forward |
| `metrics` | MAE, RMSE and daily shape correlation, on identical hours for all models |
| `market_loading` | load prices and weather for a chosen source, independent of Streamlit |

## Tests and code quality

    pip install -r requirements-dev.txt
    pytest --cov=gridstore            # 255 tests, about a minute, 99 % line coverage
    ruff check .                      # linting
    python -m gridstore.providers     # optional live check of the web services (needs internet)

Network access is replaced by fakes in the tests, so the suite runs offline.

## Data sources and attribution

- Day-ahead prices: Bundesnetzagentur | SMARD.de, CC BY 4.0 (also served by Energy-Charts, Fraunhofer ISE).
- Weather: Weather data by Open-Meteo.com, CC BY 4.0 (DWD ICON model).

## Limitations

Results describe day-ahead energy arbitrage only: no intraday or balancing revenue, grid fees, taxes, financing or
investment cost, and the storage does not move prices. Storage presets are illustrative values, not vendor data. The
synthetic market shows how the tool works, not what a real plant earns. GridStore is a research and teaching tool, not
investment advice.

## License

MIT, see [LICENSE](LICENSE).
