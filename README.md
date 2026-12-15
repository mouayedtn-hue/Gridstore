# GridStore v0.3

Forecast German day-ahead electricity prices and measure what a better forecast is worth to an energy-storage plant
(lithium-ion, flow battery, pumped hydro, compressed air, hydrogen, thermal).

## Run
    pip install -r requirements.txt
    streamlit run app.py
    pytest
    python -m gridstore.providers     # optional live check of the price and weather services (needs internet)

## Layout
- `gridstore/data.py`       synthetic market, CSV loader (SMARD or own data), data-quality report
- `gridstore/providers.py`  live prices (Energy-Charts) and weather (Open-Meteo), with cache
- `gridstore/forecast.py`   naive benchmarks, gradient boosting, leak-free walk-forward evaluation
- `gridstore/optimize.py`   storage dispatch as a mixed-integer linear program (prevents simultaneous charge/discharge)
- `gridstore/storage.py`    technology parameters (illustrative presets)
- `app.py`                  Streamlit GUI
- `tests/`                  unit tests (bounds, profit, cycle limit, no leakage, loaders, parsers)

## Data sources and attribution
- Day-ahead prices: Bundesnetzagentur | SMARD.de, CC BY 4.0 (also served by Energy-Charts, Fraunhofer ISE)
- Weather: Weather data by Open-Meteo.com, CC BY 4.0 (DWD ICON model)


## v0.3 changes
- Fixed sidebar controls so scenario and technology settings render inside their sidebar expanders.
- Replaced the dispatch LP with a mixed-integer optimisation that prevents simultaneous charging and discharging, including at negative prices.
- The strict end-of-day rule now targets the state of charge at the start of each day.
- Added regression tests for negative-price dispatch and empty inputs.

## Remember the last uploaded CSV

When you use **Upload CSV**, GridStore validates the file and saves a local copy in
`.gridstore_data/last_upload.csv` (with the original filename recorded in
`.gridstore_data/last_upload.json`). The next time you open the app in the same
project folder, choose **Use saved CSV** or **Upload a new CSV** in the sidebar.
Use **Forget saved CSV** to delete the saved local copy. The `.gridstore_data`
folder is excluded from Git by `.gitignore` and is not included in source ZIPs.

This persistence is local to the computer and project folder. If you move the
project to another folder or computer, copy `.gridstore_data` as well if you want
to keep the saved upload.
