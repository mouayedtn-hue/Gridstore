# Changelog

## 1.0.0
- Daily dispatch uses the fast linear program and falls back to an exact mixed-integer model whenever the plan would
  charge and discharge in the same hour (possible at negative prices, where it overstated revenue).
- Perfect foresight, selected forecast and naive benchmark are always simulated on exactly the same days; technology
  comparison and sizing do the same.
- Forecast error table compares all models on the same hours and no longer raises runtime warnings on constant days.
- Weather requests no longer ask for a day beyond the selected period; answers with the wrong number of locations are
  rejected instead of being truncated silently.
- A failed weather download is remembered, so the app does not wait for the same error after every click.
- Market loading, notices and figure texts moved out of the Streamlit modules into plain, tested functions.
- Project set-up: `pyproject.toml`, linting with ruff, continuous integration, MIT licence.

## 0.5
- Layered architecture (data, providers, forecast, optimization, services, ui) and the first full test suite.
