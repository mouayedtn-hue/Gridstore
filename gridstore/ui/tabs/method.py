import streamlit as st

from ..context import AnalysisContext

METHOD_TEXT = """
**Method.** Forecasts for each hour use only information available the day before: prices at least 24 hours
old, calendar and holiday information, and (if present) weather or load/wind/solar forecasts. Models are
retrained on an expanding window and tested on the following block (*walk-forward*), so no future data leaks
into training. Each day the storage schedule is solved as a linear program on the *forecast* prices and then
paid at the *actual* prices. If that schedule would charge and discharge in the same hour (this can pay at
negative prices), the day is solved again as a mixed-integer program that forbids it.

**Benchmark.** Copy yesterday (Tuesday to Friday) or last week (Saturday to Monday). This is the standard
benchmark in price-forecasting research. A forecast only has value if it beats it.

**Fair comparison.** Perfect foresight, the selected forecast and the benchmark are always simulated on
exactly the same days: a day that is incomplete for one of them is dropped for all of them. The error table
uses only hours where all shown models have a forecast.

**End-of-day rule.** *Strict* forces the store to end each day at least as full as the simulation started (or
as it began that day, if that was lower), which can make it buy at expensive hours just before midnight.
*Value* lets it end at any level but credits leftover energy at the day's average forecast price times the
discharge efficiency. Leftover energy at the very end of the simulation is not valued.

**Why an ML forecast can lose to the naive one.**
- Too little history: if training never included a summer, the model cannot know the midday price collapse.
- Price-only inputs: without weather or generation data the model can only guess from past prices.
- Smoothing: models that minimise average error predict *averages*, which flatten the daily shape that a
  battery needs.

**Known limits.**
- Synthetic data is a toy market. Its numbers show how the tool works, not what a real plant earns.
- Day-ahead market only: no intraday or balancing revenue, grid fees, taxes, financing or capacity limits.
- Planning horizon is one day, so seasonal storage such as hydrogen is undervalued.
- Efficiency is constant and losses are split evenly between charging and discharging. Wear is a flat cost per
  MWh.
- The storage is a price taker: its own trades do not move prices.
- Weather inputs come from archived model forecasts (not strictly day-ahead lead times), which can make
  results slightly optimistic.
- Clock changes (daylight saving) are handled simply: the repeated autumn hour is averaged and the missing
  spring hour is interpolated.
- Preset storage parameters are illustrative. Replace them with sourced values before drawing conclusions
  about real plants.
"""


def render_method(ctx: AnalysisContext) -> None:
    st.markdown(METHOD_TEXT)
    if ctx.market.attribution:
        st.caption(ctx.market.attribution)
