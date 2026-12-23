import streamlit as st

from ...forecast import metrics
from ...services.analysis import mean_abs_error_by_hour
from ..charts import forecast_week_chart, hourly_error_chart
from ..context import AnalysisContext

HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7


def render_forecast_quality(ctx: AnalysisContext) -> None:
    table = metrics(ctx.actual, ctx.forecasts)
    st.dataframe(table.style.format({"MAE (€/MWh)": "{:.2f}", "RMSE (€/MWh)": "{:.2f}",
                                     "Daily shape correlation": "{:.2f}", "hours": "{:d}"}), width="stretch")
    st.caption("MAE/RMSE: average size of the price error (lower is better). Daily shape correlation: do the forecast's "
               "cheap and expensive hours come in the right order (1 is perfect). A battery earns from the *shape* of "
               "the day, so a model can have a low error and still plan badly.")
    last_start = max(len(ctx.actual) // HOURS_PER_DAY - DAYS_PER_WEEK, 0)
    first_day = st.slider("Week to display (start day #)", 0, last_start, 0)
    st.plotly_chart(forecast_week_chart(ctx.actual, ctx.forecasts, ctx.model_key, first_day), width="stretch")
    st.plotly_chart(hourly_error_chart(mean_abs_error_by_hour(ctx.actual, ctx.model_forecast)), width="stretch")
