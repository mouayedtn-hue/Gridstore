import streamlit as st

from ...services.analysis import adapt_technology, technology_comparison
from ...storage import PRESETS
from ..cached import simulate
from ..charts import technology_chart
from ..context import AnalysisContext


def render_technologies(ctx: AnalysisContext) -> None:
    st.write("Every technology uses your power rating, the same prices and the same end-of-day rule. Durations, "
             "efficiencies and costs are the presets (the selected technology uses your customised values).")
    settings = ctx.storage
    techs = [settings.primary if name == settings.primary_name
             else adapt_technology(PRESETS[name], settings.power_mw, settings.max_cycles_per_day)
             for name in settings.technologies]
    table = technology_comparison(ctx.actual, ctx.model_forecast, techs, settings.end_rule, simulate)
    st.dataframe(table.style.format({"Duration (h)": "{:.1f}", "Round-trip eff.": "{:.0%}", "Max € / MW-year": "{:,.0f}",
                                     "Forecast € / MW-year": "{:,.0f}", "Captured": "{:.0%}",
                                     "Full cycles / year": "{:.0f}"}), width="stretch")
    st.plotly_chart(technology_chart(table), width="stretch")
    st.caption("Revenue is day-ahead energy arbitrage only, before investment cost. "
               "It says nothing about whether a plant pays off.")
    st.download_button("Download comparison (CSV)", table.to_csv().encode(), "technology_comparison.csv", "text/csv")
