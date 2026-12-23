import streamlit as st

from ...services.analysis import summary_table
from ..charts import cumulative_revenue_chart, monthly_revenue_chart
from ..context import AnalysisContext
from ..theme import LABEL


def render_overview(ctx: AnalysisContext) -> None:
    simulations = ctx.comparison.simulations
    st.plotly_chart(cumulative_revenue_chart(simulations), width="stretch")
    st.plotly_chart(monthly_revenue_chart(simulations), width="stretch")
    table = summary_table(ctx.comparison).rename(
        index=LABEL, columns={"total_eur": "Total (€)", "eur_per_mw_year": "€ per MW-year",
                              "full_cycles_per_year": "Full cycles per year"})
    st.dataframe(table.style.format("{:,.0f}"), width="stretch")
