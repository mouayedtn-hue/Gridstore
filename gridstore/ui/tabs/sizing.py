import pandas as pd
import streamlit as st

from ...services.analysis import extra_revenue_per_extra_hour, sizing_analysis
from ..cached import simulate
from ..charts import sizing_chart
from ..context import AnalysisContext

DURATIONS_H = [1, 2, 4, 6, 8, 12, 24]
RESULT_KEY = "sizing"


def render_sizing(ctx: AnalysisContext) -> None:
    name = ctx.storage.primary_name
    st.write(f"How much does extra storage duration add for **{name}**? "
             "Uses your other settings and the last 180 days of the period.")
    if st.button("Run sizing analysis (about 10-40 seconds)"):
        with st.spinner("Simulating different durations…"):
            result = sizing_analysis(ctx.actual, ctx.model_forecast, ctx.primary, DURATIONS_H,
                                     ctx.storage.end_rule, simulate)
        st.session_state[RESULT_KEY] = (name, result)
    if RESULT_KEY in st.session_state:
        _show_result(*st.session_state[RESULT_KEY])


def _show_result(name: str, sizing: pd.DataFrame) -> None:
    st.caption(f"Result for {name} (re-run after changing settings).")
    st.plotly_chart(sizing_chart(sizing), width="stretch")
    table = pd.DataFrame({"€ per MW-year": sizing["Selected forecast"],
                          "Extra € per extra hour": extra_revenue_per_extra_hour(sizing)})
    st.dataframe(table.style.format("{:,.0f}", na_rep="-"), width="stretch")
    st.caption("Each extra hour of storage adds less than the one before (diminishing returns). Compare the extra revenue "
               "with the extra cost of building that hour of capacity to find a sensible size.")
