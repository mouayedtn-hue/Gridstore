import streamlit as st

from ...services.analysis import STRATEGIES, rows_of_day
from ..charts import daily_schedule_chart
from ..context import AnalysisContext
from ..theme import LABEL


def render_schedule(ctx: AnalysisContext) -> None:
    simulations = ctx.comparison.simulations
    plan = simulations["model"]
    day = st.date_input("Day", plan.index[len(plan) // 2].date(),
                        min_value=plan.index[0].date(), max_value=plan.index[-1].date())
    rows = rows_of_day(plan, day)
    if rows.empty:
        st.info("No complete day in range. Pick another date.")
    else:
        st.plotly_chart(daily_schedule_chart(rows, ctx.primary.energy_mwh), width="stretch")
        for column, key in zip(st.columns(3), STRATEGIES, strict=True):
            earned = rows_of_day(simulations[key], day)["revenue"].sum()
            column.metric(f"{LABEL[key]} (this day)", f"€{earned:,.0f}")
    st.download_button("Download full schedule (CSV)", plan.to_csv().encode(), "schedule.csv", "text/csv")
