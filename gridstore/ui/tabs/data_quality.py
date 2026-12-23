import streamlit as st

from ...services.analysis import price_by_hour_and_month
from ..charts import price_heatmap
from ..context import AnalysisContext
from ..messages import data_figures, data_summary_line


def render_data(ctx: AnalysisContext) -> None:
    report, data = ctx.report, ctx.data
    for column, (label, value) in zip(st.columns(4), data_figures(report), strict=True):
        column.metric(label, value)
    st.write(data_summary_line(report))
    if report.missing_hours > 0:
        st.warning("Some hours are missing. Days with gaps are skipped in the simulation.")
    st.plotly_chart(price_heatmap(price_by_hour_and_month(data["price"]), float(data["price"].mean())), width="stretch")
    st.dataframe(data.tail(48), width="stretch")
    st.download_button("Download the cleaned data (CSV)", data.to_csv().encode(), "gridstore_data.csv", "text/csv")
    if ctx.market.attribution:
        st.caption(ctx.market.attribution)
