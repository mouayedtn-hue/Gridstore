"""The part above the tabs: title, notices and the four key figures."""
import streamlit as st

from .context import AnalysisContext
from .messages import key_figures, notices


def render_headline(ctx: AnalysisContext) -> None:
    tech, comparison = ctx.primary, ctx.comparison
    st.title("GridStore")
    st.caption(f"What is a better price forecast worth to a storage plant?  ·  {tech.name}, {tech.power_mw:g} MW / "
               f"{tech.energy_mwh:g} MWh  ·  {ctx.period.first} to {ctx.period.last}  ·  "
               f"{comparison.days:.0f} days simulated")
    for notice in notices(ctx.report, comparison, ctx.model_key):
        getattr(st, notice.level)(notice.text)
    for column, figure in zip(st.columns(4), key_figures(comparison), strict=True):
        column.metric(figure.label, figure.value, delta=figure.delta)
        column.caption(figure.note)
