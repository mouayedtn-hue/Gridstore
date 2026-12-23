"""One module per tab. TABS maps the tab name to the function that draws it."""
from .data_quality import render_data
from .forecast_quality import render_forecast_quality
from .method import render_method
from .overview import render_overview
from .schedule import render_schedule
from .sizing import render_sizing
from .technologies import render_technologies

TABS = {
    "Overview": render_overview,
    "Daily schedule": render_schedule,
    "Forecast quality": render_forecast_quality,
    "Compare technologies": render_technologies,
    "Sizing": render_sizing,
    "Data": render_data,
    "Method & limits": render_method,
}
