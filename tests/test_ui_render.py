"""Every screen function is drawn with a prepared context in Streamlit's headless runner."""
from streamlit.testing.v1 import AppTest


def draw(import_line: str, call: str) -> AppTest:
    script = f"import contexts\n{import_line}\n{call}(contexts.build_context())"
    return AppTest.from_string(script, default_timeout=180).run()


def tab(function_name: str) -> AppTest:
    return draw(f"from gridstore.ui.tabs import {function_name}", function_name)


def test_render_overview_shows_two_charts_and_the_summary_table():
    app = tab("render_overview")
    assert not app.exception and len(app.get("plotly_chart")) == 2 and len(app.dataframe) == 1


def test_render_schedule_shows_the_day_chart_and_one_figure_per_strategy():
    app = tab("render_schedule")
    assert not app.exception and len(app.get("plotly_chart")) == 1 and len(app.metric) == 3
    assert len(app.get("download_button")) == 1


def test_render_forecast_quality_shows_the_error_table_and_two_charts():
    app = tab("render_forecast_quality")
    assert not app.exception and len(app.dataframe) == 1 and len(app.get("plotly_chart")) == 2 and len(app.slider) == 1


def test_render_technologies_compares_the_selected_technologies():
    app = tab("render_technologies")
    assert not app.exception and len(app.dataframe) == 1 and len(app.get("plotly_chart")) == 1
    assert set(app.dataframe[0].value.index) == {"Lithium-ion battery", "Pumped hydro"}


def test_render_sizing_waits_for_the_button_and_then_shows_the_result():
    app = tab("render_sizing")
    assert not app.exception and len(app.get("plotly_chart")) == 0
    app.button[0].click().run()
    assert not app.exception and len(app.get("plotly_chart")) == 1 and len(app.dataframe) == 1


def test_show_result_draws_the_sizing_chart_table_and_caption():
    script = ("import pandas as pd\nfrom gridstore.ui.tabs.sizing import _show_result\n"
              "table = pd.DataFrame({'Perfect foresight': [10.0, 15.0], 'Selected forecast': [8.0, 11.0]},"
              " index=pd.Index([1, 2], name='Duration (h)'))\n_show_result('Test plant', table)")
    app = AppTest.from_string(script).run()
    assert not app.exception and len(app.get("plotly_chart")) == 1 and "Test plant" in app.caption[0].value


def test_render_data_shows_four_figures_a_heatmap_and_the_attribution():
    app = tab("render_data")
    assert not app.exception and len(app.metric) == 4 and len(app.get("plotly_chart")) == 1
    assert any("test attribution" in caption.value for caption in app.caption)


def test_render_method_shows_the_method_text_and_the_attribution():
    app = tab("render_method")
    assert not app.exception and any("Known limits" in block.value for block in app.markdown)
    assert any("test attribution" in caption.value for caption in app.caption)


def test_render_headline_shows_the_title_a_verdict_and_four_key_figures():
    app = draw("from gridstore.ui.headline import render_headline", "render_headline")
    assert not app.exception and app.title[0].value == "GridStore" and len(app.metric) == 4
    assert len(app.success) + len(app.warning) + len(app.info) >= 1


def test_configure_page_adds_the_page_style():
    app = AppTest.from_string("from gridstore.ui.theme import configure_page\nconfigure_page()").run()
    assert not app.exception and any("<style>" in block.value for block in app.markdown)


def test_tabs_are_registered_in_display_order():
    from gridstore.ui.tabs import TABS
    assert list(TABS) == ["Overview", "Daily schedule", "Forecast quality", "Compare technologies", "Sizing", "Data",
                          "Method & limits"]
