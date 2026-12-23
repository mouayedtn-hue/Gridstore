from contexts import fake_comparison as comparison

from gridstore.data import data_report, synthetic_market
from gridstore.ui.messages import (
    SHORT_HISTORY_DAYS,
    KeyFigure,
    Notice,
    data_figures,
    data_summary_line,
    key_figures,
    notices,
)

LONG_REPORT = data_report(synthetic_market(days=500, seed=1))




def test_key_figures_show_four_cards_with_euro_amounts():
    figures = key_figures(comparison())
    assert [f.label for f in figures] == ["Theoretical maximum", "With selected forecast", "Naive benchmark",
                                          "Forecast value vs benchmark"]
    assert figures[0].value == "€1,000" and figures[1].note == "80% of the maximum."
    assert figures[3].value == "€200" and figures[3].delta == "+7,300 € per MW-year"
    assert isinstance(figures[0], KeyFigure) and figures[0].delta is None


def test_a_forecast_that_beats_the_benchmark_gets_a_success_notice():
    found = notices(LONG_REPORT, comparison(), "hgb_resid")
    assert found == [Notice("success", found[0].text)] and "**€200 more**" in found[0].text


def test_a_forecast_that_loses_to_the_benchmark_gets_a_warning_that_is_not_an_error_message():
    found = notices(LONG_REPORT, comparison(model=500.0), "hgb_resid")
    assert found[-1].level == "warning" and "**€100 less**" in found[-1].text and "not an error" in found[-1].text


def test_choosing_a_naive_model_explains_that_there_is_nothing_to_compare():
    found = notices(LONG_REPORT, comparison(), "naive_weekday")
    assert found[-1].level == "info" and "naive method" in found[-1].text


def test_short_history_adds_a_warning_first():
    short = data_report(synthetic_market(days=SHORT_HISTORY_DAYS - 100, seed=1))
    found = notices(short, comparison(), "hgb")
    assert found[0].level == "warning" and "days" in found[0].text and len(found) == 2


def test_price_only_data_adds_a_hint_about_weather():
    prices_only = data_report(synthetic_market(days=500, seed=1)[["price"]])
    found = notices(prices_only, comparison(), "hgb")
    assert any("prices only" in n.text for n in found)


def test_data_figures_describe_history_gaps_price_and_negative_hours():
    figures = dict(data_figures(LONG_REPORT))
    assert figures["History"] == "500 days" and figures["Missing hours"] == "0"
    assert figures["Average price"].startswith("€") and figures["Negative-price hours"].endswith("%")


def test_data_summary_line_names_period_range_and_inputs():
    line = data_summary_line(LONG_REPORT)
    assert "2023-01-01" in line and "Price range" in line and "load_fc" in line
    assert "none" in data_summary_line(data_report(synthetic_market(days=30, seed=1)[["price"]]))
