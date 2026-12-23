from contexts import build_context


def test_data_is_the_price_table_of_the_market():
    context = build_context()
    assert context.data is context.market.data


def test_primary_is_the_customised_storage():
    context = build_context()
    assert context.primary is context.storage.primary and context.primary.name == "Lithium-ion battery"


def test_model_key_comes_from_the_forecast_settings():
    assert build_context().model_key == "hgb_resid"


def test_model_forecast_is_the_column_of_the_selected_model():
    context = build_context()
    assert context.model_forecast.equals(context.forecasts["hgb_resid"])
