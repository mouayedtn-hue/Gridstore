from gridstore.ui.settings import ForecastSettings


def test_ml_model_is_trained():
    assert ForecastSettings("hgb_resid", 180, 30).models_to_train == ("hgb_resid",)


def test_naive_model_needs_no_training():
    assert ForecastSettings("naive_weekday", 180, 30).models_to_train == ()
