from gridstore.forecast import ML_MODELS, MODELS
from gridstore.forecast.models import new_model


def test_every_ml_model_has_a_label():
    assert set(ML_MODELS) <= set(MODELS)


def test_new_model_is_untrained_and_reproducible():
    first, second = new_model(), new_model()
    assert first is not second and first.get_params() == second.get_params()
    assert first.random_state == 0
