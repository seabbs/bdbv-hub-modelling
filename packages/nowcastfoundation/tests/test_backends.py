"""The runtime the forecaster runs the model through (`backends.runtime`)."""

from nowcastfoundation import forecaster
from nowcastfoundation.backends import Series, runtime


def test_the_forecaster_predicts_through_the_runtime():
    assert forecaster._predict is runtime._predict


def test_the_group_type_is_the_backends():
    assert forecaster.Series is Series
