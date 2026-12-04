import numpy as np

from temporal_baselines import historical_mean_forecast, last_value_forecast, seasonal_naive_forecast


def test_last_value_and_historical_mean_baselines():
    X = np.array([[[1., 2.], [3., 4.]]])
    assert np.array_equal(last_value_forecast(X, 2), np.array([[[3., 4.], [3., 4.]]]))
    mean = historical_mean_forecast(np.array([[1., 3.], [5., 7.]]), 2, 3)
    assert np.array_equal(mean[0, 0], np.array([3., 5.]))
    assert mean.shape == (2, 3, 2)


def test_seasonal_naive_uses_declared_period_and_indices():
    values = np.arange(20, dtype=float).reshape(10, 2)
    forecast = seasonal_naive_forecast(values, np.array([5, 7]), horizon=2, seasonal_period=3)
    assert np.array_equal(forecast[0], values[[2, 3]])
    assert np.array_equal(forecast[1], values[[4, 5]])
