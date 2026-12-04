"""Support-matched temporal baselines with explicit time-index requirements."""

from __future__ import annotations

import numpy as np


def last_value_forecast(X: np.ndarray, horizon: int) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 3 or horizon <= 0:
        raise ValueError("X must be (sample, lookback, node) and horizon positive")
    return np.repeat(X[:, -1:, :], horizon, axis=1)


def historical_mean_forecast(train_tn: np.ndarray, n_samples: int, horizon: int) -> np.ndarray:
    train = np.asarray(train_tn, dtype=np.float32)
    if train.ndim != 2 or n_samples <= 0 or horizon <= 0:
        raise ValueError("invalid historical-mean arguments")
    mean = train.mean(axis=0, keepdims=True)
    return np.broadcast_to(mean, (n_samples, horizon, train.shape[1])).copy()


def seasonal_naive_forecast(
    full_tn: np.ndarray,
    target_start_indices: np.ndarray,
    horizon: int,
    seasonal_period: int,
) -> np.ndarray:
    """Forecast each target timestamp with the same timestamp one period earlier."""
    values = np.asarray(full_tn)
    starts = np.asarray(target_start_indices, dtype=np.int64)
    if values.ndim != 2 or starts.ndim != 1 or horizon <= 0 or seasonal_period <= 0:
        raise ValueError("invalid seasonal-naive arguments")
    target_indices = starts[:, None] + np.arange(horizon)[None, :]
    source_indices = target_indices - seasonal_period
    if source_indices.min(initial=0) < 0:
        raise ValueError("seasonal period reaches before available history")
    return values[source_indices]
