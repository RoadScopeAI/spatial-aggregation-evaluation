import numpy as np

from clean_experiment_data import chronological_window_splits, prepare_support


def test_windows_do_not_cross_chronological_boundaries():
    data = np.arange(28, dtype=float).reshape(14, 2)
    train, validation, test = chronological_window_splits(data, 7, 11, lookback=2, horizon=1)
    assert train.X.shape[0] == 5
    assert validation.X.shape[0] == 2
    assert test.X.shape[0] == 1
    assert train.Y[-1, 0, 0] == 12
    assert validation.X[0, 0, 0] == 14
    assert test.X[0, 0, 0] == 22


def test_support_preparation_aggregates_raw_then_fits_train_scaler():
    raw = np.arange(48, dtype=float).reshape(16, 3)
    adjacency = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    prepared = prepare_support(
        raw, adjacency, np.array([0, 0, 1]), aggregation="mean", weights=None,
        train_fraction=.5, validation_fraction=.25, lookback=2, horizon=1,
    )
    assert prepared.support_count == 2
    assert np.allclose(prepared.raw_train_tn[0], [0.5, 2.0])
    assert np.allclose(prepared.scaler.mean, prepared.raw_train_tn.mean(axis=0, keepdims=True))
    assert prepared.cluster_sizes.tolist() == [2., 1.]
    assert prepared.train.X.shape[-1] == 2



def test_coarse_target_mask_requires_all_contributing_fine_observations():
    raw = np.arange(48, dtype=float).reshape(16, 3)
    observed = np.ones_like(raw, dtype=bool)
    observed[5, 0] = False
    adjacency = np.eye(3)
    prepared = prepare_support(
        raw, adjacency, np.array([0, 0, 1]), aggregation="mean", weights=None,
        train_fraction=.5, validation_fraction=.25, lookback=2, horizon=1,
        observed_tn=observed,
    )
    # Train window index three has target timestamp five; its first coarse
    # target is unavailable because one contributing sensor was unobserved.
    assert not prepared.train.target_observed[3, 0, 0]
    assert prepared.train.target_observed[3, 0, 1]

def test_flow_sum_and_mean_are_applied_in_raw_units_before_train_scaling():
    raw = np.arange(60, dtype=float).reshape(20, 3)
    adjacency = np.eye(3)
    labels = np.array([0, 0, 1])
    common = dict(
        train_fraction=.5, validation_fraction=.25, lookback=2, horizon=1,
        weights=None,
    )
    summed = prepare_support(raw, adjacency, labels, aggregation="sum", **common)
    averaged = prepare_support(raw, adjacency, labels, aggregation="mean", **common)

    assert np.allclose(summed.raw_train_tn[:, 0], raw[:10, 0] + raw[:10, 1])
    assert np.allclose(averaged.raw_train_tn[:, 0], (raw[:10, 0] + raw[:10, 1]) / 2)
    assert np.allclose(summed.scaler.mean, summed.raw_train_tn.mean(axis=0, keepdims=True))
    assert np.allclose(averaged.scaler.mean, averaged.raw_train_tn.mean(axis=0, keepdims=True))
    assert not np.allclose(summed.scaler.mean[:, 0], averaged.scaler.mean[:, 0])
