import numpy as np
import pytest

from support_scale_audit import SCALE_NAMES, support_scale_record, validate_scale_record


class Prepared:
    support_count = 2
    aggregation = "mean"
    cluster_sizes = np.array([1.0, 3.0])
    scales = {
        "pooled_std": 2.0, "pooled_iqr": 3.0, "pooled_mad": 1.0, "pooled_q05_q95": 5.0,
        "node_std": np.array([1.0, 3.0]), "node_iqr": np.array([2.0, 4.0]),
        "node_mad": np.array([.5, 1.5]), "node_q05_q95": np.array([4.0, 8.0]),
        "node_observed_count": np.array([10, 8]),
    }


def test_support_scale_record_distinguishes_equal_and_population_weighted_node_scales():
    record = support_scale_record("METR-LA", "p", Prepared())
    assert record["equal_mean_node"]["std"] == pytest.approx(2.0)
    assert record["size_weighted_mean_node"]["std"] == pytest.approx(2.5)
    assert set(record["node_scales"]) == set(SCALE_NAMES)


def test_support_scale_record_rejects_impossible_observation_counts():
    record = support_scale_record("METR-LA", "p", Prepared())
    record["node_observed_counts"][0] = 1
    with pytest.raises(ValueError, match="at least two observations"):
        validate_scale_record(record)
