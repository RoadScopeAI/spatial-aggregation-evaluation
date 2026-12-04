import pytest

from analyze_full_resolution_sanity import REFERENCE_PARTITION, analyze


def _records():
    return [
        {
            "dataset": "METR-LA", "model_kind": "dcrnn", "partition_id": REFERENCE_PARTITION,
            "support_count": 207, "training_seed": seed, "graph_variant": "observed",
            "aggregation": "mean", "raw_mae_equal": 2.7 + seed * .01,
        }
        for seed in range(5)
    ]


def test_full_resolution_sanity_uses_exactly_five_unperturbed_seeds():
    records = _records() + [{
        **_records()[0], "partition_id": "nested_agglomerative_j0.030_h101", "raw_mae_equal": 99,
    }]
    payload = analyze(records, dataset="METR-LA", model="dcrnn")
    assert payload["raw_mae_equal_by_seed"] == [2.7, 2.71, 2.72, 2.73, 2.74]
    assert payload["support_count"] == 207


def test_full_resolution_sanity_rejects_missing_seed():
    with pytest.raises(ValueError, match="missing full-resolution seeds"):
        analyze(_records()[:-1], dataset="METR-LA", model="dcrnn")
