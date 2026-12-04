import pytest

from analyze_scale_weighting_matrix import METRICS, PLOT_LABELS, analyze_family, augment_records_with_scale_audit
from experiment_manifest import HIERARCHIES, SUPPORTS, TRAINING_SEEDS


def _records():
    records = []
    dataset = "METR-LA"
    for hierarchy_index, (hierarchy_seed, jitter) in enumerate(HIERARCHIES):
        partition = f"nested_agglomerative_j{jitter:.3f}_h{hierarchy_seed}"
        for seed in TRAINING_SEEDS:
            for support in SUPPORTS[dataset]:
                slope = 0.2 + hierarchy_index * 0.002 + seed * 0.001
                raw = support ** slope
                record = {
                    "dataset": dataset, "model_kind": "dcrnn", "graph_variant": "observed",
                    "aggregation": "mean", "partition_id": partition,
                    "training_seed": seed, "support_count": support,
                }
                for index, metric in enumerate(METRICS):
                    record[metric] = raw * (1.0 + 0.01 * index)
                record["raw_mae_size_weighted"] = raw * support ** 0.05
                record["persistence_mae_equal"] = support ** 0.18
                record["persistence_relative_mae"] = raw / record["persistence_mae_equal"]
                records.append(record)
    return records


def test_scale_matrix_exports_all_replicates_and_paired_differences():
    result = analyze_family(_records(), "METR-LA", "dcrnn", n_bootstrap=100)
    assert result["curve_count"] == 25
    assert result["n_bootstrap"] == 100
    assert result["random_seed"] == 0
    assert len(result["metrics"]["pooled_iqr_relative_mae"]["curve_slopes"]) == 25
    assert result["metrics"]["weighting_slope_difference"]["estimate"] == pytest.approx(0.05)
    assert result["metrics"]["model_minus_persistence_slope"]["estimate"] == pytest.approx(
        result["metrics"]["persistence_relative_mae"]["estimate"]
    )


def test_coefficient_plot_includes_both_raw_weighting_estimands():
    assert PLOT_LABELS["raw_mae_equal"] == "Raw equal-cell MAE"
    assert PLOT_LABELS["raw_mae_size_weighted"] == "Raw size-weighted MAE"


def test_scale_matrix_rejects_incomplete_cube():
    records = _records()[:-1]
    with pytest.raises(ValueError, match="incomplete hierarchical cube"):
        analyze_family(records, "METR-LA", "dcrnn", n_bootstrap=10)


def test_scale_join_uses_independent_support_denominators_not_legacy_run_fields():
    record = {
        "dataset": "METR-LA", "partition_id": "p", "support_count": 20,
        "raw_mae_equal": 4.0, "raw_mae_size_weighted": 6.0,
        "pooled_std_relative_mae": 999.0,
    }
    audit = {"records": [{
        "dataset": "METR-LA", "partition_id": "p", "support_count": 20,
        "pooled": {name: 2.0 for name in ("std", "iqr", "mad", "q05_q95")},
        "equal_mean_node": {name: 4.0 for name in ("std", "iqr", "mad", "q05_q95")},
        "size_weighted_mean_node": {name: 3.0 for name in ("std", "iqr", "mad", "q05_q95")},
    }]}
    joined = augment_records_with_scale_audit([record], audit)[0]
    assert joined["pooled_std_relative_mae"] == pytest.approx(2.0)
    assert joined["equal_node_mean_std_relative_mae"] == pytest.approx(1.0)
    assert joined["size_weighted_node_mean_std_relative_mae"] == pytest.approx(2.0)