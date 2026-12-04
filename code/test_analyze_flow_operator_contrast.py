from analyze_flow_operator_contrast import analyze


def test_operator_contrast_uses_identically_indexed_complete_curves():
    supports = [10, 20, 40, 80, 160]
    partitions = [f"h{i}" for i in range(5)]
    seeds = list(range(5))
    sum_records, mean_records = [], []
    for partition in partitions:
        for seed in seeds:
            for support in supports:
                base = {"partition_id": partition, "training_seed": seed, "support_count": support}
                sum_records.append({**base, "raw_mae_equal": support ** -.4})
                mean_records.append({**base, "raw_mae_equal": support ** .2})
    payload = analyze(
        sum_records, mean_records, metric="raw_mae_equal", supports=supports,
        partitions=partitions, seeds=seeds, n_bootstrap=100,
    )
    assert payload["cube_shape"] == [5, 5, 5]
    assert payload["n_bootstrap"] == 100
    assert payload["random_seeds"] == {"sum": 11, "mean": 12, "paired": 13}
    assert "log(sum-target metric / mean-target metric)" in (
        payload["estimand_definitions"]["paired_sum_minus_mean_slope"]
    )
    assert payload["sum_slope"]["estimate"] < 0
    assert payload["mean_slope"]["estimate"] > 0
    paired = payload["paired_sum_minus_mean_slope"]
    assert len(paired["curve_slopes"]) == 25
    assert len(paired["curve_records"]) == 25
    assert {(row["partition_id"], row["training_seed"]) for row in paired["curve_records"]} == {
        (partition, seed) for partition in partitions for seed in seeds
    }
    assert paired["estimate"] < 0
    assert paired["ci_high"] < 0
    assert len(paired["leave_one_hierarchy_out"]) == 5
    assert len(paired["leave_one_seed_out"]) == 5
    assert len(paired["leave_one_support_out"]) == 5



def test_operator_contrast_is_exactly_repeatable_for_declared_seed():
    supports = [10, 20, 40, 80, 160]
    partitions = [f"h{i}" for i in range(3)]
    seeds = list(range(3))
    sum_records, mean_records = [], []
    for hierarchy_index, partition in enumerate(partitions):
        for seed in seeds:
            for support in supports:
                base = {"partition_id": partition, "training_seed": seed, "support_count": support}
                perturbation = 1.0 + .01 * hierarchy_index + .005 * seed
                sum_records.append({**base, "raw_mae_equal": perturbation * support ** -.35})
                mean_records.append({**base, "raw_mae_equal": perturbation * support ** .15})
    kwargs = {
        "metric": "raw_mae_equal", "supports": supports, "partitions": partitions,
        "seeds": seeds, "n_bootstrap": 250, "random_seed": 91,
    }
    first = analyze(sum_records, mean_records, **kwargs)
    second = analyze(sum_records, mean_records, **kwargs)
    assert first == second
    assert first["random_seed"] == 91
    assert first["random_seeds"] == {"sum": 91, "mean": 92, "paired": 93}