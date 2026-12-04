import json
import numpy as np
import pytest

from result_collection import hierarchical_metric_cube, load_result_records, paired_records


def _record(partition, seed, support, value, variant="observed"):
    return {
        "dataset": "toy", "partition_id": partition, "training_seed": seed,
        "support_count": support, "model_kind": "dcrnn", "graph_variant": variant,
        "raw_mae_equal": value,
    }


def test_constructs_complete_hierarchical_metric_cube():
    records = [_record(p, seed, k, 1 + k + seed) for p in ("a", "b") for seed in (1, 2) for k in (10, 20)]
    cube = hierarchical_metric_cube(records, "raw_mae_equal", [10, 20], ["a", "b"], [1, 2])
    assert cube.shape == (2, 2, 2)
    assert cube[0, 0, 0] == 12


def test_rejects_missing_cells_and_unpaired_records():
    with pytest.raises(ValueError, match="incomplete"):
        hierarchical_metric_cube([_record("a", 1, 10, 1)], "raw_mae_equal", [10, 20], ["a"], [1])
    with pytest.raises(ValueError, match="unpaired"):
        paired_records([_record("a", 1, 10, 1)], [_record("a", 1, 20, 1)])


def test_load_result_records_requires_run_keys(tmp_path):
    (tmp_path / "bad.result.json").write_text(json.dumps({"dataset": "toy"}))
    with pytest.raises(ValueError, match="lacks run keys"):
        load_result_records(tmp_path)

def test_rejects_unexpected_hierarchical_cells():
    records = [
        _record("a", 1, 10, 1.0),
        _record("a", 1, 20, 2.0),
        _record("legacy", 9, 999, 3.0),
    ]
    with pytest.raises(ValueError, match="unexpected hierarchical cells"):
        hierarchical_metric_cube(records, "raw_mae_equal", [10, 20], ["a"], [1])
