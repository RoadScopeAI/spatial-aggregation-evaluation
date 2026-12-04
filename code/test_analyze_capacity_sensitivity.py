import json

import pytest

from analyze_capacity_sensitivity import analyze


def _write_cube(root, offset):
    for support in (20, 80, 160):
        for seed in (0, 1):
            record = {
                "dataset": "toy", "support_count": support, "partition_id": "h0", "training_seed": seed,
                "model_kind": "dcrnn", "graph_variant": "observed",
                "raw_mae_equal": 2.0 + support / 1000 + offset,
                "persistence_relative_mae": .8 + offset,
                "best_epoch": 10, "stopped_epoch": 12, "train_wall_time_sec": 1.0 + offset,
            }
            (root / f"toy_h0_dcrnn_observed_k{support}_seed{seed}.result.json").write_text(json.dumps(record))


def test_capacity_analysis_pairs_selected_supports_and_seeds(tmp_path):
    reference, alternative = tmp_path / "reference", tmp_path / "alternative"
    reference.mkdir(); alternative.mkdir()
    _write_cube(reference, 0.)
    _write_cube(alternative, -.1)
    payload = analyze(reference, alternative, model="dcrnn", supports=[20, 80, 160], partition="h0", seeds=[0, 1], bootstrap=20)
    assert payload["support_results"]["20"]["raw_mae_equal"]["alternative_minus_reference_mean"] == pytest.approx(-.1)
    assert payload["support_results"]["160"]["persistence_relative_mae"]["alternative_minus_reference_mean"] == pytest.approx(-.1)
    assert payload["n_bootstrap"] == 20
    assert payload["random_seed"] == 0
