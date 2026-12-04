import json

from experiment_manifest import PRIMARY_REQUIRED_METRICS, primary_speed_cells, verify_cube


def test_primary_manifest_has_exact_5x5x5x2x2_cube():
    cells = primary_speed_cells()
    assert len(cells) == 500
    assert len({cell.key for cell in cells}) == 500


def test_cube_verifier_detects_missing_and_duplicates(tmp_path):
    cells = primary_speed_cells(datasets=("METR-LA",), models=("dcrnn",))[:2]
    payload = {
        "dataset": cells[0].dataset, "model_kind": cells[0].model_kind,
        "partition_id": cells[0].partition_id, "training_seed": cells[0].training_seed,
        "support_count": cells[0].support_count, "graph_variant": "observed", "aggregation": "mean",
        "best_epoch": 1, "stopped_epoch": 2,
    }
    payload.update({name: 1.0 for name in PRIMARY_REQUIRED_METRICS})
    first = tmp_path / "a.result.json"
    second = tmp_path / "b.result.json"
    first.write_text(json.dumps(payload), encoding="utf-8")
    second.write_text(json.dumps(payload), encoding="utf-8")
    report = verify_cube(cells, [first, second])
    assert report["missing_count"] == 1
    assert report["duplicate_count"] == 1
    assert not report["valid"]


def test_cube_verifier_rejects_result_missing_core_forecast_metric(tmp_path):
    cell = primary_speed_cells(datasets=("METR-LA",), models=("dcrnn",))[0]
    payload = {
        "dataset": cell.dataset, "model_kind": cell.model_kind,
        "partition_id": cell.partition_id, "training_seed": cell.training_seed,
        "support_count": cell.support_count, "graph_variant": "observed", "aggregation": "mean",
        "best_epoch": 1, "stopped_epoch": 2,
    }
    payload.update({name: 1.0 for name in PRIMARY_REQUIRED_METRICS})
    del payload["raw_mae_equal"]
    path = tmp_path / "legacy.result.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    report = verify_cube([cell], [path])
    assert report["complete_cells"] == 0
    assert report["malformed_count"] == 1
    assert not report["valid"]