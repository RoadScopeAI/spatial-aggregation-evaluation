import json

from revision_artifact_verifier import (
    CommonSupportCell,
    FixedTargetCell,
    FlowCell,
    common_support_cells,
    fixed_target_cells,
    flow_cells,
    verify_family,
)


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _resource_audit(nodes, *, best_epoch=None, stopped_epoch=None):
    payload = {
        "parameters": {"total_trainable_parameters": 10, "explicit_node_dependent_parameters": 0},
        "graph": {
            "nodes": nodes, "largest_component_diameter": 4,
            "density_without_diagonal": 0.1, "mean_nonzero_degree": 2.0,
        },
        "train_wall_time_sec": 1.0,
        "profile": {
            "profile_batch_size": 1, "forward_flops": 10,
            "forward_wall_time_sec": 0.1, "peak_cuda_memory_bytes": 0,
        },
    }
    if best_epoch is not None:
        payload["best_epoch"] = best_epoch
    if stopped_epoch is not None:
        payload["stopped_epoch"] = stopped_epoch
    return payload


def test_manifest_sizes_and_uniqueness():
    fixed = fixed_target_cells(8)
    flow = flow_cells()
    common = common_support_cells()
    assert len(fixed) == 3200
    assert len(flow) == 250
    assert len(common) == 120
    assert len({cell.stem for cell in fixed}) == len(fixed)
    assert len({(cell.aggregation, cell.stem) for cell in flow}) == len(flow)
    assert len({(cell.dataset, cell.stem) for cell in common}) == len(common)


def test_fixed_verifier_requires_companions_manifest_and_sidecar_match(tmp_path):
    cell = FixedTargetCell("METR-LA", "dcrnn", "stratified_00", 0, 207, "observed")
    directory = tmp_path / "revision_fixed_target_metr_la_dcrnn"
    result = {
        "dataset": "METR-LA", "model_kind": "dcrnn", "target_set_id": "stratified_00",
        "training_seed": 0, "context_nodes": 207, "graph_variant": "observed",
        "aggregation": "none_fixed_fine_target", "seed_control_protocol": "explicit_v1",
        "target_node_ids": list(range(10)), "context_node_ids": list(range(207)),
        "fixed_target_raw_mae_mph": 1.25, "best_epoch": 2, "stopped_epoch": 3,
    }
    history = {
        "best_epoch": 2, "stopped_epoch": 3,
        "train_loss": [1.3, 1.2, 1.0],
        "validation_loss": [1.4, 1.3, 1.1],
    }
    audit = _resource_audit(207, best_epoch=2, stopped_epoch=3)
    manifest = {
        "dataset": "METR-LA",
        "target_sets": [{"target_set_id": "stratified_00", "node_indices": list(range(10))}],
    }
    _write(tmp_path / "revision_manifests" / "metr_la_target_sets.json", manifest)
    _write(directory / f"{cell.stem}.result.json", result)
    _write(directory / f"{cell.stem}.history.json", history)
    _write(directory / f"{cell.stem}.audit.json", audit)
    report = verify_family("fixed", tmp_path, [cell])
    assert report["valid"] and report["complete_cells"] == 1

    history["best_epoch"] = 1
    _write(directory / f"{cell.stem}.history.json", history)
    report = verify_family("fixed", tmp_path, [cell])
    assert not report["valid"] and report["malformed_count"] == 1

    history["best_epoch"] = 2
    _write(directory / f"{cell.stem}.history.json", history)
    audit["profile"]["forward_flops"] = -1
    _write(directory / f"{cell.stem}.audit.json", audit)
    report = verify_family("fixed", tmp_path, [cell])
    assert not report["valid"] and report["malformed_count"] == 1

    audit["profile"]["forward_flops"] = 10
    _write(directory / f"{cell.stem}.audit.json", audit)
    (directory / f"{cell.stem}.audit.json").unlink()
    report = verify_family("fixed", tmp_path, [cell])
    assert not report["valid"] and report["missing_count"] == 1


def test_fixed_verifier_rejects_unexpected_artifacts(tmp_path):
    cell = FixedTargetCell("METR-LA", "dcrnn", "stratified_00", 0, 207, "observed")
    directory = tmp_path / "revision_fixed_target_metr_la_dcrnn"
    _write(tmp_path / "revision_manifests" / "metr_la_target_sets.json", {
        "dataset": "METR-LA",
        "target_sets": [{"target_set_id": "stratified_00", "node_indices": list(range(10))}],
    })
    _write(directory / "stale.result.json", {"stale": True})
    report = verify_family("fixed", tmp_path, [cell])
    assert not report["valid"] and report["unexpected_count"] == 1

def test_flow_verifier_rejects_operator_mismatch(tmp_path):
    cell = FlowCell("sum", 0, 0, 307)
    directory = tmp_path / "verified_pems04_flow_sum"
    payload = {
        "dataset": "PeMS04-Flow", "model_kind": "dcrnn", "partition_id": cell.partition_id,
        "training_seed": 0, "support_count": 307, "graph_variant": "observed", "aggregation": "mean",
    }
    for suffix in ("result", "history", "audit"):
        _write(directory / f"{cell.stem}.{suffix}.json", payload)
    report = verify_family("flow", tmp_path, [cell])
    assert report["malformed_count"] == 1


def test_common_verifier_checks_target_alignment(tmp_path):
    cell = CommonSupportCell("METR-LA", 0, 0, 20)
    directory = tmp_path / "common_support_metr_la_dcrnn"
    payload = {
        "dataset": "METR-LA", "model_kind": "dcrnn", "partition_id": cell.partition_id,
        "training_seed": 0, "fine_support_count": 207, "coarse_support_count": 20,
        "aggregation": "mean", "fine_projection_target_max_abs_difference": 0.0,
        "direct_coarse_mae_equal": 1.2, "direct_coarse_mae_size_weighted": 1.1,
        "fine_then_project_mae_equal": 1.0, "fine_then_project_mae_size_weighted": 0.9,
        "direct_minus_fine_project_equal": 0.2,
        "comparison_target_semantics": "identical_direct_coarse_raw_unit_target",
        "comparison_mask_semantics": "identical_direct_coarse_all_contributors_observed_mask",
        "reported_weightings": ["equal_coarse_cell", "fine_sensor_count"],
        "test_window_count": 10, "observed_target_count": 100,
    }
    _write(directory / f"{cell.stem}.common_support.result.json", payload)
    history = {
        "best_epoch": 1, "stopped_epoch": 2,
        "train_loss": [1.2, 1.0], "validation_loss": [1.3, 1.1],
    }
    audit = _resource_audit(20)
    _write(directory / f"{cell.stem}.direct.history.json", history)
    _write(directory / f"{cell.stem}.direct.audit.json", audit)
    fine_stem = "METR-LA_nested_agglomerative_j0.000_h0_dcrnn_fine207_seed0"
    _write(directory / f"{fine_stem}.history.json", history)
    _write(directory / f"{fine_stem}.audit.json", audit)
    report = verify_family("common", tmp_path, [cell])
    assert report["valid"]
    payload["fine_projection_target_max_abs_difference"] = 1e-2
    _write(directory / f"{cell.stem}.common_support.result.json", payload)
    report = verify_family("common", tmp_path, [cell])
    assert report["malformed_count"] == 1
