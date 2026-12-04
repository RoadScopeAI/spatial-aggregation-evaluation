import json

from analyze_resource_audit import summarize_resource_audit


def _audit(support, params, density):
    return {
        "support_id": f"k{support}",
        "parameters": {"total_trainable_parameters": params, "explicit_node_dependent_parameters": support},
        "profile": {"forward_flops": support * 2, "forward_wall_time_sec": .1, "peak_cuda_memory_bytes": 123},
        "graph": {"density_without_diagonal": density, "mean_nonzero_degree": 3, "largest_component_diameter": 4},
        "best_epoch": 2, "stopped_epoch": 3, "train_wall_time_sec": 1.2, "train_validation_gap": .02,
    }


def test_resource_audit_groups_declared_sidecars_by_support(tmp_path):
    for support, params, density in ((20, 100, .2), (40, 200, .1)):
        stem = f"toy_nested_dcrnn_observed_k{support}_seed0"
        result = {
            "dataset": "toy", "support_count": support, "partition_id": "nested", "training_seed": 0,
            "model_kind": "dcrnn", "graph_variant": "observed", "raw_mae_equal": 1.,
            "persistence_relative_mae": .5,
        }
        (tmp_path / f"{stem}.result.json").write_text(json.dumps(result))
        (tmp_path / f"{stem}.audit.json").write_text(json.dumps(_audit(support, params, density)))
    payload = summarize_resource_audit(tmp_path, model="dcrnn")
    assert payload["source_result_count"] == 2
    assert payload["support_audit"]["20"]["audit"]["total_trainable_parameters"]["mean"] == 100.
    assert payload["support_audit"]["40"]["audit"]["graph_density_without_diagonal"]["mean"] == .1

def test_resource_audit_marks_legacy_missing_fields_as_not_recorded(tmp_path):
    support = 20
    stem = "toy_nested_dcrnn_observed_k20_seed0"
    result = {
        "dataset": "toy", "support_count": support, "partition_id": "nested", "training_seed": 0,
        "model_kind": "dcrnn", "graph_variant": "observed", "raw_mae_equal": 1.,
        "persistence_relative_mae": .5,
    }
    audit = _audit(support, 100, .2)
    del audit["graph"]["largest_component_diameter"]
    (tmp_path / f"{stem}.result.json").write_text(json.dumps(result))
    (tmp_path / f"{stem}.audit.json").write_text(json.dumps(audit))
    payload = summarize_resource_audit(tmp_path, model="dcrnn")
    assert payload["support_audit"]["20"]["audit"]["graph_largest_component_diameter"] == {"n": 0, "status": "not_recorded"}

def test_resource_audit_filters_to_exact_manifest_keys(tmp_path):
    for seed in (0, 1):
        stem = f"toy_nested_dcrnn_observed_k20_seed{seed}"
        result = {
            "dataset": "toy", "support_count": 20, "partition_id": "nested", "training_seed": seed,
            "model_kind": "dcrnn", "graph_variant": "observed", "raw_mae_equal": 1.,
            "persistence_relative_mae": .5,
        }
        (tmp_path / f"{stem}.result.json").write_text(json.dumps(result))
        (tmp_path / f"{stem}.audit.json").write_text(json.dumps(_audit(20, 100 + seed, .2)))
    payload = summarize_resource_audit(
        tmp_path, model="dcrnn", allowed_run_keys={("nested", 0, 20)},
    )
    assert payload["source_result_count"] == 1
    assert payload["support_audit"]["20"]["audit"]["total_trainable_parameters"]["mean"] == 100.
