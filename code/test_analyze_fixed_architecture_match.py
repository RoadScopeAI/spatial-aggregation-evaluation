from analyze_fixed_architecture_match import VARIANTS, audit_records


def records(parameter_override=None):
    rows = []
    for variant in sorted(VARIANTS):
        rows.append({
            "dataset": "METR-LA", "model_kind": "dcrnn",
            "target_set_id": "stratified_00", "training_seed": 0,
            "context_nodes": 207, "graph_variant": variant,
            "total_trainable_parameters": 100 if variant != parameter_override else 101,
            "explicit_node_dependent_parameters": 0, "profile_batch_size": 256,
            "target_node_ids": list(range(10)), "context_node_ids": list(range(207)),
            "seed_control_protocol": "explicit_v1", "aggregation": "none_fixed_fine_target",
        })
    return rows


def test_group_parameter_mismatch_is_exposed():
    payload = audit_records(records("shuffled"), target_set_count=1)
    assert payload["mismatch_count"] == 1
    mismatch = payload["mismatch_groups"][0]
    assert mismatch["total_trainable_parameters"] == [100, 101]
    assert not payload["valid"]


def test_complete_group_has_no_pair_mismatch_even_if_global_matrix_is_partial():
    payload = audit_records(records(), target_set_count=1)
    assert payload["mismatch_count"] == 0
    assert payload["duplicate_count"] == 0
    assert payload["paired_group_count"] == 1
    assert not payload["valid"]  # final validity also requires all four registered families and 25 groups each


def test_missing_parameter_metadata_is_rejected_even_when_variants_match():
    rows = records()
    for row in rows:
        row["total_trainable_parameters"] = -1
    payload = audit_records(rows, target_set_count=1)
    assert payload["mismatch_count"] == 0
    assert payload["invalid_metadata_count"] == 1
    assert not payload["valid"]

def test_selected_complete_family_can_be_audited_before_global_completion():
    rows = []
    for seed in range(5):
        for context in (20, 40, 80, 160, 207):
            for variant in sorted(VARIANTS):
                rows.append({
                    "dataset": "METR-LA", "model_kind": "dcrnn",
                    "target_set_id": "stratified_00", "training_seed": seed,
                    "context_nodes": context, "graph_variant": variant,
                    "total_trainable_parameters": 100,
                    "explicit_node_dependent_parameters": 0,
                    "profile_batch_size": 256,
                    "target_node_ids": list(range(10)), "context_node_ids": list(range(context)),
                    "seed_control_protocol": "explicit_v1", "aggregation": "none_fixed_fine_target",
                })
    payload = audit_records(
        rows, target_set_count=1, expected_families={"metr_la_dcrnn"}
    )
    assert payload["valid"]
    assert payload["cell_count"] == 100
    assert payload["paired_group_count"] == 25

def test_context_node_mismatch_is_rejected_within_paired_group():
    rows = records()
    for row in rows:
        if row["graph_variant"] == "shuffled":
            row["context_node_ids"] = list(range(206)) + [999]
    payload = audit_records(rows, target_set_count=1)
    assert payload["mismatch_count"] == 1
    assert payload["invalid_metadata_count"] == 1
    assert not payload["valid"]


def test_missing_seed_protocol_is_rejected():
    rows = records()
    rows[0]["seed_control_protocol"] = ""
    payload = audit_records(rows, target_set_count=1)
    assert payload["mismatch_count"] == 1
    assert payload["invalid_metadata_count"] == 1
    assert not payload["valid"]
