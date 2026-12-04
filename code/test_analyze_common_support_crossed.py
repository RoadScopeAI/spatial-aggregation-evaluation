import pytest

from analyze_common_support_crossed import analyze


def _rows():
    rows = []
    for hierarchy_index in range(3):
        partition = f"h{hierarchy_index}"
        for seed in range(5):
            for support in (20, 40, 80, 160):
                projected = support ** (0.20 + 0.001 * hierarchy_index + 0.001 * seed)
                rows.append({
                    "partition_id": partition,
                    "training_seed": seed,
                    "coarse_support_count": support,
                    "direct_coarse_mae_equal": projected * support ** 0.03,
                    "fine_then_project_mae_equal": projected,
                    "fine_projection_target_max_abs_difference": 0.0,
                    "comparison_target_semantics": "identical_direct_coarse_raw_unit_target",
                    "comparison_mask_semantics": "identical_direct_coarse_all_contributors_observed_mask",
                    "reported_weightings": ["equal_coarse_cell", "fine_sensor_count"],
                    "test_window_count": 10,
                    "observed_target_count": 100,
                })
    return rows


def test_crossed_common_support_exports_15_curves_and_paired_effects():
    payload = analyze(
        _rows(), [20, 40, 80, 160], ["h0", "h1", "h2"], list(range(5)),
        n_bootstrap=100, random_seed=2,
    )
    assert payload["complete_curve_count"] == 15
    assert payload["n_bootstrap"] == 100
    assert payload["random_seed"] == 2
    assert "direct-coarse MAE / fine-then-project MAE" in (
        payload["estimand_definitions"]["paired_ratio_slope"]
    )
    expected_pairs = {(f"h{hierarchy_index}", seed) for hierarchy_index in range(3) for seed in range(5)}
    for key in ("direct_coarse_slope", "fine_then_project_slope", "paired_ratio_slope"):
        assert len(payload[key]["curve_slopes"]) == 15
        assert len(payload[key]["curve_records"]) == 15
        assert {
            (row["partition_id"], row["training_seed"])
            for row in payload[key]["curve_records"]
        } == expected_pairs
    assert payload["paired_ratio_slope"]["estimate"] == pytest.approx(0.03)
    for support in ("20", "40", "80", "160"):
        assert len(payload["paired_effect_by_support"][support]["paired_values"]) == 15
        assert len(payload["paired_effect_by_support"][support]["paired_records"]) == 15
        assert len(payload["paired_effect_by_support"][support]["leave_one_hierarchy_out"]) == 3
        assert len(payload["paired_effect_by_support"][support]["leave_one_seed_out"]) == 5
        assert {
            (row["partition_id"], row["training_seed"])
            for row in payload["paired_effect_by_support"][support]["paired_records"]
        } == expected_pairs

def test_crossed_common_support_rejects_incomplete_cube():
    with pytest.raises(ValueError, match="incomplete common-support cube"):
        analyze(_rows()[:-1], [20, 40, 80, 160], ["h0", "h1", "h2"], list(range(5)), n_bootstrap=10)


def test_crossed_common_support_rejects_target_misalignment():
    rows = _rows()
    rows[0]["fine_projection_target_max_abs_difference"] = 0.1
    with pytest.raises(ValueError, match="target alignment failed"):
        analyze(rows, [20, 40, 80, 160], ["h0", "h1", "h2"], list(range(5)), n_bootstrap=10)

def test_crossed_common_support_rejects_unexpected_cell():
    rows = _rows()
    rows.append({**rows[0], "partition_id": "legacy", "training_seed": 99})
    with pytest.raises(ValueError, match="unexpected common-support cells"):
        analyze(rows, [20, 40, 80, 160], ["h0", "h1", "h2"], list(range(5)), n_bootstrap=10)
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("comparison_target_semantics", "different_target", "target semantics contract failed"),
        ("comparison_mask_semantics", "different_mask", "mask semantics contract failed"),
        ("reported_weightings", ["equal_coarse_cell"], "weighting contract failed"),
        ("observed_target_count", 0, "evaluation population contract failed"),
    ],
)
def test_crossed_common_support_rejects_semantic_contract_violations(field, value, message):
    rows = _rows()
    rows[0][field] = value
    with pytest.raises(ValueError, match=message):
        analyze(rows, [20, 40, 80, 160], ["h0", "h1", "h2"], list(range(5)), n_bootstrap=10)

def test_common_support_analysis_is_exactly_repeatable_for_declared_seed():
    kwargs = {
        "n_bootstrap": 250,
        "random_seed": 67,
    }
    first = analyze(_rows(), [20, 40, 80, 160], ["h0", "h1", "h2"], list(range(5)), **kwargs)
    second = analyze(_rows(), [20, 40, 80, 160], ["h0", "h1", "h2"], list(range(5)), **kwargs)
    assert first == second
    assert first["random_seed"] == 67