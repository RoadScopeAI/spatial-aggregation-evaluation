from result_claim_gate import (
    build_claim_decisions,
    decide_common_support,
    decide_fixed_target,
    decide_flow_operator,
)


def interval(value, resolved=True):
    width = 0.01
    low, high = value - width, value + width
    if not resolved:
        low, high = min(low, -width), max(high, width)
    return {"estimate": value, "ci_low": low, "ci_high": high}


def fixed_payload(stable=True, heterogeneous=True):
    contexts = [20, 40, 80, 160, 207]
    target_means = {f"s{i}": (0.03 if i % 2 == 0 or not heterogeneous else -0.01) for i in range(8)}
    by_context = {
        str(context): {
            "mean_uplift": 0.02, "ci_low": 0.01, "ci_high": 0.03,
            "target_set_means": target_means, "positive_pair_fraction": 0.7,
        }
        for context in contexts
    }
    trend = interval(0.03, resolved=stable) | {
        "leave_one_target_set_out": [0.03] * 8,
        "leave_one_seed_out": [0.03] * 5,
        "leave_one_context_out": [0.03] * 5,
    }
    return {
        "target_sets": [f"s{i}" for i in range(8)], "training_seeds": list(range(5)),
        "contexts": contexts,
        "contrasts": {name: {"by_context": by_context, "crossed_log_context_trend": trend}
                      for name in ("identity", "shuffled", "graph_off")},
    }


def common_payload(retain=True):
    rows = {}
    for index, support in enumerate((20, 40, 80, 160)):
        effect = 0.03 if retain or index < 2 else -0.01
        ratio = 1.02 if retain or index < 2 else 1.001
        rows[str(support)] = {
            "direct_minus_fine_project_mean": effect,
            "direct_over_fine_project_mean": ratio,
            "ci_low": effect - 0.01 if retain else -0.02,
            "ci_high": effect + 0.01,
            "leave_one_hierarchy_out": [effect] * 3,
            "leave_one_seed_out": [effect] * 5,

        }
    return {"complete_curve_count": 15, "paired_effect_by_support": rows}


def slope(value, stable=True):
    payload = interval(value, resolved=stable)
    sign = 1 if value > 0 else -1
    payload.update({
        "curve_slopes": [value] * 25,
        "leave_one_hierarchy_out": [sign * abs(value)] * 5,
        "leave_one_seed_out": [sign * abs(value)] * 5,
        "leave_one_support_out": [sign * abs(value)] * 5,
    })
    return payload


def flow_payload(stable=True, reversal=True):
    sum_value = -0.2 if reversal else 0.1
    mean_value = 0.2
    return {"metrics": {"raw_mae_equal": {
        "cube_shape": [5, 5, 5],
        "sum_slope": slope(sum_value, stable),
        "mean_slope": slope(mean_value, stable),
        "paired_sum_minus_mean_slope": slope(sum_value - mean_value, stable),
    }}}


def test_fixed_gate_requires_leave_one_factor_stability_and_exposes_heterogeneity():
    accepted = decide_fixed_target(fixed_payload())
    assert accepted["contrasts"]["graph_off"]["trend_resolved"]
    assert accepted["contrasts"]["graph_off"]["target_set_sign_heterogeneity"]
    rejected = decide_fixed_target(fixed_payload(stable=False))
    assert not rejected["contrasts"]["graph_off"]["trend_resolved"]



def test_fixed_gate_rejects_partial_target_set_or_seed_design():
    for key, values in (("target_sets", [f"s{i}" for i in range(5)]),
                        ("training_seeds", [0, 1, 2, 3])):
        payload = fixed_payload()
        payload[key] = values
        try:
            decide_fixed_target(payload)
        except ValueError as exc:
            assert "eight target sets and five declared seeds" in str(exc)
        else:
            raise AssertionError(f"partial fixed-target design admitted after changing {key}")
def test_fixed_gate_treats_declared_numerical_tolerance_as_zero():
    payload = fixed_payload()
    for contrast in payload["contrasts"].values():
        trend = contrast["crossed_log_context_trend"]
        trend.update({
            "estimate": 5e-11, "ci_low": 1e-11, "ci_high": 9e-11,
            "sign_tolerance": 1e-10,
            "leave_one_target_set_out": [5e-11] * 8,
            "leave_one_seed_out": [5e-11] * 5,
            "leave_one_context_out": [5e-11] * 5,
        })
    decision = decide_fixed_target(payload)["contrasts"]["graph_off"]
    assert not decision["trend_resolved"]
    assert decision["trend_direction"] == "flat"

def test_common_gate_demotes_unstable_or_subpercent_effects():
    assert decide_common_support(common_payload(True))["placement"] == "main"
    assert decide_common_support(common_payload(False))["placement"] == "supplementary"

def test_common_gate_demotes_resolved_intervals_with_leave_one_sign_failures():
    payload = common_payload(True)
    for row in payload["paired_effect_by_support"].values():
        row["leave_one_seed_out"][0] = -abs(row["direct_minus_fine_project_mean"])
    decision = decide_common_support(payload)
    assert decision["placement"] == "supplementary"
    assert decision["resolved_supports"] == 0


def test_common_gate_does_not_count_opposite_direction_practical_effects():
    payload = common_payload(True)
    rows = list(payload["paired_effect_by_support"].values())
    # Three supports establish a positive dominant direction and have stable
    # intervals, but only one positive support clears the practical threshold.
    # A large opposite-direction support must not make that direction eligible.
    for index, row in enumerate(rows):
        if index < 3:
            effect = 0.02
            ratio = 1.02 if index == 0 else 1.005
            row.update({
                "direct_minus_fine_project_mean": effect,
                "direct_over_fine_project_mean": ratio,
                "ci_low": 0.01,
                "ci_high": 0.03,
                "leave_one_hierarchy_out": [effect] * 3,
                "leave_one_seed_out": [effect] * 5,
            })
        else:
            row.update({
                "direct_minus_fine_project_mean": -0.03,
                "direct_over_fine_project_mean": 0.95,
                "ci_low": -0.04,
                "ci_high": -0.02,
                "leave_one_hierarchy_out": [-0.03] * 3,
                "leave_one_seed_out": [-0.03] * 5,
            })
    decision = decide_common_support(payload)
    assert decision["dominant_direction"] == "fine-then-project_better"
    assert decision["same_direction_supports"] == 3
    assert decision["resolved_supports"] == 3
    assert decision["practical_supports"] == 1
    assert decision["placement"] == "supplementary"

def test_flow_gate_separates_operator_difference_from_sign_reversal():
    accepted = decide_flow_operator(flow_payload(True, True))
    assert accepted["operator_difference_supported"] and accepted["sign_reversal_supported"]
    same_sign = decide_flow_operator(flow_payload(True, False))
    assert same_sign["operator_difference_supported"] and not same_sign["sign_reversal_supported"]
    unstable = decide_flow_operator(flow_payload(False, True))
    assert unstable["placement"] == "supplementary"


def test_combined_gate_requires_all_declared_families():
    result = build_claim_decisions(
        {f"f{i}": fixed_payload() for i in range(4)}, flow_payload(),
        {f"c{i}": common_payload() for i in range(2)},
    )
    assert result["policy_version"] == "aaai_revision_predeclared_v1"
    assert result["policy"]["common_support"]["minimum_absolute_ratio_shift"] == 0.01
    assert result["policy"]["common_support"]["practical_supports_must_match_dominant_direction"]
    assert result["policy"]["common_support"]["requires_hierarchy_seed_leave_one_sign_stability"]
    assert result["policy"]["flow_operator"]["minimum_paired_curve_sign_fraction"] == 0.80

def test_fixed_gate_is_direction_symmetric_for_stable_negative_trends():
    payload = fixed_payload()
    for contrast in payload["contrasts"].values():
        contrast["crossed_log_context_trend"] = interval(-0.03) | {
            "leave_one_target_set_out": [-0.03] * 8,
            "leave_one_seed_out": [-0.03] * 5,
            "leave_one_context_out": [-0.03] * 5,
        }
    decision = decide_fixed_target(payload)["contrasts"]["graph_off"]
    assert decision["trend_resolved"]
    assert decision["trend_direction"] == "decreasing"
    assert "negative" in decision["allowed_claim"]


def test_fixed_gate_rejects_one_leave_one_sign_failure_despite_resolved_interval():
    payload = fixed_payload()
    payload["contrasts"]["graph_off"]["crossed_log_context_trend"]["leave_one_seed_out"][0] = -0.03
    decision = decide_fixed_target(payload)["contrasts"]["graph_off"]
    assert not decision["trend_resolved"]


def test_common_gate_is_direction_symmetric_for_direct_coarse_advantage():
    payload = common_payload(True)
    fine_project = decide_common_support(payload)
    assert fine_project["placement"] == "main"
    assert fine_project["dominant_direction"] == "fine-then-project_better"

    for row in payload["paired_effect_by_support"].values():
        row.update({
            "direct_minus_fine_project_mean": -0.03,
            "direct_over_fine_project_mean": 0.98,
            "ci_low": -0.04,
            "ci_high": -0.02,
            "leave_one_hierarchy_out": [-0.03] * 3,
            "leave_one_seed_out": [-0.03] * 5,

        })
    decision = decide_common_support(payload)
    assert decision["placement"] == "main"
    assert decision["dominant_direction"] == "direct-coarse_better"


def test_flow_gate_accepts_stable_positive_paired_difference_symmetrically():
    payload = flow_payload(True, True)
    raw = payload["metrics"]["raw_mae_equal"]
    raw["sum_slope"] = slope(0.3)
    raw["mean_slope"] = slope(0.1)
    raw["paired_sum_minus_mean_slope"] = slope(0.2)
    decision = decide_flow_operator(payload)
    assert decision["operator_difference_supported"]
    assert decision["placement"] == "main"
    assert not decision["sign_reversal_supported"]


def test_flow_gate_enforces_curve_sign_fraction_boundary_and_leave_one_stability():
    accepted = flow_payload(True, True)
    paired = accepted["metrics"]["raw_mae_equal"]["paired_sum_minus_mean_slope"]
    paired["curve_slopes"] = [-0.4] * 20 + [0.4] * 5
    assert decide_flow_operator(accepted)["operator_difference_supported"]

    below = flow_payload(True, True)
    paired = below["metrics"]["raw_mae_equal"]["paired_sum_minus_mean_slope"]
    paired["curve_slopes"] = [-0.4] * 19 + [0.4] * 6
    assert not decide_flow_operator(below)["operator_difference_supported"]

    unstable = flow_payload(True, True)
    unstable["metrics"]["raw_mae_equal"]["paired_sum_minus_mean_slope"]["leave_one_support_out"][0] = 0.4
    assert not decide_flow_operator(unstable)["operator_difference_supported"]

def test_common_gate_requires_exact_curve_count():
    payload = common_payload(True)
    payload["complete_curve_count"] = 16
    try:
        decide_common_support(payload)
    except ValueError as exc:
        assert "exactly 15" in str(exc)
    else:
        raise AssertionError("extra common-support curve must be rejected")
