"""Predeclared result-to-claim decisions for the AAAI revision.

The gate converts verified analysis payloads into allowed claim templates.  It
is intentionally direction agnostic: null, negative, or heterogeneous results
remain reportable, but they cannot be promoted through post-hoc wording.
"""

from __future__ import annotations

import math


COMMON_DIRECTION_FRACTION = 0.75
COMMON_MIN_PRACTICAL_SUPPORTS = 2
COMMON_MIN_RESOLVED_SUPPORTS = 2
COMMON_PRACTICAL_RATIO_SHIFT = 0.01
FLOW_MIN_CURVE_SIGN_FRACTION = 0.80


def _sign(value: float, tolerance: float = 1e-12) -> int:
    return 1 if value > tolerance else -1 if value < -tolerance else 0


def _ci_sign(payload: dict) -> int:
    low = float(payload["ci_low"])
    high = float(payload["ci_high"])
    return 1 if low > 0 else -1 if high < 0 else 0


def _all_have_sign(values, expected: int, tolerance: float = 1e-12) -> bool:
    values = list(values)
    return bool(values) and all(_sign(float(value), tolerance) == expected for value in values)


def decide_fixed_target(payload: dict) -> dict:
    if len(payload.get("target_sets", [])) != 8 or payload.get("training_seeds") != [0, 1, 2, 3, 4]:
        raise ValueError("fixed-target claim gate requires eight target sets and five declared seeds")
    contexts = sorted(int(value) for value in payload["contexts"])
    if len(contexts) != 5:
        raise ValueError("fixed-target claim gate requires five contexts")
    decisions = {}
    for variant in ("identity", "shuffled", "graph_off"):
        contrast = payload["contrasts"][variant]
        trend = contrast["crossed_log_context_trend"]
        trend_tolerance = float(trend.get("sign_tolerance", 1e-10))
        trend_sign = _sign(float(trend["estimate"]), trend_tolerance)
        trend_resolved = (
            trend_sign != 0
            and _ci_sign(trend) == trend_sign
            and _all_have_sign(trend["leave_one_target_set_out"], trend_sign, trend_tolerance)
            and _all_have_sign(trend["leave_one_seed_out"], trend_sign, trend_tolerance)
            and _all_have_sign(trend["leave_one_context_out"], trend_sign, trend_tolerance)
        )
        full = contrast["by_context"][str(contexts[-1])]
        target_means = [float(value) for value in full["target_set_means"].values()]
        target_signs = {_sign(value) for value in target_means} - {0}
        decisions[variant] = {
            "main_result": True,
            "trend_resolved": trend_resolved,
            "trend_direction": "increasing" if trend_sign > 0 else "decreasing" if trend_sign < 0 else "flat",
            "target_set_sign_heterogeneity": len(target_signs) > 1,
            "full_context_mean_uplift": float(full["mean_uplift"]),
            "full_context_ci": [float(full["ci_low"]), float(full["ci_high"])],
            "full_context_positive_pair_fraction": float(full["positive_pair_fraction"]),
            "allowed_claim": (
                f"Observed-graph uplift has a leave-one-factor-stable {('positive' if trend_sign > 0 else 'negative')} "
                "log-context trend in the evaluated settings."
                if trend_resolved
                else "The evaluated fixed-target controls provide no evidence of a leave-one-factor-stable directional log-context trend."
            ),
        }
    return {
        "placement": "main",
        "claim_boundary": "Report exact observed-graph contrasts; never call them a universal graph-value bound.",
        "contrasts": decisions,
    }


def decide_common_support(payload: dict) -> dict:
    if int(payload.get("complete_curve_count", 0)) != 15:
        raise ValueError("common-support claim gate requires exactly 15 complete hierarchy-seed curves")
    effects = [
        row for _, row in sorted(
            payload["paired_effect_by_support"].items(), key=lambda item: int(item[0])
        )
    ]
    if len(effects) < 4:
        raise ValueError("common-support claim gate requires at least four reporting supports")
    signs = [_sign(float(row["direct_minus_fine_project_mean"])) for row in effects]
    positive = signs.count(1)
    negative = signs.count(-1)
    dominant = 1 if positive >= negative else -1
    direction_count = sum(sign == dominant for sign in signs)
    practical_count = sum(
        sign == dominant
        and abs(float(row["direct_over_fine_project_mean"]) - 1.0) >= COMMON_PRACTICAL_RATIO_SHIFT
        for sign, row in zip(signs, effects)
    )
    resolved_count = sum(
        _ci_sign(row) == dominant
        and _all_have_sign(row.get("leave_one_hierarchy_out", []), dominant)
        and _all_have_sign(row.get("leave_one_seed_out", []), dominant)
        for row in effects
    )
    direction_required = math.ceil(COMMON_DIRECTION_FRACTION * len(effects))
    retain = (
        direction_count >= direction_required
        and practical_count >= COMMON_MIN_PRACTICAL_SUPPORTS
        and resolved_count >= COMMON_MIN_RESOLVED_SUPPORTS
    )
    return {
        "placement": "main" if retain else "supplementary",
        "dominant_direction": "fine-then-project_better" if dominant > 0 else "direct-coarse_better",
        "same_direction_supports": direction_count,
        "required_same_direction_supports": direction_required,
        "practical_supports": practical_count,
        "resolved_supports": resolved_count,
        "thresholds": {
            "minimum_absolute_ratio_shift": COMMON_PRACTICAL_RATIO_SHIFT,
            "practical_supports_must_match_dominant_direction": True,
            "minimum_practical_supports": COMMON_MIN_PRACTICAL_SUPPORTS,
            "minimum_ci_resolved_supports": COMMON_MIN_RESOLVED_SUPPORTS,
            "requires_hierarchy_seed_leave_one_sign_stability": True,
        },
        "allowed_claim": (
            "A replicated representation contrast is directionally stable and practically detectable on the common reporting support."
            if retain
            else "The common-support comparison is an exploratory sensitivity without a stable directional main-text claim."
        ),
        "claim_boundary": "The contrast does not identify why representations differ without matched compute and capacity.",
    }


def decide_flow_operator(payload: dict) -> dict:
    raw = payload["metrics"]["raw_mae_equal"]
    if raw.get("cube_shape") != [5, 5, 5]:
        raise ValueError("flow claim gate requires a matched 5x5x5 operator cube")
    paired = raw["paired_sum_minus_mean_slope"]
    paired_sign = _sign(float(paired["estimate"]))
    curves = [float(value) for value in paired["curve_slopes"]]
    curve_fraction = (
        sum(_sign(value) == paired_sign for value in curves) / len(curves)
        if paired_sign and curves else 0.0
    )
    stable_operator_difference = (
        paired_sign != 0
        and _ci_sign(paired) == paired_sign
        and curve_fraction >= FLOW_MIN_CURVE_SIGN_FRACTION
        and _all_have_sign(paired["leave_one_hierarchy_out"], paired_sign)
        and _all_have_sign(paired["leave_one_seed_out"], paired_sign)
        and _all_have_sign(paired["leave_one_support_out"], paired_sign)
    )
    sum_slope = raw["sum_slope"]
    mean_slope = raw["mean_slope"]
    sum_sign = _sign(float(sum_slope["estimate"]))
    mean_sign = _sign(float(mean_slope["estimate"]))
    sign_reversal = (
        stable_operator_difference
        and sum_sign * mean_sign == -1
        and _ci_sign(sum_slope) == sum_sign
        and _ci_sign(mean_slope) == mean_sign
        and _all_have_sign(sum_slope["leave_one_hierarchy_out"], sum_sign)
        and _all_have_sign(sum_slope["leave_one_seed_out"], sum_sign)
        and _all_have_sign(sum_slope["leave_one_support_out"], sum_sign)
        and _all_have_sign(mean_slope["leave_one_hierarchy_out"], mean_sign)
        and _all_have_sign(mean_slope["leave_one_seed_out"], mean_sign)
        and _all_have_sign(mean_slope["leave_one_support_out"], mean_sign)
    )
    return {
        "placement": "main" if stable_operator_difference else "supplementary",
        "operator_difference_supported": stable_operator_difference,
        "sign_reversal_supported": sign_reversal,
        "paired_curve_sign_fraction": curve_fraction,
        "minimum_curve_sign_fraction": FLOW_MIN_CURVE_SIGN_FRACTION,
        "allowed_claim": (
            "Matched detector-total and mean detector-flow targets yield a stable operator-dependent slope difference."
            if stable_operator_difference
            else "The matched flow experiment does not support a stable directional operator claim."
        ),
        "claim_boundary": "Neither target is a deduplicated conservation-aware regional inflow.",
    }


def build_claim_decisions(
    fixed_payloads: dict[str, dict], flow_payload: dict, common_payloads: dict[str, dict]
) -> dict:
    if len(fixed_payloads) != 4 or len(common_payloads) != 2:
        raise ValueError("claim gate requires four fixed-target and two common-support families")
    return {
        "policy_version": "aaai_revision_predeclared_v1",
        "policy": {
            "fixed_directional_log_context_trend": "crossed CI and all target-set/seed/context leave-one estimates retain one direction",
            "flow_operator": {
                "minimum_paired_curve_sign_fraction": FLOW_MIN_CURVE_SIGN_FRACTION,
                "requires_resolved_paired_interval": True,
                "requires_hierarchy_seed_support_leave_one_sign_stability": True,
            },
            "common_support": {
                "minimum_direction_fraction": COMMON_DIRECTION_FRACTION,
                "minimum_practical_supports": COMMON_MIN_PRACTICAL_SUPPORTS,
                "minimum_resolved_supports": COMMON_MIN_RESOLVED_SUPPORTS,
                "minimum_absolute_ratio_shift": COMMON_PRACTICAL_RATIO_SHIFT,
                "practical_supports_must_match_dominant_direction": True,
                "requires_hierarchy_seed_leave_one_sign_stability": True,
            },
        },
        "fixed_target": {key: decide_fixed_target(value) for key, value in fixed_payloads.items()},
        "flow_operator": decide_flow_operator(flow_payload),
        "common_support": {key: decide_common_support(value) for key, value in common_payloads.items()},
    }
