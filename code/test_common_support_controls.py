import numpy as np

from common_support_controls import paired_common_support_result, project_fine_prediction_to_support


def test_projection_respects_declared_mean_operator_and_permuted_singletons():
    # Fine support cells are sorted by cluster label, not assumed to be native-node ordered.
    source_labels = np.array([2, 0, 1])
    target_labels = np.array([0, 0, 1])
    values = np.array([[[3., 10., 1.]]])  # source-label order 0, 1, 2
    projected = project_fine_prediction_to_support(values, source_labels, target_labels, "mean")
    assert np.allclose(projected, [[[2., 10.]]])


def test_common_support_comparison_is_directional_and_target_aligned():
    source_labels = np.array([2, 0, 1])
    coarse_labels = np.array([0, 0, 1])
    fine_target = np.array([[[3., 10., 1.]]])
    fine_prediction = np.array([[[4., 11., 2.]]])
    coarse_target = np.array([[[2., 10.]]])
    direct_prediction = np.array([[[3., 12.]]])
    result = paired_common_support_result(
        dataset="toy", partition_id="h0", training_seed=0, model_kind="dcrnn", aggregation="mean",
        fine_prediction=fine_prediction, fine_target=fine_target,
        direct_coarse_prediction=direct_prediction, direct_coarse_target=coarse_target,
        coarse_target_observed=np.ones_like(coarse_target, dtype=bool), fine_labels=source_labels,
        coarse_labels=coarse_labels, cluster_sizes=np.array([2., 1.]),
    )
    assert result.fine_projection_target_max_abs_difference == 0.
    assert result.direct_coarse_mae_equal > result.fine_then_project_mae_equal
    assert result.direct_minus_fine_project_equal > 0.
    assert result.comparison_target_semantics == "identical_direct_coarse_raw_unit_target"
    assert result.comparison_mask_semantics == "identical_direct_coarse_all_contributors_observed_mask"
    assert result.reported_weightings == ("equal_coarse_cell", "fine_sensor_count")
    assert result.test_window_count == 1
    assert result.observed_target_count == 2


def test_common_support_rejects_misaligned_targets():
    try:
        paired_common_support_result(
            dataset="toy", partition_id="h0", training_seed=0, model_kind="dcrnn", aggregation="mean",
            fine_prediction=np.ones((1, 1, 2)), fine_target=np.ones((1, 1, 2)),
            direct_coarse_prediction=np.ones((1, 1, 1)), direct_coarse_target=np.zeros((1, 1, 1)),
            coarse_target_observed=np.ones((1, 1, 1), dtype=bool), fine_labels=np.array([0, 1]),
            coarse_labels=np.array([0, 0]), cluster_sizes=np.array([2.]),
        )
    except ValueError as exc:
        assert "misaligned" in str(exc)
    else:
        raise AssertionError("expected target mismatch to fail")

def test_common_support_uses_one_mask_for_both_models_and_distinct_weights():
    fine_labels = np.array([0, 1, 2])
    coarse_labels = np.array([0, 0, 1])
    fine_target = np.array([[[1., 3., 10.]], [[1., 3., 10.]]])
    fine_prediction = np.array([[[3., 3., 12.]], [[3., 3., 100.]]])
    direct_target = np.array([[[2., 10.]], [[2., 10.]]])
    direct_prediction = np.array([[[4., 11.]], [[4., 200.]]])
    observed = np.array([[[True, True]], [[True, False]]])

    result = paired_common_support_result(
        dataset="toy", partition_id="h0", training_seed=0, model_kind="dcrnn",
        aggregation="mean", fine_prediction=fine_prediction, fine_target=fine_target,
        direct_coarse_prediction=direct_prediction, direct_coarse_target=direct_target,
        coarse_target_observed=observed, fine_labels=fine_labels,
        coarse_labels=coarse_labels, cluster_sizes=np.array([2., 1.]),
    )

    np.testing.assert_allclose(result.direct_coarse_mae_equal, 5 / 3)
    np.testing.assert_allclose(result.fine_then_project_mae_equal, 4 / 3)
    np.testing.assert_allclose(result.direct_coarse_mae_size_weighted, 9 / 5)
    np.testing.assert_allclose(result.fine_then_project_mae_size_weighted, 6 / 5)
    assert result.test_window_count == 2
    assert result.observed_target_count == 3
