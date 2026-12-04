import numpy as np

from clean_support_pipeline import hierarchy_labels_from_children
from hierarchical_inference import (
    hierarchical_slope_inference,
    is_nested_partition,
    leave_one_support_out_slopes,
    log_log_slope,
    paired_slope_difference,
    nested_agglomerative_supports,
)


def test_hierarchy_labels_are_nested_for_all_requested_cuts():
    children = np.array([[0, 1], [2, 3], [4, 5]])
    supports = hierarchy_labels_from_children(4, children, [1, 2, 4])
    for coarse, fine in ((1, 2), (2, 4)):
        assert is_nested_partition(supports[coarse], supports[fine])


def test_log_slope_and_leave_one_out_are_stable_for_exact_power_curve():
    counts = np.array([10, 20, 40, 80, 160])
    errors = counts ** .5
    assert np.isclose(log_log_slope(counts, errors), .5)
    assert np.allclose(leave_one_support_out_slopes(counts, errors), .5)


def test_hierarchical_bootstrap_includes_partition_and_seed_axes():
    rng = np.random.default_rng(3)
    counts = np.array([10, 20, 40, 80, 160])
    base = counts ** .3
    cube = base[None, None, :] * np.exp(rng.normal(0, .01, size=(3, 4, len(counts))))
    result = hierarchical_slope_inference(counts, cube, n_bootstrap=200, random_seed=2)
    assert .25 < result.estimate < .35
    assert result.ci_low <= result.estimate <= result.ci_high
    assert result.bootstrap_slopes.shape == (200,)
    assert result.leave_one_out.shape == (5,)


def test_paired_slope_difference_operates_on_paired_ratio():
    counts = np.array([10, 20, 40, 80, 160])
    baseline = np.broadcast_to(counts ** .2, (2, 2, len(counts))).copy()
    graph = baseline * counts[None, None, :] ** -.1
    result = paired_slope_difference(counts, graph, baseline, n_bootstrap=100, random_seed=1)
    assert np.isclose(result.estimate, -.1)



def test_seeded_edge_jitter_preserves_nestedness_and_is_reproducible():
    adjacency = np.array([
        [0., 1., .7, 0., 0., 0.],
        [1., 0., 1., 0., 0., 0.],
        [.7, 1., 0., 0., 0., 0.],
        [0., 0., 0., 0., 1., .8],
        [0., 0., 0., 1., 0., 1.],
        [0., 0., 0., .8, 1., 0.],
    ])
    first = nested_agglomerative_supports(adjacency, [2, 4, 6], random_seed=7, edge_weight_jitter=.05)
    second = nested_agglomerative_supports(adjacency, [2, 4, 6], random_seed=7, edge_weight_jitter=.05)
    assert all(np.array_equal(first[k], second[k]) for k in first)
    assert is_nested_partition(first[2], first[4])
    assert is_nested_partition(first[4], first[6])
