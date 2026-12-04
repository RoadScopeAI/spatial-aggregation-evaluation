import numpy as np
import pytest

from crossed_inference import crossed_paired_slope_difference, crossed_slope_inference


def test_crossed_inference_exports_all_curve_and_leave_factor_slopes():
    counts = np.array([10, 20, 40, 80, 160], dtype=float)
    hierarchy_effect = np.array([-.02, 0., .01, .03, -.01])[:, None, None]
    seed_effect = np.array([-.015, 0., .012, .02, -.005])[None, :, None]
    slopes = .3 + hierarchy_effect + seed_effect
    cube = counts[None, None, :] ** slopes
    result = crossed_slope_inference(counts, cube, n_bootstrap=300, random_seed=3)
    assert result.curve_slopes.shape == (25,)
    assert result.leave_one_hierarchy_out.shape == (5,)
    assert result.leave_one_seed_out.shape == (5,)
    assert result.leave_one_support_out.shape == (5,)
    assert result.ci_low <= result.estimate <= result.ci_high


def test_crossed_estimate_is_mean_of_complete_curve_slopes():
    counts = np.array([10, 20, 40, 80, 160], dtype=float)
    cube = np.empty((2, 2, len(counts)), dtype=float)
    cube[0, 0] = counts ** 0.1
    cube[0, 1] = 1000.0 * counts ** 0.2
    cube[1, 0] = counts ** 0.5
    cube[1, 1] = 0.001 * counts ** 0.8
    result = crossed_slope_inference(counts, cube, n_bootstrap=100, random_seed=7)
    assert np.isclose(result.estimate, np.mean([0.1, 0.2, 0.5, 0.8]))
    assert np.isclose(result.curve_slopes.mean(), result.estimate)


def test_crossed_paired_ratio_recovers_slope_difference():
    counts = np.array([10, 20, 40, 80, 160], dtype=float)
    baseline = np.broadcast_to(counts ** .25, (5, 5, 5)).copy()
    model = baseline * counts[None, None, :] ** -.08
    result = crossed_paired_slope_difference(counts, model, baseline, n_bootstrap=100)
    assert np.isclose(result.estimate, -.08)


def test_crossed_inference_rejects_missing_cells():
    cube = np.ones((5, 5, 5))
    cube[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="missing cells"):
        crossed_slope_inference(np.array([10, 20, 40, 80, 160]), cube)


def test_crossed_slope_interval_preserves_hierarchy_and_seed_dependence():
    counts = np.array([10, 20, 40, 80, 160], dtype=float)
    hierarchy_effect = np.array([-.2, -.1, 0., .1, .2])[:, None, None]
    seed_effect = np.array([-.1, -.05, 0., .05, .1])[None, :, None]
    cube = counts[None, None, :] ** (.3 + hierarchy_effect + seed_effect)
    result = crossed_slope_inference(counts, cube, n_bootstrap=5_000, random_seed=7)
    rng = np.random.default_rng(7)
    flat = result.curve_slopes
    naive_draws = np.array([
        rng.choice(flat, size=len(flat), replace=True).mean()
        for _ in range(5_000)
    ])
    naive_width = float(np.quantile(naive_draws, .975) - np.quantile(naive_draws, .025))
    assert result.ci_low < result.estimate < result.ci_high
    assert result.ci_high - result.ci_low > 2.0 * naive_width

def test_crossed_inference_is_exactly_repeatable_for_declared_seed():
    counts = np.array([10, 20, 40, 80, 160], dtype=float)
    hierarchy_effect = np.array([-.04, 0., .03])[:, None, None]
    seed_effect = np.array([-.02, .01, .025])[None, :, None]
    cube = counts[None, None, :] ** (.25 + hierarchy_effect + seed_effect)
    first = crossed_slope_inference(counts, cube, n_bootstrap=250, random_seed=37)
    second = crossed_slope_inference(counts, cube, n_bootstrap=250, random_seed=37)
    assert first.estimate == second.estimate
    assert first.ci_low == second.ci_low
    assert first.ci_high == second.ci_high
    assert np.array_equal(first.bootstrap_slopes, second.bootstrap_slopes)
    different_seed = crossed_slope_inference(counts, cube, n_bootstrap=250, random_seed=38)
    assert not np.array_equal(first.bootstrap_slopes, different_seed.bootstrap_slopes)