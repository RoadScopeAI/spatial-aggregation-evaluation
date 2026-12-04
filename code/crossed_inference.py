"""Crossed hierarchy-by-seed inference for complete support curves."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hierarchical_inference import log_log_slope


@dataclass(frozen=True)
class CrossedSlopeInference:
    estimate: float
    ci_low: float
    ci_high: float
    curve_slopes: np.ndarray
    bootstrap_slopes: np.ndarray
    leave_one_hierarchy_out: np.ndarray
    leave_one_seed_out: np.ndarray
    leave_one_support_out: np.ndarray


def _validate(node_counts: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(node_counts, dtype=np.float64)
    cube = np.asarray(values, dtype=np.float64)
    if cube.ndim != 3 or cube.shape[-1] != len(counts):
        raise ValueError("expected complete cube (hierarchy, seed, support)")
    if cube.shape[0] < 2 or cube.shape[1] < 2 or len(counts) < 4:
        raise ValueError("crossed inference requires >=2 hierarchies, >=2 seeds, and >=4 supports")
    if not np.isfinite(cube).all() or np.any(cube <= 0):
        raise ValueError("complete positive finite curves are required; missing cells are not permitted")
    return counts, cube


def crossed_slope_inference(
    node_counts: np.ndarray,
    values_hierarchy_seed_support: np.ndarray,
    *,
    n_bootstrap: int = 5_000,
    random_seed: int = 0,
) -> CrossedSlopeInference:
    """Estimate the mean complete-curve slope under crossed resampling.

    Each hierarchy-by-training-seed curve is the elementary analysis unit. We
    therefore fit a slope to every complete curve first and average slopes
    second. This avoids changing the estimand through the nonlinear operation
    of averaging metric values before taking logarithms.
    """
    counts, cube = _validate(node_counts, values_hierarchy_seed_support)
    n_hierarchies, n_seeds, _ = cube.shape
    slope_matrix = np.array([
        [log_log_slope(counts, cube[hierarchy, seed]) for seed in range(n_seeds)]
        for hierarchy in range(n_hierarchies)
    ])
    curve_slopes = slope_matrix.reshape(-1)
    estimate = float(curve_slopes.mean())
    rng = np.random.default_rng(random_seed)
    bootstrap = np.empty(n_bootstrap, dtype=np.float64)
    for draw in range(n_bootstrap):
        sampled_hierarchies = rng.integers(0, n_hierarchies, size=n_hierarchies)
        sampled_seeds = rng.integers(0, n_seeds, size=n_seeds)
        bootstrap[draw] = slope_matrix[np.ix_(sampled_hierarchies, sampled_seeds)].mean()
    leave_hierarchy = np.array([
        np.delete(slope_matrix, index, axis=0).mean()
        for index in range(n_hierarchies)
    ])
    leave_seed = np.array([
        np.delete(slope_matrix, index, axis=1).mean()
        for index in range(n_seeds)
    ])
    leave_support = np.array([
        np.mean([
            log_log_slope(np.delete(counts, support), np.delete(cube[hierarchy, seed], support))
            for hierarchy in range(n_hierarchies)
            for seed in range(n_seeds)
        ])
        for support in range(len(counts))
    ])
    return CrossedSlopeInference(
        estimate=estimate,
        ci_low=float(np.quantile(bootstrap, .025)),
        ci_high=float(np.quantile(bootstrap, .975)),
        curve_slopes=curve_slopes,
        bootstrap_slopes=bootstrap,
        leave_one_hierarchy_out=leave_hierarchy,
        leave_one_seed_out=leave_seed,
        leave_one_support_out=leave_support,
    )


def crossed_paired_slope_difference(
    node_counts: np.ndarray,
    numerator_hierarchy_seed_support: np.ndarray,
    denominator_hierarchy_seed_support: np.ndarray,
    **kwargs: object,
) -> CrossedSlopeInference:
    """Estimate a paired log-log slope difference through curve ratios.

    For each matched hierarchy/seed curve this fits the slope of
    log(numerator / denominator) against log(node_count). This is
    algebraically equal to the numerator slope minus the denominator slope,
    while preserving the support-wise pairing before crossed resampling.
    """
    numerator = np.asarray(numerator_hierarchy_seed_support, dtype=np.float64)
    denominator = np.asarray(denominator_hierarchy_seed_support, dtype=np.float64)
    if numerator.shape != denominator.shape:
        raise ValueError("paired cubes must have identical hierarchy/seed/support indices")
    return crossed_slope_inference(node_counts, numerator / denominator, **kwargs)
