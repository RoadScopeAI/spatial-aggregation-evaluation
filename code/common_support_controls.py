"""Utilities for paired direct-coarse versus fine-then-project evaluation.

Both predictors are evaluated against the same declared coarse target.  The
control is deliberately directional: non-invertible aggregation permits
fine-to-coarse projection, not coarse-to-fine lift-back recovery.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np

from clean_support_pipeline import target_operator, weighted_mae


@dataclass(frozen=True)
class CommonSupportResult:
    dataset: str
    partition_id: str
    training_seed: int
    model_kind: str
    aggregation: str
    fine_support_count: int
    coarse_support_count: int
    direct_coarse_mae_equal: float
    fine_then_project_mae_equal: float
    direct_coarse_mae_size_weighted: float
    fine_then_project_mae_size_weighted: float
    fine_projection_target_max_abs_difference: float
    direct_minus_fine_project_equal: float
    comparison_target_semantics: str
    comparison_mask_semantics: str
    reported_weightings: tuple[str, str]
    test_window_count: int
    observed_target_count: int


def project_fine_prediction_to_support(
    values: np.ndarray, source_labels: np.ndarray, target_labels: np.ndarray,
    aggregation: str, weights: np.ndarray | None = None,
) -> np.ndarray:
    """Project singleton fine-support values to a declared coarse support.

    ``prepare_support`` orders support cells by sorted cluster labels. A
    ``k=N`` hierarchy is therefore a singleton permutation, not necessarily
    native sensor order. The projection uses ``P_target P_source^T``.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("values must have shape (window, horizon, fine_support_cell)")
    source_operator = target_operator(source_labels, "mean", None)
    target_operator_matrix = target_operator(target_labels, aggregation, weights)
    if values.shape[-1] != source_operator.shape[0]:
        raise ValueError("fine prediction support axis and source operator disagree")
    if not np.all(np.count_nonzero(source_operator, axis=1) == 1):
        raise ValueError("common-support control requires a singleton fine support")
    projection = target_operator_matrix @ source_operator.T
    return np.einsum("bts,ks->btk", values, projection, optimize=True)

def paired_common_support_result(
    *, dataset: str, partition_id: str, training_seed: int, model_kind: str,
    aggregation: str, fine_prediction: np.ndarray, fine_target: np.ndarray,
    direct_coarse_prediction: np.ndarray, direct_coarse_target: np.ndarray,
    coarse_target_observed: np.ndarray, fine_labels: np.ndarray, coarse_labels: np.ndarray, cluster_sizes: np.ndarray,
    weights: np.ndarray | None = None,
) -> CommonSupportResult:
    """Score direct coarse and fine-projected forecasts on the identical target."""
    fine_projected = project_fine_prediction_to_support(fine_prediction, fine_labels, coarse_labels, aggregation, weights)
    projected_target = project_fine_prediction_to_support(fine_target, fine_labels, coarse_labels, aggregation, weights)
    target = np.asarray(direct_coarse_target, dtype=np.float64)
    direct = np.asarray(direct_coarse_prediction, dtype=np.float64)
    observed = np.asarray(coarse_target_observed, dtype=bool)
    if fine_projected.shape != target.shape or direct.shape != target.shape or observed.shape != target.shape:
        raise ValueError("all common-support tensors must share the direct coarse target shape")
    target_difference = float(np.max(np.abs(projected_target - target)))
    if target_difference > 1e-4:
        raise ValueError(
            f"fine-projected and direct coarse targets are misaligned (max abs diff={target_difference})"
        )
    direct_equal = weighted_mae(direct, target, valid_mask=observed)
    projected_equal = weighted_mae(fine_projected, target, valid_mask=observed)
    direct_weighted = weighted_mae(direct, target, cluster_sizes, observed)
    projected_weighted = weighted_mae(fine_projected, target, cluster_sizes, observed)
    return CommonSupportResult(
        dataset=dataset, partition_id=partition_id, training_seed=training_seed,
        model_kind=model_kind, aggregation=aggregation, fine_support_count=int(len(fine_labels)),
        coarse_support_count=int(len(cluster_sizes)), direct_coarse_mae_equal=direct_equal,
        fine_then_project_mae_equal=projected_equal,
        direct_coarse_mae_size_weighted=direct_weighted,
        fine_then_project_mae_size_weighted=projected_weighted,
        fine_projection_target_max_abs_difference=target_difference,
        direct_minus_fine_project_equal=direct_equal - projected_equal,
        comparison_target_semantics="identical_direct_coarse_raw_unit_target",
        comparison_mask_semantics="identical_direct_coarse_all_contributors_observed_mask",
        reported_weightings=("equal_coarse_cell", "fine_sensor_count"),
        test_window_count=int(target.shape[0]),
        observed_target_count=int(observed.sum()),
    )


def write_common_support_result(path: str | Path, result: CommonSupportResult) -> None:
    Path(path).write_text(json.dumps(asdict(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")