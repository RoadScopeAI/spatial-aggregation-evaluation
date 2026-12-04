"""Nested support construction and uncertainty analysis for support curves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from clean_support_pipeline import hierarchy_labels_from_children


def _nested_component_allocation(component_sizes: np.ndarray, target_counts: list[int]) -> dict[int, np.ndarray]:
    """Allocate support counts monotonically across disconnected graph components."""
    sizes = np.asarray(component_sizes, dtype=np.int64)
    total = int(sizes.sum())
    allocation = np.ones(len(sizes), dtype=np.int64)
    outputs: dict[int, np.ndarray] = {}
    for target in sorted(target_counts):
        if target > total:
            raise ValueError("support count exceeds number of nodes")
        while int(allocation.sum()) < target:
            ideal = target * sizes / total
            eligible = allocation < sizes
            if not eligible.any():
                raise RuntimeError("component allocation exhausted unexpectedly")
            deficit = ideal - allocation
            deficit[~eligible] = -np.inf
            allocation[int(np.argmax(deficit))] += 1
        outputs[target] = allocation.copy()
    return outputs


def is_nested_partition(coarse_labels: np.ndarray, fine_labels: np.ndarray) -> bool:
    """Return whether every fine cluster is wholly contained in one coarse cluster."""
    coarse = np.asarray(coarse_labels)
    fine = np.asarray(fine_labels)
    if coarse.shape != fine.shape:
        raise ValueError("partitions must index the same fine nodes")
    return all(np.unique(coarse[fine == cluster]).size == 1 for cluster in np.unique(fine))


def nested_agglomerative_supports(
    adjacency_nn: np.ndarray,
    target_counts: Iterable[int],
    *,
    random_seed: int | None = None,
    edge_weight_jitter: float = 0.0,
) -> dict[int, np.ndarray]:
    """Create nested, adjacency-aware supports without silently bridging components.

    One Ward merge tree is fitted inside each observed connected component. The
    requested global support counts are allocated monotonically across those
    components, then each component tree is cut accordingly. This preserves
    component boundaries and yields genuinely nested partitions at every k.
    """
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        from sklearn.cluster import AgglomerativeClustering
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("nested supports require scipy and scikit-learn") from exc

    adjacency = np.asarray(adjacency_nn, dtype=np.float64)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    n_nodes = adjacency.shape[0]
    requested = sorted(set(int(k) for k in target_counts if 0 < k <= n_nodes))
    if not requested:
        raise ValueError("target_counts has no valid support size")
    undirected = np.maximum(adjacency, adjacency.T)
    if not 0.0 <= edge_weight_jitter < 1.0:
        raise ValueError("edge_weight_jitter must lie in [0, 1)")
    if edge_weight_jitter:
        rng = np.random.default_rng(random_seed)
        noise = rng.uniform(-edge_weight_jitter, edge_weight_jitter, size=undirected.shape)
        noise = np.triu(noise, k=1)
        noise = noise + noise.T
        undirected = np.where(undirected > 0, undirected * (1.0 + noise), 0.0)
    n_components, component_ids = connected_components(csr_matrix(undirected > 0), directed=False)
    if min(requested) < n_components:
        raise ValueError(
            f"smallest requested support ({min(requested)}) is below the {n_components} "
            "observed graph components; declare an explicit bridge policy first"
        )
    component_nodes = [np.where(component_ids == component)[0] for component in range(n_components)]
    component_sizes = np.array([len(nodes) for nodes in component_nodes], dtype=np.int64)
    allocation = _nested_component_allocation(component_sizes, requested)
    component_cuts: list[dict[int, np.ndarray]] = []

    for component, nodes in enumerate(component_nodes):
        local_counts = sorted(set(int(allocation[k][component]) for k in requested))
        if len(nodes) == 1:
            component_cuts.append({1: np.zeros(1, dtype=np.int64)})
            continue
        local_adjacency = undirected[np.ix_(nodes, nodes)]
        connectivity = csr_matrix((local_adjacency > 0).astype(np.int8))
        connectivity.setdiag(1)
        row_norm = local_adjacency / np.maximum(local_adjacency.sum(axis=1, keepdims=True), 1e-12)
        kwargs = dict(
            n_clusters=None,
            distance_threshold=0.0,
            linkage="ward",
            connectivity=connectivity,
            compute_full_tree=True,
            compute_distances=True,
        )
        try:
            estimator = AgglomerativeClustering(metric="euclidean", **kwargs)
        except TypeError:  # scikit-learn < 1.2
            estimator = AgglomerativeClustering(affinity="euclidean", **kwargs)
        estimator.fit(row_norm)
        component_cuts.append(hierarchy_labels_from_children(len(nodes), estimator.children_, local_counts))

    outputs: dict[int, np.ndarray] = {}
    for k in requested:
        labels = np.empty(n_nodes, dtype=np.int64)
        offset = 0
        for component, nodes in enumerate(component_nodes):
            local = component_cuts[component][int(allocation[k][component])]
            labels[nodes] = local + offset
            offset += int(local.max()) + 1
        outputs[k] = labels
    return outputs


def log_log_slope(node_counts: np.ndarray, errors: np.ndarray) -> float:
    node_counts = np.asarray(node_counts, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    valid = (node_counts > 0) & (errors > 0) & np.isfinite(node_counts) & np.isfinite(errors)
    if valid.sum() < 3:
        raise ValueError("at least three positive support-level values are required")
    return float(np.polyfit(np.log(node_counts[valid]), np.log(errors[valid]), deg=1)[0])


def leave_one_support_out_slopes(node_counts: np.ndarray, errors: np.ndarray) -> np.ndarray:
    node_counts = np.asarray(node_counts)
    errors = np.asarray(errors)
    if node_counts.size != errors.size or node_counts.size < 4:
        raise ValueError("leave-one-support-out requires at least four aligned supports")
    return np.array([
        log_log_slope(np.delete(node_counts, index), np.delete(errors, index))
        for index in range(node_counts.size)
    ])


@dataclass(frozen=True)
class SlopeInference:
    estimate: float
    ci_low: float
    ci_high: float
    bootstrap_slopes: np.ndarray
    leave_one_out: np.ndarray


def hierarchical_slope_inference(
    node_counts: np.ndarray,
    errors_partition_seed_support: np.ndarray,
    *,
    n_bootstrap: int = 2_000,
    random_seed: int = 0,
) -> SlopeInference:
    """Bootstrap slopes while retaining partition/seed nesting."""
    values = np.asarray(errors_partition_seed_support, dtype=np.float64)
    node_counts = np.asarray(node_counts, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != node_counts.size:
        raise ValueError("expected error cube with shape (partition, seed, support)")
    if values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("hierarchical inference requires at least two partitions and seeds")
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("error cube must be finite and positive")
    central = values.mean(axis=(0, 1))
    estimate = log_log_slope(node_counts, central)
    rng = np.random.default_rng(random_seed)
    n_partitions, n_seeds, _ = values.shape
    slopes = np.empty(n_bootstrap, dtype=np.float64)
    for draw in range(n_bootstrap):
        sampled_partitions = rng.integers(0, n_partitions, size=n_partitions)
        sampled_curves = [values[partition, rng.integers(0, n_seeds)] for partition in sampled_partitions]
        slopes[draw] = log_log_slope(node_counts, np.mean(sampled_curves, axis=0))
    return SlopeInference(
        estimate=estimate,
        ci_low=float(np.quantile(slopes, .025)),
        ci_high=float(np.quantile(slopes, .975)),
        bootstrap_slopes=slopes,
        leave_one_out=leave_one_support_out_slopes(node_counts, central),
    )


def paired_slope_difference(
    node_counts: np.ndarray,
    numerator_partition_seed_support: np.ndarray,
    denominator_partition_seed_support: np.ndarray,
    **kwargs: object,
) -> SlopeInference:
    """Infer the slope of a paired ratio, e.g. graph/no-graph or model/persist."""
    numerator = np.asarray(numerator_partition_seed_support, dtype=np.float64)
    denominator = np.asarray(denominator_partition_seed_support, dtype=np.float64)
    if numerator.shape != denominator.shape:
        raise ValueError("paired comparisons require identically indexed error cubes")
    return hierarchical_slope_inference(node_counts, numerator / denominator, **kwargs)
