"""Deterministic fixed-target sets stratified by graph and signal properties."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class TargetSet:
    target_set_id: str
    node_indices: list[int]
    degree_bins: list[int]
    variability_bins: list[int]
    graph_sector_bins: list[int]


def _rank_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("stratification values must be a finite vector")
    order = np.argsort(values, kind="stable")
    bins = np.empty(len(values), dtype=np.int64)
    bins[order] = np.minimum(n_bins - 1, np.arange(len(values)) * n_bins // len(values))
    return bins


def _graph_sectors(adjacency: np.ndarray, n_sectors: int) -> np.ndarray:
    undirected = np.maximum(adjacency, adjacency.T)
    degree = undirected.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    laplacian = np.eye(len(adjacency)) - inv_sqrt[:, None] * undirected * inv_sqrt[None, :]
    _, vectors = np.linalg.eigh(laplacian)
    coordinate = vectors[:, 1] if len(adjacency) > 1 else vectors[:, 0]
    return _rank_bins(coordinate, n_sectors)


def stratified_target_sets(
    adjacency_nn: np.ndarray,
    training_values_tn: np.ndarray,
    *,
    n_sets: int = 8,
    target_count: int = 10,
    random_seed: int = 1701,
) -> list[TargetSet]:
    adjacency = np.asarray(adjacency_nn, dtype=np.float64)
    values = np.asarray(training_values_tn, dtype=np.float64)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    if values.ndim != 2 or values.shape[1] != adjacency.shape[0]:
        raise ValueError("training values must have shape (time, node)")
    if not (1 <= target_count <= adjacency.shape[0]) or n_sets < 1:
        raise ValueError("invalid target-set dimensions")
    degree_bins = _rank_bins((np.maximum(adjacency, adjacency.T) > 0).sum(axis=1), 3)
    variability_bins = _rank_bins(np.nanstd(values, axis=0), 3)
    sector_bins = _graph_sectors(adjacency, 3)
    strata = list(zip(degree_bins.tolist(), variability_bins.tolist(), sector_bins.tolist()))
    groups: dict[tuple[int, int, int], list[int]] = {}
    for node, stratum in enumerate(strata):
        groups.setdefault(stratum, []).append(node)
    ordered_strata = sorted(groups)
    outputs = []
    seen = set()
    for set_index in range(n_sets):
        rng = np.random.default_rng(random_seed + set_index)
        queues = {key: list(rng.permutation(groups[key])) for key in ordered_strata}
        stratum_order = list(rng.permutation(len(ordered_strata)))
        chosen = []
        while len(chosen) < target_count:
            progressed = False
            for position in stratum_order:
                queue = queues[ordered_strata[int(position)]]
                if queue:
                    chosen.append(int(queue.pop()))
                    progressed = True
                    if len(chosen) == target_count:
                        break
            if not progressed:
                raise RuntimeError("target strata exhausted")
        chosen = sorted(chosen)
        signature = tuple(chosen)
        if signature in seen:
            raise RuntimeError("stratified design produced duplicate target sets")
        seen.add(signature)
        outputs.append(TargetSet(
            target_set_id=f"stratified_{set_index:02d}", node_indices=chosen,
            degree_bins=[int(degree_bins[node]) for node in chosen],
            variability_bins=[int(variability_bins[node]) for node in chosen],
            graph_sector_bins=[int(sector_bins[node]) for node in chosen],
        ))
    return outputs


def manifest_payload(dataset: str, target_sets: list[TargetSet], *, design_seed: int) -> dict:
    return {
        "schema_version": 1,
        "dataset": dataset,
        "design": "balanced graph-degree, training-variability, and spectral graph-sector strata",
        "design_seed": design_seed,
        "target_sets": [asdict(item) for item in target_sets],
    }
