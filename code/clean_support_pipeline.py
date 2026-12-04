"""Provenance-first utilities for spatial-aggregation experiments.

This module intentionally does not reuse the historical normalized-space
aggregation code.  It keeps target aggregation, graph construction, scaling,
and evaluation weighting as separate, recorded choices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping, Sequence
import hashlib
import json

import numpy as np


Aggregation = Literal["mean", "sum", "weighted_mean"]


@dataclass(frozen=True)
class DatasetProvenance:
    name: str
    source_url: str
    source_version: str
    raw_path: str
    raw_sha256: str
    graph_path: str
    graph_sha256: str
    feature_name: str
    units: str
    time_axis: int = 0
    node_axis: int = 1

    def validate(self) -> None:
        required = (self.name, self.source_url, self.source_version,
                    self.raw_path, self.raw_sha256, self.feature_name,
                    self.units)
        if not all(required):
            raise ValueError("primary datasets require complete provenance")
        if len(self.raw_sha256) != 64:
            raise ValueError("raw_sha256 must be a SHA-256 digest")
        if self.graph_path and len(self.graph_sha256) != 64:
            raise ValueError("graph_sha256 must be a SHA-256 digest")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_labels(labels: Sequence[int]) -> np.ndarray:
    labels = np.asarray(labels)
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse.astype(np.int64, copy=False)


def membership_matrix(labels: Sequence[int]) -> np.ndarray:
    """Return an unnormalised k-by-n membership matrix."""
    labels = canonical_labels(labels)
    membership = np.zeros((labels.max() + 1, labels.size), dtype=np.float64)
    membership[labels, np.arange(labels.size)] = 1.0
    return membership


def target_operator(
    labels: Sequence[int],
    aggregation: Aggregation,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Build the raw-unit target operator for a declared support semantic."""
    membership = membership_matrix(labels)
    if aggregation == "sum":
        return membership
    if aggregation == "mean":
        return membership / membership.sum(axis=1, keepdims=True)
    if aggregation != "weighted_mean":
        raise ValueError(f"unsupported aggregation: {aggregation}")
    if weights is None:
        raise ValueError("weighted_mean requires nonnegative node weights")
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (membership.shape[1],) or np.any(weights < 0):
        raise ValueError("weights must be a nonnegative length-n vector")
    weighted = membership * weights[None, :]
    denom = weighted.sum(axis=1, keepdims=True)
    if np.any(denom == 0):
        raise ValueError("every cluster needs positive total weight")
    return weighted / denom


def aggregate_raw(raw_tn: np.ndarray, operator_kn: np.ndarray) -> np.ndarray:
    """Aggregate a raw (time, node) array before any support-specific scaling."""
    raw_tn = np.asarray(raw_tn, dtype=np.float64)
    operator_kn = np.asarray(operator_kn, dtype=np.float64)
    if raw_tn.ndim != 2 or operator_kn.ndim != 2:
        raise ValueError("raw_tn and operator_kn must be matrices")
    if raw_tn.shape[1] != operator_kn.shape[1]:
        raise ValueError("operator and raw node dimensions disagree")
    if not np.isfinite(raw_tn).all():
        raise ValueError("impute or mask raw observations before aggregation")
    return (raw_tn @ operator_kn.T).astype(np.float32)


def support_graph(adjacency_nn: np.ndarray, labels: Sequence[int], self_loops: bool = False) -> np.ndarray:
    """Construct a weighted coarse graph as M A M^T, not a binary edge union."""
    adjacency_nn = np.asarray(adjacency_nn, dtype=np.float64)
    membership = membership_matrix(labels)
    if adjacency_nn.shape != (membership.shape[1], membership.shape[1]):
        raise ValueError("adjacency and labels disagree")
    coarse = membership @ adjacency_nn @ membership.T
    if not self_loops:
        np.fill_diagonal(coarse, 0.0)
    return coarse.astype(np.float32)


def symmetric_normalize(adjacency_nn: np.ndarray, add_self_loops: bool = True) -> np.ndarray:
    adjacency_nn = np.asarray(adjacency_nn, dtype=np.float64).copy()
    if add_self_loops:
        adjacency_nn += np.eye(adjacency_nn.shape[0])
    degree = adjacency_nn.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt[positive] = np.power(degree[positive], -0.5)
    return (inv_sqrt[:, None] * adjacency_nn * inv_sqrt[None, :]).astype(np.float32)


@dataclass(frozen=True)
class SupportScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, train_tn: np.ndarray) -> "SupportScaler":
        train_tn = np.asarray(train_tn, dtype=np.float64)
        mean = train_tn.mean(axis=0, keepdims=True)
        std = train_tn.std(axis=0, keepdims=True)
        return cls(mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32))

    def transform(self, data_tn: np.ndarray) -> np.ndarray:
        return ((np.asarray(data_tn) - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, data_tn: np.ndarray) -> np.ndarray:
        return (np.asarray(data_tn) * self.std + self.mean).astype(np.float32)


def chronological_split(raw_tn: np.ndarray, train_fraction: float = .6, val_fraction: float = .2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < train_fraction < 1 or not 0 <= val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("invalid chronological split fractions")
    n_time = len(raw_tn)
    train_end = int(n_time * train_fraction)
    val_end = int(n_time * (train_fraction + val_fraction))
    return raw_tn[:train_end], raw_tn[train_end:val_end], raw_tn[val_end:]


def sliding_windows(data_tn: np.ndarray, lookback: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    data_tn = np.asarray(data_tn, dtype=np.float32)
    if len(data_tn) < lookback + horizon:
        raise ValueError("insufficient time steps for requested window")
    starts = np.arange(len(data_tn) - lookback - horizon + 1)
    X = np.stack([data_tn[t:t + lookback] for t in starts])
    Y = np.stack([data_tn[t + lookback:t + lookback + horizon] for t in starts])
    return X, Y


def robust_scales(
    train_tn: np.ndarray,
    observed_tn: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Training-only pooled and node-wise scales over observed targets.

    The optional mask must use the same target-observation semantics as
    evaluation. Imputed input values are therefore excluded from reporting
    scales even though they remain available to the forecasting model.
    """
    values = np.asarray(train_tn, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("train_tn must be a finite two-dimensional array")
    observed = np.ones(values.shape, dtype=bool) if observed_tn is None else np.asarray(observed_tn, dtype=bool)
    if observed.shape != values.shape:
        raise ValueError("observed_tn must match train_tn")
    pooled = values[observed]
    if pooled.size < 2:
        raise ValueError("at least two observed training targets are required")
    node_values = [values[observed[:, node], node] for node in range(values.shape[1])]
    if any(series.size < 2 for series in node_values):
        raise ValueError("every support node requires at least two observed training targets")

    def node_statistic(function) -> np.ndarray:
        return np.asarray([function(series) for series in node_values], dtype=np.float64)

    def iqr(series: np.ndarray) -> float:
        q25, q75 = np.quantile(series, [.25, .75])
        return float(q75 - q25)

    def mad(series: np.ndarray) -> float:
        median = np.median(series)
        return float(np.median(np.abs(series - median)))

    def q05_q95(series: np.ndarray) -> float:
        q05, q95 = np.quantile(series, [.05, .95])
        return float(q95 - q05)

    pooled_q25, pooled_q75 = np.quantile(pooled, [.25, .75])
    pooled_q05, pooled_q95 = np.quantile(pooled, [.05, .95])
    pooled_median = float(np.median(pooled))
    return {
        "pooled_std": float(pooled.std()),
        "pooled_iqr": float(pooled_q75 - pooled_q25),
        "pooled_mad": float(np.median(np.abs(pooled - pooled_median))),
        "pooled_q05_q95": float(pooled_q95 - pooled_q05),
        "node_std": node_statistic(lambda series: float(series.std())),
        "node_iqr": node_statistic(iqr),
        "node_mad": node_statistic(mad),
        "node_q05_q95": node_statistic(q05_q95),
        "node_observed_count": np.asarray([series.size for series in node_values], dtype=np.int64),
    }


def weighted_mae(
    pred: np.ndarray,
    target: np.ndarray,
    node_weights: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> float:
    """MAE with explicit node weighting and observed-target masking."""
    error = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    if error.shape != np.asarray(target).shape:
        raise ValueError("prediction and target shape mismatch")
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != error.shape:
            raise ValueError("valid_mask must have prediction shape")
        if not valid_mask.any():
            raise ValueError("valid_mask has no observed targets")
    if node_weights is None:
        return float(error[valid_mask].mean()) if valid_mask is not None else float(error.mean())
    node_weights = np.asarray(node_weights, dtype=np.float64)
    if error.shape[-1] != node_weights.size or np.any(node_weights < 0) or node_weights.sum() == 0:
        raise ValueError("invalid node weights")
    if valid_mask is None:
        return float(np.average(error, axis=-1, weights=node_weights).mean())
    weighted_mask = valid_mask * node_weights.reshape(1, 1, -1)
    denominator = weighted_mask.sum()
    if denominator <= 0:
        raise ValueError("valid_mask has no positively weighted targets")
    return float((error * weighted_mask).sum() / denominator)


def persistence_relative_mae(model_mae: float, persistence_mae: float) -> float:
    if persistence_mae <= 0:
        raise ValueError("persistence MAE must be positive")
    return model_mae / persistence_mae


def write_run_manifest(path: str | Path, provenance: DatasetProvenance, config: Mapping[str, object]) -> None:
    provenance.validate()
    payload = {"dataset": asdict(provenance), "config": dict(config)}
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def hierarchy_labels_from_children(n_nodes: int, children: np.ndarray, target_counts: Iterable[int]) -> dict[int, np.ndarray]:
    """Cut one agglomerative merge tree into nested partitions at requested k."""
    children = np.asarray(children, dtype=np.int64)
    if children.shape != (n_nodes - 1, 2):
        raise ValueError("children must describe a full n-1 merge tree")
    requested = sorted(set(int(k) for k in target_counts if 0 < k <= n_nodes), reverse=True)
    members: dict[int, list[int]] = {i: [i] for i in range(n_nodes)}
    labels_by_k: dict[int, np.ndarray] = {n_nodes: np.arange(n_nodes, dtype=np.int64)}
    next_merge = 0
    for k in requested:
        merges_required = n_nodes - k
        while next_merge < merges_required:
            left, right = children[next_merge]
            members[n_nodes + next_merge] = members[int(left)] + members[int(right)]
            next_merge += 1
        active = list(range(n_nodes + next_merge))
        parent_ids = set(children[:next_merge].ravel().tolist())
        roots = [node for node in active if node not in parent_ids]
        labels = np.empty(n_nodes, dtype=np.int64)
        for cluster_id, node in enumerate(roots):
            labels[members[node]] = cluster_id
        labels_by_k[k] = labels
    return labels_by_k
