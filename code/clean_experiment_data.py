"""Prepare clean support-specific windows from raw-unit time series."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from clean_support_pipeline import (
    SupportScaler,
    aggregate_raw,
    canonical_labels,
    robust_scales,
    support_graph,
    symmetric_normalize,
    target_operator,
)


@dataclass(frozen=True)
class WindowSplit:
    X: np.ndarray
    Y: np.ndarray
    target_observed: np.ndarray
    target_start_indices: np.ndarray


@dataclass(frozen=True)
class PreparedSupport:
    support_count: int
    labels: np.ndarray
    aggregation: str
    raw_train_tn: np.ndarray
    normalized_tn: np.ndarray
    scaler: SupportScaler
    graph_raw: np.ndarray
    graph_normalized: np.ndarray
    cluster_sizes: np.ndarray
    scales: dict[str, np.ndarray | float]
    train: WindowSplit
    validation: WindowSplit
    test: WindowSplit


def chronological_window_splits(
    normalized_tn: np.ndarray,
    train_end: int,
    validation_end: int,
    lookback: int,
    horizon: int,
    target_observed_tn: np.ndarray | None = None,
) -> tuple[WindowSplit, WindowSplit, WindowSplit]:
    """Create non-crossing chronological windows with target-observation masks."""
    data = np.asarray(normalized_tn, dtype=np.float32)
    if not 0 < train_end < validation_end < len(data):
        raise ValueError("invalid chronological boundaries")
    if target_observed_tn is None:
        target_observed_tn = np.ones(data.shape, dtype=bool)
    target_observed_tn = np.asarray(target_observed_tn, dtype=bool)
    if target_observed_tn.shape != data.shape:
        raise ValueError("target_observed_tn must match normalized data shape")
    groups: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {
        "train": [], "validation": [], "test": []
    }
    for start in range(len(data) - lookback - horizon + 1):
        target_start = start + lookback
        target_end = target_start + horizon
        if target_end <= train_end:
            group = "train"
        elif start >= train_end and target_end <= validation_end:
            group = "validation"
        elif start >= validation_end:
            group = "test"
        else:
            continue
        groups[group].append((
            data[start:target_start],
            data[target_start:target_end],
            target_observed_tn[target_start:target_end],
            target_start,
        ))
    output = []
    for group in ("train", "validation", "test"):
        if not groups[group]:
            raise ValueError(f"no {group} windows under requested split")
        X, Y, target_masks, starts = zip(*groups[group])
        output.append(WindowSplit(
            np.stack(X), np.stack(Y), np.stack(target_masks), np.asarray(starts, dtype=np.int64)
        ))
    return tuple(output)  # type: ignore[return-value]


def prepare_support(
    raw_tn: np.ndarray,
    adjacency_nn: np.ndarray,
    labels: np.ndarray,
    *,
    aggregation: str,
    weights: np.ndarray | None,
    train_fraction: float,
    validation_fraction: float,
    lookback: int,
    horizon: int,
    observed_tn: np.ndarray | None = None,
) -> PreparedSupport:
    """Aggregate raw units, fit a support-specific train scaler, then window.

    `raw_tn` is causally imputed for inputs. `observed_tn` retains which native
    measurements were actually observed; a coarse target is supervised only
    when every nonzero-weight contributing fine target was observed.
    """
    raw = np.asarray(raw_tn, dtype=np.float32)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError("raw_tn must be an imputed finite (time,node) matrix")
    observed = np.ones(raw.shape, dtype=bool) if observed_tn is None else np.asarray(observed_tn, dtype=bool)
    if observed.shape != raw.shape:
        raise ValueError("observed_tn must match raw_tn")
    labels = canonical_labels(labels)
    operator = target_operator(labels, aggregation, weights)
    aggregated = aggregate_raw(raw, operator)
    contributing = operator != 0
    target_observed = (
        observed.astype(np.int16) @ contributing.T.astype(np.int16)
    ) == contributing.sum(axis=1)[None, :]
    train_end = int(len(aggregated) * train_fraction)
    validation_end = int(len(aggregated) * (train_fraction + validation_fraction))
    train_raw = aggregated[:train_end]
    scaler = SupportScaler.fit(train_raw)
    normalized = scaler.transform(aggregated)
    train, validation, test = chronological_window_splits(
        normalized, train_end, validation_end, lookback, horizon, target_observed
    )
    sizes = np.bincount(labels, minlength=operator.shape[0]).astype(np.float64)
    graph_raw = support_graph(adjacency_nn, labels)
    return PreparedSupport(
        support_count=operator.shape[0],
        labels=labels,
        aggregation=aggregation,
        raw_train_tn=train_raw,
        normalized_tn=normalized,
        scaler=scaler,
        graph_raw=graph_raw,
        graph_normalized=symmetric_normalize(graph_raw),
        cluster_sizes=sizes,
        scales=robust_scales(train_raw, target_observed[:train_end]),
        train=train,
        validation=validation,
        test=test,
    )


def prepare_support_family(
    raw_tn: np.ndarray,
    adjacency_nn: np.ndarray,
    labels_by_support: Mapping[int, np.ndarray],
    **kwargs: object,
) -> dict[int, PreparedSupport]:
    return {
        int(k): prepare_support(raw_tn, adjacency_nn, labels, **kwargs)
        for k, labels in sorted(labels_by_support.items())
    }
