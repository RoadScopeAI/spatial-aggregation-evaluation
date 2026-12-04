"""Resource and topology audit utilities for every primary support-level run."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import time

import numpy as np


@dataclass(frozen=True)
class GraphAudit:
    nodes: int
    nonzero_edges: int
    density_without_diagonal: float
    mean_weighted_degree: float
    mean_nonzero_degree: float
    connected_components: int
    largest_component_diameter: int


def graph_audit(adjacency_nn: np.ndarray) -> GraphAudit:
    adjacency = np.asarray(adjacency_nn, dtype=np.float64)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    n_nodes = adjacency.shape[0]
    off_diagonal = adjacency.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    nonzero = off_diagonal != 0
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components, shortest_path
        undirected = csr_matrix(nonzero | nonzero.T)
        components, component_labels = connected_components(undirected, directed=False)
        components = int(components)
        component_sizes = np.bincount(component_labels, minlength=components)
        largest_label = int(np.argmax(component_sizes))
        largest_nodes = np.flatnonzero(component_labels == largest_label)
        if len(largest_nodes) <= 1:
            largest_component_diameter = 0
        else:
            distances = shortest_path(undirected[largest_nodes][:, largest_nodes], directed=False, unweighted=True)
            largest_component_diameter = int(np.max(distances[np.isfinite(distances)]))
    except ImportError:  # pragma: no cover
        components = -1
        largest_component_diameter = -1
    possible = max(n_nodes * (n_nodes - 1), 1)
    return GraphAudit(
        nodes=n_nodes,
        nonzero_edges=int(nonzero.sum()),
        density_without_diagonal=float(nonzero.sum() / possible),
        mean_weighted_degree=float(off_diagonal.sum(axis=1).mean()),
        mean_nonzero_degree=float(nonzero.sum(axis=1).mean()),
        connected_components=components,
        largest_component_diameter=largest_component_diameter,
    )


def parameter_audit(model: Any) -> dict[str, int]:
    """Report total and explicitly node-dependent learned parameter counts."""
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    total = int(sum(parameter.numel() for _, parameter in named))
    node_dependent = int(sum(
        parameter.numel() for name, parameter in named
        if any(token in name.lower() for token in ("nodevec", "node_emb", "node_embedding", "adaptive"))
    ))
    return {"total_trainable_parameters": total, "explicit_node_dependent_parameters": node_dependent}


def profile_forward_pass(model: Any, X: np.ndarray, adjacency_nn: np.ndarray, device: str = "cuda") -> dict[str, float | int | None]:
    """Measure one no-grad forward pass; profiler FLOPs are recorded when available."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("resource profiling requires PyTorch") from exc
    chosen_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    model = model.to(chosen_device).eval()
    x_tensor = torch.as_tensor(X, dtype=torch.float32, device=chosen_device)
    adjacency = torch.as_tensor(adjacency_nn, dtype=torch.float32, device=chosen_device)
    if chosen_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(chosen_device)
        torch.cuda.synchronize(chosen_device)
    with torch.no_grad():
        model(x_tensor[:1], adjacency)  # warm-up
    if chosen_device.type == "cuda":
        torch.cuda.synchronize(chosen_device)
    started = time.perf_counter()
    flops: int | None = None
    try:
        with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if chosen_device.type == "cuda" else []), with_flops=True) as profiler:
            model(x_tensor, adjacency)
        flops = int(sum(event.flops for event in profiler.key_averages() if event.flops is not None))
    except Exception:  # profiler support varies by PyTorch build
        with torch.no_grad():
            model(x_tensor, adjacency)
    if chosen_device.type == "cuda":
        torch.cuda.synchronize(chosen_device)
    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated(chosen_device)) if chosen_device.type == "cuda" else None
    return {
        "profile_batch_size": int(X.shape[0]),
        "forward_wall_time_sec": elapsed,
        "forward_flops": flops,
        "peak_cuda_memory_bytes": peak,
    }


@dataclass(frozen=True)
class RunAudit:
    dataset: str
    support_id: str
    partition_id: str
    training_seed: int
    graph: GraphAudit
    parameters: dict[str, int]
    best_epoch: int
    stopped_epoch: int
    train_validation_gap: float
    train_wall_time_sec: float
    profile: dict[str, float | int | None]


def write_run_audit(path: str | Path, audit: RunAudit) -> None:
    payload = asdict(audit)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
