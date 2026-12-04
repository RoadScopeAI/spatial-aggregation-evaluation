"""Fixed-target and graph-specific controls for resolution-identifiability tests.

These utilities vary available graph context while preserving the same target
nodes, target units, prediction horizon, chronological test windows, and
evaluation weights.  They are deliberately separate from aggregation tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # allow non-torch utility tests and planning imports
    torch = None
    nn = None


@dataclass(frozen=True)
class ContextView:
    context_nodes: np.ndarray
    target_positions: np.ndarray


def _validate_nodes(n_nodes: int, nodes: Iterable[int], label: str) -> np.ndarray:
    values = np.unique(np.asarray(list(nodes), dtype=np.int64))
    if values.size == 0 or values.min() < 0 or values.max() >= n_nodes:
        raise ValueError(f"invalid {label} nodes")
    return values


def graph_expanded_contexts(
    adjacency_nn: np.ndarray,
    target_nodes: Iterable[int],
    context_sizes: Iterable[int],
) -> dict[int, ContextView]:
    """Build deterministic graph-local contexts containing fixed target nodes.

    Nodes are added by descending connectivity to the current context, with a
    degree-based tie break.  The rule is deterministic and recorded by the
    returned node IDs, so it is not a hidden random subsampling control.
    """
    adjacency_nn = np.asarray(adjacency_nn, dtype=np.float64)
    if adjacency_nn.ndim != 2 or adjacency_nn.shape[0] != adjacency_nn.shape[1]:
        raise ValueError("adjacency must be square")
    n_nodes = adjacency_nn.shape[0]
    targets = _validate_nodes(n_nodes, target_nodes, "target")
    requested = sorted(set(int(size) for size in context_sizes))
    if not requested or requested[0] < len(targets) or requested[-1] > n_nodes:
        raise ValueError("context sizes must include targets and be <= graph size")

    selected = set(targets.tolist())
    degree = adjacency_nn.sum(axis=1)
    views: dict[int, ContextView] = {}
    for size in requested:
        while len(selected) < size:
            candidates = np.array(sorted(set(range(n_nodes)) - selected), dtype=np.int64)
            connectivity = adjacency_nn[candidates][:, list(selected)].sum(axis=1)
            order = np.lexsort((candidates, -degree[candidates], -connectivity))
            selected.add(int(candidates[order[0]]))
        context = np.array(sorted(selected), dtype=np.int64)
        target_positions = np.searchsorted(context, targets)
        views[size] = ContextView(context_nodes=context, target_positions=target_positions)
    return views


def restrict_context(
    X: np.ndarray,
    Y: np.ndarray,
    adjacency_nn: np.ndarray,
    view: ContextView,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict windows and graph to a context while retaining target positions."""
    nodes = view.context_nodes
    return X[:, :, nodes], Y[:, :, nodes], np.asarray(adjacency_nn)[np.ix_(nodes, nodes)]


def adjacency_variants(adjacency_nn: np.ndarray, shuffle_seed: int) -> dict[str, np.ndarray]:
    """Return paired topology controls with the same node count and global graph invariants.

    Simultaneously permuting rows and columns preserves the matrix entries,
    spectrum, and global degree multiset, while breaking the assignment between
    sensor signals and topology. It does not preserve each sensor's degree.
    """
    adjacency_nn = np.asarray(adjacency_nn, dtype=np.float32)
    if adjacency_nn.ndim != 2 or adjacency_nn.shape[0] != adjacency_nn.shape[1]:
        raise ValueError("adjacency must be square")
    n_nodes = adjacency_nn.shape[0]
    permutation = np.random.default_rng(shuffle_seed).permutation(n_nodes)
    return {
        "observed": adjacency_nn.copy(),
        "identity": np.eye(n_nodes, dtype=np.float32),
        "shuffled": adjacency_nn[np.ix_(permutation, permutation)],
        # Preserve parameters while removing all cross-node messages.
        "graph_off": np.zeros((n_nodes, n_nodes), dtype=np.float32),
    }


def target_mask(n_context: int, target_positions: np.ndarray, device: torch.device | str) -> torch.Tensor:
    mask = torch.zeros(n_context, dtype=torch.bool, device=device)
    mask[torch.as_tensor(target_positions, dtype=torch.long, device=device)] = True
    return mask


@dataclass
class MaskedTrainingHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int
    stopped_epoch: int


def _masked_mse(prediction, target, node_mask, observed_mask=None):
    valid = node_mask.reshape(1, 1, -1).expand_as(prediction)
    if observed_mask is not None:
        valid = valid & observed_mask.bool()
    count = int(valid.sum().detach().cpu())
    if count == 0:
        return None
    squared_error = (prediction - target).square()
    return squared_error[valid].mean()


def train_masked_targets(
    model: nn.Module,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_validation: np.ndarray,
    Y_validation: np.ndarray,
    adjacency_nn: np.ndarray,
    target_positions: np.ndarray,
    *,
    target_observed_train: np.ndarray | None = None,
    target_observed_validation: np.ndarray | None = None,
    lr: float = 1e-3,
    max_epochs: int = 100,
    patience: int = 15,
    batch_size: int = 256,
    device: str = "cuda",
) -> tuple[nn.Module, MaskedTrainingHistory]:
    """Train fixed targets while masking labels that were not actually observed."""
    if torch is None:
        raise RuntimeError("masked training requires PyTorch")
    chosen_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    model = model.to(chosen_device)
    adjacency = torch.as_tensor(adjacency_nn, dtype=torch.float32, device=chosen_device)
    X_train_t = torch.as_tensor(X_train, dtype=torch.float32, device=chosen_device)
    Y_train_t = torch.as_tensor(Y_train, dtype=torch.float32, device=chosen_device)
    X_validation_t = torch.as_tensor(X_validation, dtype=torch.float32, device=chosen_device)
    Y_validation_t = torch.as_tensor(Y_validation, dtype=torch.float32, device=chosen_device)
    observed_train_t = None if target_observed_train is None else torch.as_tensor(target_observed_train, dtype=torch.bool, device=chosen_device)
    observed_validation_t = None if target_observed_validation is None else torch.as_tensor(target_observed_validation, dtype=torch.bool, device=chosen_device)
    if observed_train_t is not None and observed_train_t.shape != Y_train_t.shape:
        raise ValueError("target_observed_train must match Y_train")
    if observed_validation_t is not None and observed_validation_t.shape != Y_validation_t.shape:
        raise ValueError("target_observed_validation must match Y_validation")
    node_mask = target_mask(X_train.shape[-1], target_positions, chosen_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state: Mapping[str, torch.Tensor] | None = None
    best_validation = float("inf")
    best_epoch = -1
    stale_epochs = 0
    train_history: list[float] = []
    validation_history: list[float] = []

    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(X_train_t), device=chosen_device)
        batch_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(X_train_t[indices], adjacency)
            observed = None if observed_train_t is None else observed_train_t[indices]
            loss = _masked_mse(prediction, Y_train_t[indices], node_mask, observed)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite masked fixed-task loss")
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        if not batch_losses:
            raise ValueError("no observed targets in any training batch")
        train_history.append(float(np.mean(batch_losses)))

        model.eval()
        with torch.no_grad():
            losses = []
            for start in range(0, len(X_validation_t), batch_size):
                prediction = model(X_validation_t[start:start + batch_size], adjacency)
                observed = None if observed_validation_t is None else observed_validation_t[start:start + batch_size]
                loss = _masked_mse(prediction, Y_validation_t[start:start + batch_size], node_mask, observed)
                if loss is not None:
                    losses.append(float(loss.cpu()))
        if not losses:
            raise ValueError("no observed targets in validation data")
        validation = float(np.mean(losses))
        validation_history.append(validation)
        if validation < best_validation:
            best_validation = validation
            best_epoch = epoch + 1
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("masked training produced no checkpoint")
    model.load_state_dict(best_state)
    return model.cpu(), MaskedTrainingHistory(train_history, validation_history, best_epoch, len(train_history))


def fixed_target_mae(
    prediction: np.ndarray,
    target: np.ndarray,
    target_positions: np.ndarray,
    target_observed: np.ndarray | None = None,
) -> float:
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    selected_prediction = prediction[:, :, target_positions]
    selected_target = target[:, :, target_positions]
    if target_observed is None:
        return float(np.abs(selected_prediction - selected_target).mean())
    selected_observed = np.asarray(target_observed, dtype=bool)[:, :, target_positions]
    if not selected_observed.any():
        raise ValueError("no observed fixed-task targets")
    return float(np.abs(selected_prediction - selected_target)[selected_observed].mean())


def graph_uplift(graph_mae: float, no_graph_mae: float) -> float:
    """Positive values mean the graph model improves over the matched temporal model."""
    if no_graph_mae <= 0:
        raise ValueError("no-graph MAE must be positive")
    return 1.0 - graph_mae / no_graph_mae
