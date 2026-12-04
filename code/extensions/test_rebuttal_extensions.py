from __future__ import annotations

import numpy as np
import pytest
import torch

from clean_experiment_runner import TrainingConfig, build_model
from fixed_task_controls import adjacency_variants


def test_adaptive_graph_off_retains_parameters_but_zeroes_propagation() -> None:
    adjacency = np.eye(5, dtype=np.float32)
    config = TrainingConfig(hidden_dim=8)
    observed = build_model("adaptive_gwn", 5, 3, adjacency, config, graph_variant="observed")
    graph_off = build_model("adaptive_gwn", 5, 3, adjacency, config, graph_variant="graph_off")
    observed_count = sum(parameter.numel() for parameter in observed.parameters())
    graph_off_count = sum(parameter.numel() for parameter in graph_off.parameters())
    assert observed_count == graph_off_count
    assert observed.nodevec1.requires_grad and graph_off.nodevec1.requires_grad
    observed_adj = observed._get_adj(torch.tensor(adjacency), torch.device("cpu"))
    graph_off_input = adjacency_variants(adjacency, shuffle_seed=0)["graph_off"]
    graph_off_adj = graph_off._get_adj(torch.tensor(graph_off_input), torch.device("cpu"))
    assert observed_adj.abs().max() > 0
    assert graph_off_adj.abs().max() == 0


def test_adaptive_rejects_unsupported_intervention() -> None:
    with pytest.raises(ValueError, match="observed and graph_off"):
        build_model("adaptive_gwn", 5, 3, np.eye(5, dtype=np.float32), TrainingConfig(), graph_variant="identity")


def test_primary_gwn_remains_fixed_adjacency() -> None:
    model = build_model("gwn", 5, 3, np.eye(5, dtype=np.float32), TrainingConfig())
    assert not model.addaptadj
    assert not hasattr(model, "nodevec1")


def test_shuffle_seed_changes_only_the_declared_permutation() -> None:
    adjacency = np.arange(25, dtype=np.float32).reshape(5, 5) / 25
    first = adjacency_variants(adjacency, shuffle_seed=1)["shuffled"]
    repeat = adjacency_variants(adjacency, shuffle_seed=1)["shuffled"]
    second = adjacency_variants(adjacency, shuffle_seed=2)["shuffled"]
    np.testing.assert_array_equal(first, repeat)
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(np.sort(first.ravel()), np.sort(adjacency.ravel()))
