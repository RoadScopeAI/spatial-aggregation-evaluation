import numpy as np
import pytest

torch = pytest.importorskip('torch')
import torch
from torch import nn

from fixed_task_controls import (
    adjacency_variants,
    fixed_target_mae,
    graph_expanded_contexts,
    graph_uplift,
    restrict_context,
    train_masked_targets,
)


def test_contexts_preserve_targets_and_nest():
    adjacency = np.array([
        [0, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 1], [0, 0, 0, 1, 0],
    ], dtype=float)
    views = graph_expanded_contexts(adjacency, [1, 3], [2, 4, 5])
    assert np.array_equal(views[2].context_nodes, np.array([1, 3]))
    assert set(views[2].context_nodes).issubset(views[4].context_nodes)
    assert set(views[4].context_nodes).issubset(views[5].context_nodes)
    X = np.zeros((3, 2, 5), dtype=np.float32)
    Y = np.zeros((3, 1, 5), dtype=np.float32)
    Xc, Yc, Ac = restrict_context(X, Y, adjacency, views[4])
    assert Xc.shape[-1] == Yc.shape[-1] == Ac.shape[0] == 4


def test_adjacency_controls_keep_shape_and_identity():
    adjacency = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype=float)
    variants = adjacency_variants(adjacency, 7)
    assert np.array_equal(variants["identity"], np.eye(3))
    assert variants["shuffled"].shape == adjacency.shape
    assert np.allclose(np.sort(variants["shuffled"].ravel()), np.sort(adjacency.ravel()))
    assert np.array_equal(variants["graph_off"], np.zeros((3, 3)))


def test_shuffled_adjacency_preserves_global_invariants_not_sensor_assignment():
    adjacency = np.array([
        [0, 1, 0, 4],
        [2, 0, 3, 0],
        [0, 5, 0, 6],
        [7, 0, 8, 0],
    ], dtype=float)
    shuffled = adjacency_variants(adjacency, 7)["shuffled"]
    assert not np.array_equal(shuffled, adjacency)
    assert np.allclose(np.sort(shuffled.ravel()), np.sort(adjacency.ravel()))
    assert np.allclose(np.sort(shuffled.sum(axis=1)), np.sort(adjacency.sum(axis=1)))
    assert np.allclose(np.sort(shuffled.sum(axis=0)), np.sort(adjacency.sum(axis=0)))
    assert np.allclose(
        np.sort_complex(np.linalg.eigvals(shuffled)),
        np.sort_complex(np.linalg.eigvals(adjacency)),
    )
    assert np.array_equal(shuffled, adjacency_variants(adjacency, 7)["shuffled"])

def test_fixed_target_metrics_and_uplift():
    prediction = np.array([[[1., 20., 3.]]])
    target = np.array([[[0., 2., 0.]]])
    assert fixed_target_mae(prediction, target, np.array([0, 2])) == 2.0
    assert np.isclose(graph_uplift(8., 10.), .2)


class ToyNodeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, adjacency):
        return x[:, -1:, :] * self.scale


def test_masked_training_uses_only_fixed_targets():
    X = np.ones((10, 2, 3), dtype=np.float32)
    Y = np.zeros((10, 1, 3), dtype=np.float32)
    Y[:, :, 1] = 1000.0  # ignored non-target node must not dominate loss
    model, history = train_masked_targets(
        ToyNodeModel(), X, Y, X, Y, np.eye(3), np.array([0, 2]),
        max_epochs=5, patience=2, batch_size=5, device="cpu",
    )
    assert history.best_epoch >= 1
    assert abs(float(model.scale.detach())) < .05




def test_masked_training_excludes_unobserved_target_labels():
    X = np.ones((10, 2, 3), dtype=np.float32)
    Y = np.zeros((10, 1, 3), dtype=np.float32)
    Y[:, :, 0] = 1000.0
    observed = np.ones_like(Y, dtype=bool)
    observed[:, :, 0] = False
    model, _ = train_masked_targets(
        ToyNodeModel(), X, Y, X, Y, np.eye(3), np.array([0, 2]),
        target_observed_train=observed, target_observed_validation=observed,
        max_epochs=5, patience=2, batch_size=5, device="cpu",
    )
    assert abs(float(model.scale.detach())) < .05
