from __future__ import annotations

import numpy as np
import pytest
import torch

from clean_experiment_runner import TrainingConfig, build_model, set_seed


def make_model(adjacency: np.ndarray):
    return build_model(
        "graph_free_attention", 5, 3, adjacency,
        TrainingConfig(hidden_dim=8), graph_variant="graph_free",
    )


def test_full_attention_uses_context_but_not_road_graph() -> None:
    torch.manual_seed(11)
    x = torch.randn(2, 12, 5)
    set_seed(7)
    first = make_model(np.eye(5, dtype=np.float32))
    set_seed(7)
    second = make_model(np.full((5, 5), 0.25, dtype=np.float32))
    first.eval()
    second.eval()
    with torch.no_grad():
        first_output = first(x)
        second_output = second(x)
        changed = x.clone()
        changed[:, :, 1] += 1.0
        changed_output = first(changed)
    torch.testing.assert_close(first_output, second_output)
    assert first_output.shape == (2, 3, 5)
    assert (changed_output - first_output).abs().max() > 1e-6
    attention = first.extract_attention(x)
    assert attention
    for weights in attention:
        assert torch.isfinite(weights).all()
        torch.testing.assert_close(weights.sum(dim=2), torch.ones_like(weights.sum(dim=2)))
        assert (weights > 0).any()


def test_graph_free_variant_is_required() -> None:
    with pytest.raises(ValueError, match="graph_free variant"):
        build_model(
            "graph_free_attention", 5, 3, np.eye(5, dtype=np.float32),
            TrainingConfig(), graph_variant="observed",
        )
