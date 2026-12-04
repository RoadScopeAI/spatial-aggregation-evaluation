"""Deterministic operator-level invariance audit for the AAAI graph controls.

This is intentionally a static/forward-pass audit.  It does not use trained
checkpoints and therefore cannot replace a fixed-checkpoint prediction audit.
It verifies that, with adaptive adjacency disabled, identity and graph-off
controls do not route non-target node inputs into target outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from model import DCRNNPredictor, GraphWaveNetPredictor  # noqa: E402


def _build(kind: str, nodes: int, horizon: int, variant: str):
    zero = np.zeros((nodes, nodes), dtype=np.float32)
    identity = np.eye(nodes, dtype=np.float32)
    adjacency = zero if variant == "graph_off" else identity
    if kind == "dcrnn":
        model = DCRNNPredictor(nodes, hidden_dim=4, output_dim=horizon, dropout=0.0, adj=adjacency)
    elif kind == "gwn":
        model = GraphWaveNetPredictor(
            nodes, hidden_dim=4, skip_channels=4, output_dim=horizon,
            num_layers=3, dropout=0.0, adj=adjacency,
            addaptadj=False, add_self_loops=variant != "graph_off",
        )
    else:
        raise ValueError(kind)
    return model.eval()


def _copy_node_agnostic_weights(source, target) -> None:
    """Copy shared weights while excluding size-dependent adjacency buffers."""
    source_state = source.state_dict()
    target_state = target.state_dict()
    copied = {}
    for name, value in source_state.items():
        if name in {"adj_fwd", "adj_bwd", "adj_predefined", "adj_norm"}:
            continue
        if name in target_state and target_state[name].shape == value.shape:
            copied[name] = value
    target_state.update(copied)
    target.load_state_dict(target_state)


def _max_abs_and_relative(left: torch.Tensor, right: torch.Tensor) -> tuple[float, float]:
    delta = (left - right).abs()
    max_abs = float(delta.max().item())
    denom = float(right.abs().max().item())
    return max_abs, max_abs / max(denom, 1e-12)


def run_one(kind: str, variant: str, seed: int = 1701) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    nodes, extra_nodes, lookback, horizon, batch = 5, 2, 12, 3, 4
    target_positions = torch.tensor([0, 2], dtype=torch.long)
    non_target_positions = torch.tensor([1, 3, 4], dtype=torch.long)

    x = torch.randn(batch, lookback, nodes)
    model = _build(kind, nodes, horizon, variant)
    adjacency = torch.zeros(nodes, nodes) if variant == "graph_off" else torch.eye(nodes)
    with torch.no_grad():
        baseline = model(x, adjacency)[:, :, target_positions]
        perturbed_x = x.clone()
        perturbed_x[:, :, non_target_positions] += 7.0
        perturbed = model(perturbed_x, adjacency)[:, :, target_positions]
    perturb_abs, perturb_rel = _max_abs_and_relative(baseline, perturbed)

    # Same weights, with two additional context nodes.  The graph is still
    # graph-off or identity, so extra nodes should not affect the original
    # target nodes.
    expanded = _build(kind, nodes + extra_nodes, horizon, variant)
    _copy_node_agnostic_weights(model, expanded)
    x_expanded = torch.randn(batch, lookback, nodes + extra_nodes)
    x_expanded[:, :, :nodes] = x
    adjacency_expanded = (
        torch.zeros(nodes + extra_nodes, nodes + extra_nodes)
        if variant == "graph_off"
        else torch.eye(nodes + extra_nodes)
    )
    with torch.no_grad():
        expanded_out = expanded(x_expanded, adjacency_expanded)[:, :, target_positions]
    context_abs, context_rel = _max_abs_and_relative(baseline, expanded_out)

    return {
        "model": kind,
        "graph_variant": variant,
        "seed": seed,
        "target_positions": target_positions.tolist(),
        "non_target_positions": non_target_positions.tolist(),
        "non_target_perturbation": {"max_abs": perturb_abs, "max_relative": perturb_rel},
        "added_context": {"max_abs": context_abs, "max_relative": context_rel},
        "tolerance": 1e-6,
        "pass": max(perturb_abs, perturb_rel, context_abs, context_rel) <= 1e-6,
        "scope": "operator-level eval-mode audit; no trained checkpoint, labels, masks, or optimizer state",
    }


def main() -> None:
    results = [run_one(kind, variant) for kind in ("dcrnn", "gwn") for variant in ("graph_off", "identity")]
    payload = {
        "audit": "graph_invariance_operator_level",
        "code_root": str(CODE),
        "results": results,
        "all_pass": all(item["pass"] for item in results),
        "interpretation": (
            "Under the active implementations, graph-off and identity do not route "
            "non-target inputs into target outputs in eval mode. This does not "
            "replace a trained-checkpoint audit."
        ),
    }
    output = Path(__file__).with_name("invariance_audit.json")
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
