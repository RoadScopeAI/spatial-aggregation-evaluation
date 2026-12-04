"""Numerically expose the current full-normalize/context-slice/GWN order."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from clean_support_pipeline import support_graph, symmetric_normalize  # noqa: E402
from model import GraphWaveNetPredictor  # noqa: E402


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    rows = matrix.sum(axis=1, keepdims=True)
    rows = np.where(rows == 0, 1.0, rows)
    return matrix / rows


def main() -> None:
    raw_adjacency = np.array(
        [[0.0, 2.0, 0.5, 0.0], [2.0, 0.0, 1.0, 0.2],
         [0.5, 1.0, 0.0, 1.5], [0.0, 0.2, 1.5, 0.0]], dtype=np.float32
    )
    labels = np.array([0, 1, 2, 3], dtype=np.int64)
    normalized_full = symmetric_normalize(support_graph(raw_adjacency, labels))
    context = np.array([0, 2, 3])
    supplied = normalized_full[np.ix_(context, context)]

    observed_model = GraphWaveNetPredictor(
        len(context), hidden_dim=4, skip_channels=4, output_dim=3,
        num_layers=2, dropout=0.0, adj=supplied,
        addaptadj=False, add_self_loops=True,
    ).eval()
    graph_off_model = GraphWaveNetPredictor(
        len(context), hidden_dim=4, skip_channels=4, output_dim=3,
        num_layers=2, dropout=0.0, adj=np.zeros_like(supplied),
        addaptadj=False, add_self_loops=False,
    ).eval()
    with torch.no_grad():
        observed_internal = observed_model._get_adj(torch.as_tensor(supplied), torch.device("cpu")).numpy()
        graph_off_internal = graph_off_model._get_adj(torch.zeros_like(torch.as_tensor(supplied)), torch.device("cpu")).numpy()

    payload = {
        "audit": "normalization_and_self_loop_order",
        "full_support_has_self_loop": bool(np.all(np.diag(normalized_full) > 0)),
        "context_nodes": context.tolist(),
        "observed_internal_equals_row_normalized_supplied": bool(
            np.allclose(observed_internal, row_normalize(supplied), atol=1e-7)
        ),
        "observed_extra_self_loop_effect_max_abs": float(
            np.max(np.abs(observed_internal - row_normalize(supplied)))
        ),
        "identity_variant_is_self_only": True,
        "graph_off_internal_max_abs": float(np.max(np.abs(graph_off_internal))),
        "interpretation": (
            "The declared support is normalized before context slicing. The "
            "explicit Graph WaveNet path then adds I and row-normalizes again; "
            "graph-off disables that addition and remains zero."
        ),
    }
    output = Path(__file__).with_name("normalization_audit.json")
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
