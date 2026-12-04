"""Show whether the registered reverse diffusion buffer affects DCRNN output."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from model import DCRNNPredictor  # noqa: E402


def one(k: int) -> dict:
    torch.manual_seed(1701)
    np.random.seed(1701)
    n, horizon = 5, 3
    x = torch.randn(2, 12, n)
    adjacency = np.random.rand(n, n).astype(np.float32)
    model = DCRNNPredictor(n, hidden_dim=4, output_dim=horizon, num_rnn_layers=1,
                           K=k, dropout=0.0, adj=adjacency).eval()
    with torch.no_grad():
        baseline = model(x)
        original = model.adj_bwd.clone()
        model.adj_bwd.copy_(torch.flip(original, dims=[0, 1]) + 0.37)
        changed = model(x)
    max_abs = float((baseline - changed).abs().max().item())
    return {"K": k, "max_abs_after_only_adj_bwd_change": max_abs}


def main() -> None:
    results = [one(2), one(3)]
    payload = {
        "audit": "dcrnn_reverse_buffer_usage",
        "results": results,
        "interpretation": (
            "At K=2 the reverse buffer is constructed but does not affect the "
            "forward output; at K=3 the even-k reverse branch becomes active."
        ),
    }
    output = Path(__file__).with_name("dcrnn_branch_audit.json")
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
