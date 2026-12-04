"""Validate one fixed-target rebuttal-extension result cell."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target-set-id", required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--context-nodes", type=int, required=True)
    parser.add_argument("--graph-variant", required=True)
    parser.add_argument("--shuffle-seed", type=int, required=True)
    args = parser.parse_args()
    for path in (args.result, args.audit, args.history):
        if not path.is_file():
            raise FileNotFoundError(path)
    result = json.loads(args.result.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    history = json.loads(args.history.read_text(encoding="utf-8"))
    expected = {
        "dataset": args.dataset,
        "model_kind": args.model,
        "target_set_id": args.target_set_id,
        "training_seed": args.training_seed,
        "context_nodes": args.context_nodes,
        "graph_variant": args.graph_variant,
        "shuffle_seed": args.shuffle_seed,
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"{key}: expected {value!r}, got {result.get(key)!r}")
    if not math.isfinite(float(result["fixed_target_raw_mae_mph"])) or float(result["fixed_target_raw_mae_mph"]) <= 0:
        raise ValueError("invalid fixed-target raw MAE")
    if not math.isfinite(float(audit["train_wall_time_sec"])) or float(audit["train_wall_time_sec"]) < 0:
        raise ValueError("invalid training time")
    if not history.get("train_loss") or not history.get("validation_loss"):
        raise ValueError("incomplete training history")


if __name__ == "__main__":
    main()
