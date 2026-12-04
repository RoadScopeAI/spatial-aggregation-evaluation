"""Add crossed-bootstrap absolute-MAE intervals to fixed-target evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts"
OUTPUT = ROOT / "artifacts" / "extensions" / "absolute_mae_intervals.csv"
N_BOOTSTRAP = 5_000


def crossed_intervals(
    observed: np.ndarray, alternative: np.ndarray, random_seed: int
) -> dict[str, float]:
    rng = np.random.default_rng(random_seed)
    n_targets, n_seeds = observed.shape
    observed_draws = np.empty(N_BOOTSTRAP)
    alternative_draws = np.empty(N_BOOTSTRAP)
    difference_draws = np.empty(N_BOOTSTRAP)
    for draw in range(N_BOOTSTRAP):
        targets = rng.integers(0, n_targets, n_targets)
        seeds = rng.integers(0, n_seeds, n_seeds)
        index = np.ix_(targets, seeds)
        observed_draws[draw] = observed[index].mean()
        alternative_draws[draw] = alternative[index].mean()
        difference_draws[draw] = (alternative - observed)[index].mean()
    return {
        "observed_mae_mph": observed.mean(),
        "observed_ci_low": np.quantile(observed_draws, 0.025),
        "observed_ci_high": np.quantile(observed_draws, 0.975),
        "graph_off_mae_mph": alternative.mean(),
        "graph_off_ci_low": np.quantile(alternative_draws, 0.025),
        "graph_off_ci_high": np.quantile(alternative_draws, 0.975),
        "difference_mph": (alternative - observed).mean(),
        "difference_ci_low": np.quantile(difference_draws, 0.025),
        "difference_ci_high": np.quantile(difference_draws, 0.975),
    }


def main() -> None:
    rows = []
    for path in sorted(SOURCE.glob("fixed_target_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        dataset, model = path.stem.removeprefix("fixed_target_").rsplit("_", 1)
        target_sets = sorted({record["target_set_id"] for record in payload["contrasts"]["graph_off"]["by_context"][payload["contexts"][0].__str__()]["paired_records"]})
        seeds = sorted({int(record["training_seed"]) for record in payload["contrasts"]["graph_off"]["by_context"][str(payload["contexts"][0])]["paired_records"]})
        for context_index, context in enumerate(payload["contexts"]):
            records = payload["contrasts"]["graph_off"]["by_context"][str(context)]["paired_records"]
            index = {(record["target_set_id"], int(record["training_seed"])): record for record in records}
            observed = np.array([[index[target, seed]["observed_error"] for seed in seeds] for target in target_sets])
            alternative = np.array([[index[target, seed]["alternative_error"] for seed in seeds] for target in target_sets])
            row = {
                "dataset": dataset,
                "model": model,
                "context_nodes": context,
                "n_target_sets": len(target_sets),
                "n_training_seeds": len(seeds),
                "n_bootstrap": N_BOOTSTRAP,
                "random_seed": int(payload["random_seed"]) + 10_000 + context_index,
                **crossed_intervals(observed, alternative, int(payload["random_seed"]) + 10_000 + context_index),
            }
            rows.append(row)
    rows.sort(key=lambda row: (row["dataset"], row["model"], row["context_nodes"]))
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
