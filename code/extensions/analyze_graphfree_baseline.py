"""Analyze a graph-free context-aware attention baseline against GWN controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_multiset_fixed_task import (
    _crossed_mean_interval,
    _crossed_trend_inference,
    analyze_multiset_fixed_task,
)


def load_records(directory: Path, variant: str) -> list[dict]:
    records = []
    for path in directory.glob("*.result.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("graph_variant") == variant:
            payload["_source_path"] = str(path)
            records.append(payload)
    return records


def cube(records: list[dict], contexts: list[int]) -> np.ndarray:
    target_sets = sorted({record["target_set_id"] for record in records})
    seeds = sorted({int(record["training_seed"]) for record in records})
    index = {
        (record["target_set_id"], int(record["training_seed"]), int(record["context_nodes"])): record
        for record in records
    }
    values = np.array([
        [[index[target, seed, context]["fixed_target_raw_mae_mph"] for context in contexts] for seed in seeds]
        for target in target_sets
    ])
    if len(target_sets) != 8 or len(seeds) != 5 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("expected a complete finite 8-target-set x 5-seed cube")
    return values


def absolute_summary(records: list[dict], contexts: list[int], random_seed: int) -> dict:
    values = cube(records, contexts)
    log_context = np.log(np.asarray(contexts, dtype=float))
    trend = _crossed_trend_inference(log_context, values, n_bootstrap=5000, random_seed=random_seed)
    by_context = {}
    for index, context in enumerate(contexts):
        mean, low, high = _crossed_mean_interval(values[:, :, index], n_bootstrap=5000, random_seed=random_seed + 100 + index)
        by_context[str(context)] = {"mae": mean, "ci": [low, high]}
    return {
        "by_context": by_context,
        "log_context_mae_trend": trend["estimate"],
        "log_context_mae_trend_ci": [trend["ci_low"], trend["ci_high"]],
        "positive_curve_fraction": float((np.asarray(trend["per_target_seed_values"]) > 1e-10).mean()),
    }


def comparison_summary(payload: dict, full_support: int) -> dict:
    contrast = payload["contrasts"]["graph_free"]
    trend = contrast["crossed_log_context_trend"]
    full = contrast["by_context"][str(full_support)]
    return {
        "trend_pp_per_log_node": trend["estimate"],
        "trend_ci": [trend["ci_low"], trend["ci_high"]],
        "positive_curve_fraction": trend["positive_pair_fraction"],
        "full_uplift": full["mean_uplift"],
        "full_uplift_ci": [full["ci_low"], full["ci_high"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--adaptive-root", type=Path, required=True)
    parser.add_argument("--graphfree-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    for dataset_index, (dataset, slug, full_support) in enumerate((("METR-LA", "metr_la", 207), ("PeMS-Bay", "pems_bay", 325))):
        contexts = [full_support, 160, 80, 40, 20]
        graphfree = load_records(args.graphfree_root / slug, "graph_free")
        if len(graphfree) != 200:
            raise ValueError(f"{dataset}: expected 200 graph-free cells, got {len(graphfree)}")
        absolute = absolute_summary(graphfree, contexts, 3200 + dataset_index)
        comparisons = []
        for reference_index, (reference, directory) in enumerate((
            ("fixed_gwn", args.original_root / f"revision_fixed_target_{slug}_gwn"),
            ("adaptive_gwn", args.adaptive_root / slug),
        )):
            observed = load_records(directory, "observed")
            if len(observed) != 200:
                raise ValueError(f"{dataset}/{reference}: expected 200 observed cells, got {len(observed)}")
            payload = analyze_multiset_fixed_task(
                observed + graphfree,
                contexts=contexts,
                variants=("graph_free",),
                n_bootstrap=5000,
                random_seed=3300 + 10 * dataset_index + reference_index,
            )
            comparisons.append({
                "reference_model": reference,
                "uplift_definition": "1 - observed_GWN_MAE / graph_free_attention_MAE; positive favors the GWN reference",
                **comparison_summary(payload, full_support),
            })
        detailed = {"dataset": dataset, "graph_free_absolute": absolute, "comparisons": comparisons}
        args.output.with_name(f"graphfree_{slug}_analysis.json").write_text(json.dumps(detailed, indent=2) + "\n")
        summaries.append(detailed)
        print(f"analyzed {dataset}", flush=True)
    args.output.write_text(json.dumps({
        "model": "graph-free context-aware LSTM+GAT with a full attention mask",
        "interpretation": "GWN-versus-graph-free contrasts are cross-architecture paired comparisons, not within-architecture graph interventions.",
        "summaries": summaries,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
