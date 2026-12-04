"""Analyze multi-permutation and adaptive-GWN rebuttal extensions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_multiset_fixed_task import analyze_multiset_fixed_task


def load_records(directory: Path, variant: str) -> list[dict]:
    records = []
    for path in directory.glob("*.result.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("graph_variant") == variant:
            payload["_source_path"] = str(path)
            records.append(payload)
    return records


def summarize(payload: dict, variant: str, full_support: int) -> dict:
    contrast = payload["contrasts"][variant]
    trend = contrast["crossed_log_context_trend"]
    full = contrast["by_context"][str(full_support)]
    return {
        "trend_pp_per_log_node": trend["estimate"],
        "trend_ci": [trend["ci_low"], trend["ci_high"]],
        "positive_curve_fraction": trend["positive_pair_fraction"],
        "full_uplift": full["mean_uplift"],
        "full_uplift_ci": [full["ci_low"], full["ci_high"]],
    }


def analyze_permutation(args: argparse.Namespace) -> None:
    observed = load_records(args.original_results, "observed")
    if len(observed) != 200:
        raise ValueError(f"expected 200 original observed cells, got {len(observed)}")
    summaries = []
    for seed in range(5):
        directory = args.original_results if seed == 0 else args.extension_root / f"seed_{seed}"
        shuffled = load_records(directory, "shuffled")
        if len(shuffled) != 200:
            raise ValueError(f"expected 200 shuffled cells for seed {seed}, got {len(shuffled)}")
        payload = analyze_multiset_fixed_task(
            observed + shuffled,
            contexts=[325, 160, 80, 40, 20],
            variants=("shuffled",),
            n_bootstrap=5000,
            random_seed=1803 + seed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.with_name(f"permutation_seed_{seed}.json").write_text(json.dumps(payload, indent=2) + "\n")
        summaries.append({"permutation_seed": seed, **summarize(payload, "shuffled", 325)})
    output = {
        "dataset": "PeMS-Bay",
        "model": "gwn",
        "permutation_count": 5,
        "inference": "Each permutation has an independent 5,000-replicate crossed target-set x training-seed analysis; no permutation-factor bootstrap is claimed.",
        "all_trends_positive": all(row["trend_pp_per_log_node"] > 0 for row in summaries),
        "all_trend_cis_above_zero": all(row["trend_ci"][0] > 0 for row in summaries),
        "summaries": summaries,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


def analyze_adaptive(args: argparse.Namespace) -> None:
    summaries = []
    for index, (dataset, slug, full_support) in enumerate((("METR-LA", "metr_la", 207), ("PeMS-Bay", "pems_bay", 325))):
        directory = args.results_root / slug
        observed = load_records(directory, "observed")
        graph_off = load_records(directory, "graph_off")
        if len(observed) != 200 or len(graph_off) != 200:
            raise ValueError(f"{dataset}: expected 200 observed and 200 graph-off cells, got {len(observed)} and {len(graph_off)}")
        observed_index = {(r["target_set_id"], r["training_seed"], r["context_nodes"]): r for r in observed}
        matched = 0
        for record in graph_off:
            key = (record["target_set_id"], record["training_seed"], record["context_nodes"])
            other = observed_index[key]
            if record["resource_audit"]["parameters"]["total_trainable_parameters"] == other["resource_audit"]["parameters"]["total_trainable_parameters"]:
                matched += 1
        if matched != 200:
            raise ValueError(f"{dataset}: parameter counts match in only {matched}/200 groups")
        payload = analyze_multiset_fixed_task(
            observed + graph_off,
            contexts=[full_support, 160, 80, 40, 20],
            variants=("graph_off",),
            n_bootstrap=5000,
            random_seed=2800 + index,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.with_name(f"adaptive_{slug}.json").write_text(json.dumps(payload, indent=2) + "\n")
        summaries.append({
            "dataset": dataset,
            "parameter_match_groups": matched,
            "adaptive_note": "Both variants retain adaptive parameters; graph-off suppresses adaptive output and uses zero explicit adjacency.",
            **summarize(payload, "graph_off", full_support),
        })
    output = {
        "model": "adaptive-augmented GWN",
        "inference": "5,000-replicate crossed target-set x training-seed intervals per dataset.",
        "summaries": summaries,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    permutation = subparsers.add_parser("permutation")
    permutation.add_argument("--original-results", type=Path, required=True)
    permutation.add_argument("--extension-root", type=Path, required=True)
    permutation.add_argument("--output", type=Path, required=True)
    permutation.set_defaults(handler=analyze_permutation)
    adaptive = subparsers.add_parser("adaptive")
    adaptive.add_argument("--results-root", type=Path, required=True)
    adaptive.add_argument("--output", type=Path, required=True)
    adaptive.set_defaults(handler=analyze_adaptive)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
