"""Crossed hierarchy/seed analysis for direct-coarse versus fine-project controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from crossed_inference import crossed_paired_slope_difference, crossed_slope_inference


def load_rows(directory: Path, dataset: str) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.common_support.result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("dataset") == dataset and payload.get("model_kind") == "dcrnn":
            payload["_path"] = str(path)
            rows.append(payload)
    if not rows:
        raise ValueError(f"no common-support rows for {dataset}")
    return rows


def metric_cube(
    rows: list[dict], metric: str, supports: list[int], partitions: list[str], seeds: list[int],
) -> np.ndarray:
    lookup = {}
    expected = {
        (partition, int(seed), int(support))
        for partition in partitions for seed in seeds for support in supports
    }
    for row in rows:
        key = (row["partition_id"], int(row["training_seed"]), int(row["coarse_support_count"]))
        if key in lookup:
            raise ValueError(f"duplicate common-support row: {key}")
        lookup[key] = row
    unexpected = sorted(set(lookup) - expected)
    if unexpected:
        raise ValueError(f"unexpected common-support cells: {unexpected[:10]}")
    cube = np.empty((len(partitions), len(seeds), len(supports)), dtype=float)
    missing = []
    for hi, partition in enumerate(partitions):
        for si, seed in enumerate(seeds):
            for ki, support in enumerate(supports):
                key = (partition, seed, support)
                if key not in lookup:
                    missing.append(key)
                    continue
                row = lookup[key]
                if row.get("comparison_target_semantics") != "identical_direct_coarse_raw_unit_target":
                    raise ValueError(f"target semantics contract failed for {key}")
                if row.get("comparison_mask_semantics") != "identical_direct_coarse_all_contributors_observed_mask":
                    raise ValueError(f"mask semantics contract failed for {key}")
                if tuple(row.get("reported_weightings", ())) != ("equal_coarse_cell", "fine_sensor_count"):
                    raise ValueError(f"weighting contract failed for {key}")
                if int(row.get("test_window_count", 0)) <= 0 or int(row.get("observed_target_count", 0)) <= 0:
                    raise ValueError(f"evaluation population contract failed for {key}")
                if float(row.get("fine_projection_target_max_abs_difference", float("inf"))) > 1e-4:
                    raise ValueError(f"target alignment failed for {key}")
                cube[hi, si, ki] = float(row[metric])
    if missing:
        raise ValueError(f"incomplete common-support cube; first missing cells: {missing[:10]}")
    if not np.isfinite(cube).all() or np.any(cube <= 0):
        raise ValueError("common-support metric cube must be positive and finite")
    return cube


def inference_payload(inference, partitions: list[str], seeds: list[int]) -> dict:
    slopes = inference.curve_slopes
    curve_records = [
        {
            "partition_id": partition,
            "training_seed": int(seed),
            "slope": float(slopes[partition_index * len(seeds) + seed_index]),
        }
        for partition_index, partition in enumerate(partitions)
        for seed_index, seed in enumerate(seeds)
    ]
    return {
        "estimate": float(inference.estimate),
        "ci_low": float(inference.ci_low),
        "ci_high": float(inference.ci_high),
        "curve_slopes": slopes.tolist(),
        "curve_records": curve_records,
        "curve_slope_mean": float(slopes.mean()),
        "curve_slope_std": float(slopes.std(ddof=1)),
        "curve_slope_min": float(slopes.min()),
        "curve_slope_max": float(slopes.max()),
        "leave_one_hierarchy_out": inference.leave_one_hierarchy_out.tolist(),
        "leave_one_seed_out": inference.leave_one_seed_out.tolist(),
        "leave_one_support_out": inference.leave_one_support_out.tolist(),
    }


def crossed_support_effects(
    direct: np.ndarray, projected: np.ndarray, supports: list[int],
    partitions: list[str], seeds: list[int], *,
    n_bootstrap: int, random_seed: int,
) -> dict:
    difference = direct - projected
    ratio = direct / projected
    n_hierarchies, n_seeds, _ = direct.shape
    rng = np.random.default_rng(random_seed)
    outputs = {}
    for support_index, support in enumerate(supports):
        draws = np.empty(n_bootstrap, dtype=float)
        for draw in range(n_bootstrap):
            hierarchy_draw = rng.integers(0, n_hierarchies, n_hierarchies)
            seed_draw = rng.integers(0, n_seeds, n_seeds)
            draws[draw] = difference[np.ix_(hierarchy_draw, seed_draw, [support_index])].mean()
        values = difference[:, :, support_index]
        leave_hierarchy = [
            float(np.delete(values, index, axis=0).mean())
            for index in range(n_hierarchies)
        ]
        leave_seed = [
            float(np.delete(values, index, axis=1).mean())
            for index in range(n_seeds)
        ]
        outputs[str(support)] = {
            "direct_minus_fine_project_mean": float(values.mean()),
            "direct_minus_fine_project_std": float(values.std(ddof=1)),
            "direct_minus_fine_project_min": float(values.min()),
            "direct_minus_fine_project_max": float(values.max()),
            "direct_over_fine_project_mean": float(ratio[:, :, support_index].mean()),
            "ci_low": float(np.quantile(draws, 0.025)),
            "ci_high": float(np.quantile(draws, 0.975)),
            "leave_one_hierarchy_out": leave_hierarchy,
            "leave_one_seed_out": leave_seed,
            "paired_values": values.ravel().tolist(),
            "paired_records": [
                {
                    "partition_id": partition,
                    "training_seed": int(seed),
                    "direct_coarse_mae": float(direct[partition_index, seed_index, support_index]),
                    "fine_then_project_mae": float(projected[partition_index, seed_index, support_index]),
                    "direct_minus_fine_project": float(difference[partition_index, seed_index, support_index]),
                    "direct_over_fine_project": float(ratio[partition_index, seed_index, support_index]),
                }
                for partition_index, partition in enumerate(partitions)
                for seed_index, seed in enumerate(seeds)
            ],
        }
    return outputs


def analyze(
    rows: list[dict], supports: list[int], partitions: list[str], seeds: list[int], *,
    n_bootstrap: int = 5_000, random_seed: int = 0,
) -> dict:
    direct = metric_cube(rows, "direct_coarse_mae_equal", supports, partitions, seeds)
    projected = metric_cube(rows, "fine_then_project_mae_equal", supports, partitions, seeds)
    counts = np.asarray(supports)
    return {
        "analysis_type": "crossed_common_support_direct_vs_fine_project",
        "estimand_definitions": {
            "direct_coarse_slope": (
                "mean complete-curve slope of log(direct-coarse MAE) versus log(reporting support count)"
            ),
            "fine_then_project_slope": (
                "mean complete-curve slope of log(fine-then-project MAE) versus log(reporting support count)"
            ),
            "paired_ratio_slope": (
                "mean complete-curve slope of log(direct-coarse MAE / fine-then-project MAE) versus "
                "log(reporting support count), algebraically equal to the paired direct-minus-projected "
                "slope difference"
            ),
            "paired_effect_by_support": (
                "paired direct-coarse minus fine-then-project MAE on an identical reporting target"
            ),
        },
        "n_bootstrap": n_bootstrap,
        "random_seed": random_seed,
        "support_counts": supports,
        "partition_ids": partitions,
        "training_seeds": seeds,
        "complete_curve_count": len(partitions) * len(seeds),
        "bootstrap_unit": "hierarchy and training seed resampled as crossed factors",
        "direct_coarse_slope": inference_payload(crossed_slope_inference(
            counts, direct, n_bootstrap=n_bootstrap, random_seed=random_seed,
        ), partitions, seeds),
        "fine_then_project_slope": inference_payload(crossed_slope_inference(
            counts, projected, n_bootstrap=n_bootstrap, random_seed=random_seed + 1,
        ), partitions, seeds),
        "paired_ratio_slope": inference_payload(crossed_paired_slope_difference(
            counts, direct, projected, n_bootstrap=n_bootstrap, random_seed=random_seed + 2,
        ), partitions, seeds),
        "paired_effect_by_support": crossed_support_effects(
            direct, projected, supports, partitions, seeds,
            n_bootstrap=n_bootstrap, random_seed=random_seed + 3,
        ),
        "claim_boundary": (
            "The paired contrast compares representations on the same reporting target. It does not identify "
            "the source of a difference without matched compute/capacity controls."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("METR-LA", "PeMS-Bay"), required=True)
    parser.add_argument("--supports", type=int, nargs="+", default=[20, 40, 80, 160])
    parser.add_argument("--partitions", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--bootstrap", type=int, default=5_000)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze(
        load_rows(args.results_dir, args.dataset), args.supports, args.partitions, args.seeds,
        n_bootstrap=args.bootstrap, random_seed=args.random_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
