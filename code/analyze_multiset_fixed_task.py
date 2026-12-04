"""Crossed target-set/seed inference for fixed-target graph controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_records(directory: str | Path, *, dataset: str, model: str) -> list[dict]:
    records = []
    for path in Path(directory).rglob("*.result.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("dataset") == dataset and payload.get("model_kind") == model:
            payload["_source_path"] = str(path)
            records.append(payload)
    if not records:
        raise ValueError("no matching fixed-target records")
    return records


def _metric(records: list[dict]) -> str:
    candidates = ("fixed_target_raw_mae_mph", "fixed_target_raw_mae_flow")
    found = [name for name in candidates if all(name in record for record in records)]
    if len(found) != 1:
        raise ValueError("records do not share one declared raw-unit fixed-target metric")
    return found[0]


def _crossed_mean_interval(cube: np.ndarray, *, n_bootstrap: int, random_seed: int) -> tuple[float, float, float]:
    if cube.ndim != 2 or not np.isfinite(cube).all():
        raise ValueError("paired target-set/seed cube must be complete and finite")
    rng = np.random.default_rng(random_seed)
    n_targets, n_seeds = cube.shape
    draws = np.empty(n_bootstrap)
    for draw in range(n_bootstrap):
        targets = rng.integers(0, n_targets, n_targets)
        seeds = rng.integers(0, n_seeds, n_seeds)
        draws[draw] = cube[np.ix_(targets, seeds)].mean()
    return float(cube.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def _trend_slope(log_context: np.ndarray, curve: np.ndarray) -> float:
    return float(np.polyfit(log_context, curve, 1)[0])


def _crossed_trend_inference(
    log_context: np.ndarray,
    cube: np.ndarray,
    *,
    n_bootstrap: int,
    random_seed: int,
) -> dict:
    """Infer an uplift trend while resampling target set and seed as crossed factors."""
    if cube.ndim != 3 or cube.shape[-1] != len(log_context) or not np.isfinite(cube).all():
        raise ValueError("complete finite target-set/seed/context cube required")
    n_targets, n_seeds, n_contexts = cube.shape
    if n_targets < 2 or n_seeds < 2 or n_contexts < 4:
        raise ValueError("trend inference requires >=2 target sets, >=2 seeds, and >=4 contexts")
    slope_matrix = np.array([
        [_trend_slope(log_context, cube[target, seed]) for seed in range(n_seeds)]
        for target in range(n_targets)
    ])
    per_pair = slope_matrix.reshape(-1)
    estimate = float(per_pair.mean())
    rng = np.random.default_rng(random_seed)
    draws = np.empty(n_bootstrap)
    for draw in range(n_bootstrap):
        targets = rng.integers(0, n_targets, n_targets)
        seeds = rng.integers(0, n_seeds, n_seeds)
        draws[draw] = slope_matrix[np.ix_(targets, seeds)].mean()
    leave_target = [
        float(np.delete(slope_matrix, index, axis=0).mean())
        for index in range(n_targets)
    ]
    leave_seed = [
        float(np.delete(slope_matrix, index, axis=1).mean())
        for index in range(n_seeds)
    ]
    leave_context = [
        float(np.mean([
            _trend_slope(np.delete(log_context, index), np.delete(cube[target, seed], index))
            for target in range(n_targets) for seed in range(n_seeds)
        ]))
        for index in range(n_contexts)
    ]
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(draws, .025)),
        "ci_high": float(np.quantile(draws, .975)),
        "per_target_seed_values": per_pair.tolist(),
        "mean": float(per_pair.mean()),
        "std": float(per_pair.std(ddof=1)),
        "minimum": float(per_pair.min()),
        "maximum": float(per_pair.max()),
        "leave_one_target_set_out": leave_target,
        "leave_one_seed_out": leave_seed,
        "leave_one_context_out": leave_context,
    }


def analyze_multiset_fixed_task(
    records: list[dict],
    *,
    contexts: list[int],
    variants: tuple[str, ...] = ("identity", "shuffled", "graph_off"),
    n_bootstrap: int = 5_000,
    random_seed: int = 0,
) -> dict:
    metric = _metric(records)
    target_sets = sorted({str(record["target_set_id"]) for record in records})
    seeds = sorted({int(record["training_seed"]) for record in records})
    expected = {
        (target_set, seed, context, variant)
        for target_set in target_sets for seed in seeds for context in contexts
        for variant in ("observed",) + variants
    }
    index: dict[tuple[str, int, int, str], dict] = {}
    duplicates = []
    for record in records:
        key = (
            str(record["target_set_id"]), int(record["training_seed"]),
            int(record["context_nodes"]), str(record["graph_variant"]),
        )
        if key in index:
            duplicates.append((key, index[key]["_source_path"], record["_source_path"]))
        index[key] = record
    missing = sorted(expected - set(index))
    unexpected = sorted(set(index) - expected)
    if missing or duplicates or unexpected:
        raise ValueError(
            f"fixed-target cube invalid: missing={len(missing)}, duplicates={len(duplicates)}, "
            f"unexpected={len(unexpected)}"
        )
    contrasts = {}
    log_context = np.log(np.asarray(contexts, dtype=float))
    for variant_index, variant in enumerate(variants):
        delta = np.empty((len(target_sets), len(seeds), len(contexts)))
        uplift = np.empty_like(delta)
        for ti, target_set in enumerate(target_sets):
            for si, seed in enumerate(seeds):
                for ci, context in enumerate(contexts):
                    observed = float(index[(target_set, seed, context, "observed")][metric])
                    alternative = float(index[(target_set, seed, context, variant)][metric])
                    if alternative <= 0:
                        raise ValueError("alternative error must be positive")
                    delta[ti, si, ci] = alternative - observed
                    uplift[ti, si, ci] = 1.0 - observed / alternative
        by_context = {}
        for ci, context in enumerate(contexts):
            mean, low, high = _crossed_mean_interval(
                uplift[:, :, ci], n_bootstrap=n_bootstrap,
                random_seed=random_seed + 100 * variant_index + ci,
            )
            paired_records = []
            for ti, target_set in enumerate(target_sets):
                for si, seed in enumerate(seeds):
                    observed_error = float(index[(target_set, seed, context, "observed")][metric])
                    alternative_error = float(index[(target_set, seed, context, variant)][metric])
                    paired_records.append({
                        "target_set_id": target_set,
                        "training_seed": seed,
                        "observed_error": observed_error,
                        "alternative_error": alternative_error,
                        "raw_error_difference": float(delta[ti, si, ci]),
                        "uplift": float(uplift[ti, si, ci]),
                    })
            target_set_means = {
                target_set: float(uplift[ti, :, ci].mean())
                for ti, target_set in enumerate(target_sets)
            }
            seed_means = {
                str(seed): float(uplift[:, si, ci].mean())
                for si, seed in enumerate(seeds)
            }
            by_context[str(context)] = {
                "mean_uplift": mean, "ci_low": low, "ci_high": high,
                "pair_values": uplift[:, :, ci].ravel().tolist(),
                "paired_records": paired_records,
                "target_set_means": target_set_means,
                "seed_means": seed_means,
                "positive_pair_fraction": float((uplift[:, :, ci] > 0).mean()),
                "mean_raw_error_difference": float(delta[:, :, ci].mean()),
            }
        per_target_set_context_curves = {
            target_set: {
                str(context): float(uplift[ti, :, ci].mean())
                for ci, context in enumerate(contexts)
            }
            for ti, target_set in enumerate(target_sets)
        }
        trend_payload = _crossed_trend_inference(
            log_context, uplift, n_bootstrap=n_bootstrap,
            random_seed=random_seed + 1000 + variant_index,
        )
        trend_matrix = np.array([
            [_trend_slope(log_context, uplift[ti, si]) for si in range(len(seeds))]
            for ti in range(len(target_sets))
        ])
        trend_payload["paired_records"] = [
            {
                "target_set_id": target_set,
                "training_seed": seed,
                "slope": float(trend_matrix[ti, si]),
            }
            for ti, target_set in enumerate(target_sets)
            for si, seed in enumerate(seeds)
        ]
        trend_payload["target_set_means"] = {
            target_set: float(trend_matrix[ti].mean())
            for ti, target_set in enumerate(target_sets)
        }
        trend_payload["seed_means"] = {
            str(seed): float(trend_matrix[:, si].mean())
            for si, seed in enumerate(seeds)
        }
        trend_zero_tolerance = 1e-10
        trend_payload["sign_tolerance"] = trend_zero_tolerance
        trend_payload["positive_pair_fraction"] = float((trend_matrix > trend_zero_tolerance).mean())
        trend_payload["negative_pair_fraction"] = float((trend_matrix < -trend_zero_tolerance).mean())
        trend_payload["near_zero_pair_fraction"] = float((np.abs(trend_matrix) <= trend_zero_tolerance).mean())
        contrasts[variant] = {
            "definition": f"1 - observed_error/{variant}_error; positive favors observed graph",
            "by_context": by_context,
            "per_target_set_context_curves": per_target_set_context_curves,
            "crossed_log_context_trend": trend_payload,
        }
    return {
        "analysis_type": "crossed_target_set_seed_fixed_target_graph_contrasts",
        "n_bootstrap": n_bootstrap,
        "random_seed": random_seed,
        "bootstrap_unit": "target set and training seed resampled as crossed factors",
        "metric": metric,
        "target_sets": target_sets,
        "training_seeds": seeds,
        "contexts": contexts,
        "complete_curve_count": len(target_sets) * len(seeds),
        "pair_count_per_context": len(target_sets) * len(seeds),
        "contrasts": contrasts,
        "claim_boundary": (
            "These are observed-graph contrasts under fixed targets. They estimate neither a universal "
            "graph-value bound nor support-changing aggregation effects."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", choices=("dcrnn", "gwn"), required=True)
    parser.add_argument("--contexts", type=int, nargs="+", required=True)
    parser.add_argument("--bootstrap", type=int, default=5_000)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = load_records(args.results_dir, dataset=args.dataset, model=args.model)
    payload = analyze_multiset_fixed_task(
        records, contexts=args.contexts,
        n_bootstrap=args.bootstrap, random_seed=args.random_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
