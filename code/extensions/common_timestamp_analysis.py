"""Rescore complete support curves on timestamps valid for every coarse target."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from crossed_inference import crossed_paired_slope_difference, crossed_slope_inference


FAMILIES = (
    ("METR-LA", "dcrnn", "formal_aggregation_metr_la_dcrnn", 207),
    ("METR-LA", "gwn", "formal_aggregation_metr_la_gwn", 207),
    ("PeMS-Bay", "dcrnn", "formal_aggregation_pems_bay_dcrnn", 325),
    ("PeMS-Bay", "gwn", "formal_aggregation_pems_bay_gwn", 325),
)
HIERARCHIES = ((0, 0.0), (101, 0.03), (202, 0.03), (303, 0.03), (404, 0.03))
SEEDS = (0, 1, 2, 3, 4)
COARSE_SUPPORT = 20
REQUIRED_ARRAYS = {
    "prediction", "target", "persistence", "target_observed", "target_start_indices"
}


def load_cell(directory: Path, stem: str) -> tuple[dict, dict[str, np.ndarray]]:
    result_path = directory / f"{stem}.result.json"
    prediction_path = directory / f"{stem}.prediction.npz"
    for path in (result_path, directory / f"{stem}.audit.json", directory / f"{stem}.history.json", prediction_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    with np.load(prediction_path, allow_pickle=False) as archive:
        if set(archive.files) != REQUIRED_ARRAYS:
            raise ValueError(f"invalid prediction arrays in {prediction_path}: {archive.files}")
        arrays = {name: archive[name] for name in REQUIRED_ARRAYS}
    n_windows, horizon, n_nodes = arrays["prediction"].shape
    for name in ("target", "persistence"):
        if arrays[name].shape != arrays["prediction"].shape:
            raise ValueError(f"shape mismatch in {prediction_path}")
    if arrays["target_observed"].shape != arrays["prediction"].shape:
        raise ValueError(f"mask shape mismatch in {prediction_path}")
    if arrays["target_start_indices"].shape != (n_windows,):
        raise ValueError(f"start-index shape mismatch in {prediction_path}")
    if not all(np.isfinite(arrays[name]).all() for name in ("prediction", "target", "persistence")):
        raise ValueError(f"non-finite values in {prediction_path}")
    native_model = np.abs(arrays["prediction"] - arrays["target"])[arrays["target_observed"]].mean()
    native_persistence = np.abs(arrays["persistence"] - arrays["target"])[arrays["target_observed"]].mean()
    if not np.isclose(native_model, result["raw_mae_equal"], atol=1e-6, rtol=0):
        raise ValueError(f"native model MAE mismatch in {stem}")
    if not np.isclose(native_persistence, result["persistence_mae_equal"], atol=1e-6, rtol=0):
        raise ValueError(f"native persistence MAE mismatch in {stem}")
    return result, arrays


def summarize(
    counts: np.ndarray,
    model_values: np.ndarray,
    persistence_values: np.ndarray,
    random_seed: int,
) -> dict:
    if model_values.shape[0] < 2 or model_values.shape[1] < 2:
        model_slopes = np.array([
            [np.polyfit(np.log(counts), np.log(curve), 1)[0] for curve in hierarchy]
            for hierarchy in model_values
        ])
        persistence_slopes = np.array([
            [np.polyfit(np.log(counts), np.log(curve), 1)[0] for curve in hierarchy]
            for hierarchy in persistence_values
        ])
        return {
            "model_slope": float(model_slopes.mean()),
            "model_ci": None,
            "persistence_slope": float(persistence_slopes.mean()),
            "persistence_ci": None,
            "model_minus_persistence": float((model_slopes - persistence_slopes).mean()),
            "model_minus_persistence_ci": None,
        }
    model = crossed_slope_inference(counts, model_values, n_bootstrap=5000, random_seed=random_seed)
    persistence = crossed_slope_inference(counts, persistence_values, n_bootstrap=5000, random_seed=random_seed + 1)
    difference = crossed_paired_slope_difference(
        counts, model_values, persistence_values, n_bootstrap=5000, random_seed=random_seed + 2
    )
    return {
        "model_slope": model.estimate,
        "model_ci": [model.ci_low, model.ci_high],
        "persistence_slope": persistence.estimate,
        "persistence_ci": [persistence.ci_low, persistence.ci_high],
        "model_minus_persistence": difference.estimate,
        "model_minus_persistence_ci": [difference.ci_low, difference.ci_high],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    hierarchies = HIERARCHIES[:1] if args.smoke else HIERARCHIES
    seeds = SEEDS[:1] if args.smoke else SEEDS
    supports = (20, 40, 80, 160)
    curves = []
    family_payloads = []
    reference_masks = {}
    for family_index, (dataset, model, directory_name, full_support) in enumerate(FAMILIES):
        directory = args.results_root / directory_name
        counts = np.array([*supports, full_support], dtype=float)
        native_model = np.empty((len(hierarchies), len(seeds), len(counts)))
        native_persistence = np.empty_like(native_model)
        common_model = np.empty_like(native_model)
        common_persistence = np.empty_like(native_model)
        common_pairs = np.empty((len(hierarchies), len(seeds)), dtype=int)
        for hi, (hierarchy_seed, jitter) in enumerate(hierarchies):
            partition = f"nested_agglomerative_j{jitter:.3f}_h{hierarchy_seed}"
            for si, training_seed in enumerate(seeds):
                cells = {}
                for ki, support in enumerate(counts):
                    support = int(support)
                    stem = f"{dataset}_{partition}_{model}_observed_k{support}_seed{training_seed}"
                    result, arrays = load_cell(directory, stem)
                    cells[support] = (result, arrays)
                    native_model[hi, si, ki] = result["raw_mae_equal"]
                    native_persistence[hi, si, ki] = result["persistence_mae_equal"]
                    reference = cells[COARSE_SUPPORT][1]
                    if not np.array_equal(arrays["target_start_indices"], reference["target_start_indices"]):
                        raise ValueError(f"test windows changed across supports: {stem}")
                coarse = cells[COARSE_SUPPORT][1]
                common_mask = coarse["target_observed"].all(axis=-1, keepdims=True)
                if not common_mask.any():
                    raise ValueError(f"empty common mask for {dataset} {partition} seed {training_seed}")
                mask_hash = hashlib.sha256(common_mask.tobytes()).hexdigest()
                mask_key = (dataset, partition)
                reference_hash = reference_masks.setdefault(mask_key, mask_hash)
                if mask_hash != reference_hash:
                    raise ValueError(f"common mask changed across models/seeds for {mask_key}")
                common_pairs[hi, si] = int(common_mask.sum())
                for ki, support in enumerate(counts):
                    support = int(support)
                    arrays = cells[support][1]
                    mask = np.broadcast_to(common_mask, arrays["prediction"].shape)
                    if not arrays["target_observed"][mask].all():
                        raise ValueError(f"coarse-complete timestamp is not fine-complete: {dataset} {partition} k{support}")
                    common_model[hi, si, ki] = np.abs(arrays["prediction"] - arrays["target"])[mask].mean()
                    common_persistence[hi, si, ki] = np.abs(arrays["persistence"] - arrays["target"])[mask].mean()
                curves.append({
                    "dataset": dataset,
                    "model": model,
                    "partition_id": partition,
                    "training_seed": training_seed,
                    "common_window_horizon_pairs": int(common_pairs[hi, si]),
                    "native_model_slope": np.polyfit(np.log(counts), np.log(native_model[hi, si]), 1)[0],
                    "native_persistence_slope": np.polyfit(np.log(counts), np.log(native_persistence[hi, si]), 1)[0],
                    "common_model_slope": np.polyfit(np.log(counts), np.log(common_model[hi, si]), 1)[0],
                    "common_persistence_slope": np.polyfit(np.log(counts), np.log(common_persistence[hi, si]), 1)[0],
                })
        random_seed = 20261024 + 10 * family_index
        family_payloads.append({
            "dataset": dataset,
            "model": model,
            "curve_count": len(hierarchies) * len(seeds),
            "common_window_horizon_pairs_min": int(common_pairs.min()),
            "common_window_horizon_pairs_max": int(common_pairs.max()),
            "native": summarize(counts, native_model, native_persistence, random_seed),
            "common_timestamp": summarize(counts, common_model, common_persistence, random_seed + 3),
        })
        print(f"analyzed {dataset} {model}", flush=True)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix(".json").write_text(json.dumps({
        "protocol": "At each window/horizon, require every N=20 coarse target to be observed; rescore all support cells on those same records.",
        "smoke": args.smoke,
        "n_bootstrap": 5000,
        "families": family_payloads,
    }, indent=2) + "\n", encoding="utf-8")
    with args.output_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    print(f"wrote {len(curves)} curves to {args.output_prefix.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
