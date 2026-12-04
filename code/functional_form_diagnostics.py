"""Common-error-scale diagnostics for descriptive support curves.

Power, linear, and logarithmic forms are fitted and scored on the original
metric scale.  This avoids comparing a log-space residual criterion for one
form with an original-space criterion for another.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from experiment_manifest import HIERARCHIES, SUPPORTS, TRAINING_SEEDS
from result_collection import filter_records, hierarchical_metric_cube, load_result_records


FORM_NAMES = ("power", "linear", "logarithmic")


def _validate(node_counts: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(node_counts, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or len(x) < 4:
        raise ValueError("aligned one-dimensional curves with at least four supports are required")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("positive finite support counts and metric values are required")
    return x, y


def _fit_predictions(name: str, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[float]]:
    if name == "power":
        log_slope, log_intercept = np.polyfit(np.log(x), np.log(y), 1)
        initial = np.array([float(np.exp(log_intercept)), float(log_slope)])

        def residual(params: np.ndarray) -> np.ndarray:
            return params[0] * np.power(x, params[1]) - y

        result = least_squares(residual, initial, bounds=([0.0, -5.0], [np.inf, 5.0]))
        params = result.x
        prediction = params[0] * np.power(x, params[1])
    elif name == "linear":
        slope, intercept = np.polyfit(x, y, 1)
        params = np.array([intercept, slope])
        prediction = intercept + slope * x
    elif name == "logarithmic":
        slope, intercept = np.polyfit(np.log(x), y, 1)
        params = np.array([intercept, slope])
        prediction = intercept + slope * np.log(x)
    else:
        raise ValueError(f"unsupported form: {name}")
    return prediction, [float(value) for value in params]


def fit_common_scale_forms(node_counts: np.ndarray, values: np.ndarray) -> dict:
    """Fit candidate forms and compute every criterion on the native y scale."""
    x, y = _validate(node_counts, values)
    n, parameter_count = len(y), 2
    fits = {}
    for name in FORM_NAMES:
        prediction, parameters = _fit_predictions(name, x, y)
        residuals = y - prediction
        rss = float(np.dot(residuals, residuals))
        protected_rss = max(rss, np.finfo(np.float64).tiny)
        aic = float(n * np.log(protected_rss / n) + 2 * parameter_count)
        aicc = float(aic + 2 * parameter_count * (parameter_count + 1) / (n - parameter_count - 1))
        fits[name] = {
            "parameters": parameters,
            "predictions": prediction.tolist(),
            "residuals": residuals.tolist(),
            "rss_native_scale": rss,
            "rmse_native_scale": float(np.sqrt(rss / n)),
            "aic_native_scale": aic,
            "aicc_native_scale": aicc,
        }
    best_aic = min(item["aic_native_scale"] for item in fits.values())
    best_aicc = min(item["aicc_native_scale"] for item in fits.values())
    for item in fits.values():
        item["delta_aic"] = float(item["aic_native_scale"] - best_aic)
        item["delta_aicc"] = float(item["aicc_native_scale"] - best_aicc)
    return {
        "criterion_scale": "original metric scale",
        "support_count": n,
        "fits": fits,
    }


def summarize_form_selection(per_curve: list[dict]) -> tuple[dict, dict, dict]:
    if not per_curve:
        raise ValueError("at least one complete curve is required")
    delta_aic_summary = {}
    delta_aicc_summary = {}
    winner_counts = {form: 0 for form in FORM_NAMES}
    for row in per_curve:
        winner = min(FORM_NAMES, key=lambda form: row["fits"][form]["aicc_native_scale"])
        winner_counts[winner] += 1
    for form in FORM_NAMES:
        for criterion, destination in (
            ("delta_aic", delta_aic_summary),
            ("delta_aicc", delta_aicc_summary),
        ):
            values = np.asarray([row["fits"][form][criterion] for row in per_curve])
            destination[form] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
            }
    return delta_aic_summary, delta_aicc_summary, winner_counts


def analyze_family(records: list[dict], dataset: str, model: str, metric: str = "raw_mae_equal") -> dict:
    partitions = [f"nested_agglomerative_j{jitter:.3f}_h{seed}" for seed, jitter in HIERARCHIES]
    supports = list(SUPPORTS[dataset])
    seeds = list(TRAINING_SEEDS)
    selected = filter_records(
        records, dataset=dataset, model_kind=model, graph_variant="observed", aggregation="mean",
    )
    cube = hierarchical_metric_cube(selected, metric, supports, partitions, seeds)
    per_curve = []
    for hierarchy_index, partition in enumerate(partitions):
        for seed_index, seed in enumerate(seeds):
            diagnostic = fit_common_scale_forms(np.asarray(supports), cube[hierarchy_index, seed_index])
            per_curve.append({"partition_id": partition, "training_seed": seed, **diagnostic})
    central = fit_common_scale_forms(np.asarray(supports), cube.mean(axis=(0, 1)))
    delta_summary, delta_aicc_summary, aicc_winner_counts = summarize_form_selection(per_curve)
    return {
        "dataset": dataset,
        "model_kind": model,
        "metric": metric,
        "support_counts": supports,
        "curve_count": len(per_curve),
        "criterion_scale": "original metric scale",
        "central_curve": central,
        "per_curve": per_curve,
        "delta_aic_summary": delta_summary,
        "delta_aicc_summary": delta_aicc_summary,
        "aicc_winner_counts": aicc_winner_counts,
    }


def analyze_all(records: list[dict], metric: str = "raw_mae_equal") -> dict:
    return {
        "analysis_type": "common_native_error_scale_functional_form_diagnostics",
        "metric": metric,
        "families": [
            analyze_family(records, dataset, model, metric)
            for dataset in SUPPORTS
            for model in ("dcrnn", "gwn")
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--metric", default="raw_mae_equal")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = [record for directory in args.results_dir for record in load_result_records(directory)]
    payload = analyze_all(records, args.metric)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"families": len(payload["families"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
