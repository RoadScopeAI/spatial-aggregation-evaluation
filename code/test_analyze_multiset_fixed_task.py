import json
import sys

import numpy as np
import pytest

import analyze_multiset_fixed_task as analyzer_module
from analyze_multiset_fixed_task import (
    _crossed_mean_interval,
    _crossed_trend_inference,
    analyze_multiset_fixed_task,
)


def _records():
    records = []
    contexts = [10, 20, 40, 80, 100]
    effects = {"observed": 0.0, "identity": .1, "shuffled": .2, "graph_off": .3}
    for target in range(5):
        for seed in range(3):
            for context in contexts:
                for variant, penalty in effects.items():
                    records.append({
                        "dataset": "toy", "model_kind": "dcrnn", "target_set_id": f"t{target}",
                        "training_seed": seed, "context_nodes": context, "graph_variant": variant,
                        "fixed_target_raw_mae_mph": 2.0 + .01 * target + .005 * seed + penalty,
                        "_source_path": f"{target}-{seed}-{context}-{variant}",
                    })
    return records


def test_multiset_analysis_requires_and_pairs_complete_cube():
    payload = analyze_multiset_fixed_task(_records(), contexts=[10, 20, 40, 80, 100], n_bootstrap=100)
    assert payload["pair_count_per_context"] == 15
    assert payload["complete_curve_count"] == 15
    assert payload["bootstrap_unit"] == "target set and training seed resampled as crossed factors"
    assert payload["n_bootstrap"] == 100
    assert payload["random_seed"] == 0
    assert payload["contrasts"]["graph_off"]["by_context"]["10"]["mean_uplift"] > 0
    assert len(payload["contrasts"]["identity"]["by_context"]["20"]["pair_values"]) == 15
    context = payload["contrasts"]["identity"]["by_context"]["20"]
    assert len(context["paired_records"]) == 15
    assert set(context["target_set_means"]) == {f"t{i}" for i in range(5)}
    assert set(context["seed_means"]) == {"0", "1", "2"}
    assert context["positive_pair_fraction"] == 1.0
    curves = payload["contrasts"]["identity"]["per_target_set_context_curves"]
    assert set(curves) == {f"t{i}" for i in range(5)}
    assert all(set(curve) == {"10", "20", "40", "80", "100"} for curve in curves.values())
    trend = payload["contrasts"]["graph_off"]["crossed_log_context_trend"]
    assert abs(trend["estimate"]) < 1e-12
    assert len(trend["per_target_seed_values"]) == 15
    assert len(trend["leave_one_target_set_out"]) == 5
    assert len(trend["leave_one_seed_out"]) == 3
    assert len(trend["leave_one_context_out"]) == 5
    assert len(trend["paired_records"]) == 15
    assert set(trend["target_set_means"]) == {f"t{i}" for i in range(5)}
    assert set(trend["seed_means"]) == {"0", "1", "2"}
    assert trend["positive_pair_fraction"] == 0.0
    assert trend["negative_pair_fraction"] == 0.0
    assert trend["near_zero_pair_fraction"] == 1.0
    assert trend["sign_tolerance"] == 1e-10


def test_fixed_trend_estimate_is_mean_of_target_seed_trends():
    contexts = [10, 20, 40, 80, 160]
    records = []
    slopes = {(0, 0): -0.2, (0, 1): 0.0, (1, 0): 0.3, (1, 1): 0.7}
    scales = {(0, 0): 1.0, (0, 1): 100.0, (1, 0): 0.01, (1, 1): 10.0}
    for target in range(2):
        for seed in range(2):
            for context in contexts:
                uplift = 0.1 + scales[(target, seed)] * 1e-4 * np.log(context) * slopes[(target, seed)]
                observed = 1.0 - uplift
                for variant, error in (("observed", observed), ("identity", 1.0), ("shuffled", 1.0), ("graph_off", 1.0)):
                    records.append({
                        "dataset": "toy", "model_kind": "dcrnn", "target_set_id": f"t{target}",
                        "training_seed": seed, "context_nodes": context, "graph_variant": variant,
                        "fixed_target_raw_mae_mph": error,
                        "_source_path": f"{target}-{seed}-{context}-{variant}",
                    })
    payload = analyze_multiset_fixed_task(records, contexts=contexts, n_bootstrap=50)
    trend = payload["contrasts"]["graph_off"]["crossed_log_context_trend"]
    assert np.isclose(trend["estimate"], np.mean(trend["per_target_seed_values"]))


def test_multiset_analysis_rejects_missing_pair():
    records = _records()
    records.pop()
    with pytest.raises(ValueError, match="missing=1"):
        analyze_multiset_fixed_task(records, contexts=[10, 20, 40, 80, 100], n_bootstrap=20)



def test_crossed_interval_preserves_target_and_seed_factor_dependence():
    cube = np.arange(8, dtype=float)[:, None] + 2.0 * np.arange(5, dtype=float)[None, :]
    mean, low, high = _crossed_mean_interval(cube, n_bootstrap=5_000, random_seed=7)
    rng = np.random.default_rng(7)
    flat = cube.reshape(-1)
    naive_draws = np.array([
        rng.choice(flat, size=len(flat), replace=True).mean()
        for _ in range(5_000)
    ])
    naive_width = float(np.quantile(naive_draws, .975) - np.quantile(naive_draws, .025))
    assert low < mean < high
    assert high - low > 2.0 * naive_width

def test_multiset_analysis_is_exactly_repeatable_for_declared_seed():
    kwargs = {
        "contexts": [10, 20, 40, 80, 100],
        "n_bootstrap": 250,
        "random_seed": 73,
    }
    first = analyze_multiset_fixed_task(_records(), **kwargs)
    second = analyze_multiset_fixed_task(_records(), **kwargs)
    assert first == second
    assert first["random_seed"] == 73

def test_cli_forwards_bootstrap_count_and_random_seed(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(analyzer_module, "load_records", lambda *args, **kwargs: [])

    def fake_analyze(records, **kwargs):
        captured.update(kwargs)
        return {"ok": True, **kwargs}

    monkeypatch.setattr(analyzer_module, "analyze_multiset_fixed_task", fake_analyze)
    output = tmp_path / "analysis.json"
    monkeypatch.setattr(sys, "argv", [
        "analyze_multiset_fixed_task.py", "--results-dir", str(tmp_path),
        "--dataset", "METR-LA", "--model", "dcrnn",
        "--contexts", "20", "40", "80", "160", "207",
        "--bootstrap", "123", "--random-seed", "88", "--output", str(output),
    ])
    analyzer_module.main()
    assert captured == {
        "contexts": [20, 40, 80, 160, 207],
        "n_bootstrap": 123,
        "random_seed": 88,
    }
    assert json.loads(output.read_text(encoding="utf-8"))["random_seed"] == 88

def test_crossed_trend_interval_preserves_target_and_seed_factor_dependence():
    log_context = np.log(np.array([10, 20, 40, 80, 160], dtype=float))
    target_effect = 0.02 * np.arange(8, dtype=float)
    seed_effect = 0.03 * np.arange(5, dtype=float)
    slope_matrix = target_effect[:, None] + seed_effect[None, :]
    cube = 0.1 + slope_matrix[:, :, None] * log_context[None, None, :]
    payload = _crossed_trend_inference(
        log_context,
        cube,
        n_bootstrap=5_000,
        random_seed=19,
    )
    rng = np.random.default_rng(19)
    flat = slope_matrix.reshape(-1)
    naive_draws = np.array([
        rng.choice(flat, size=len(flat), replace=True).mean()
        for _ in range(5_000)
    ])
    naive_width = float(np.quantile(naive_draws, .975) - np.quantile(naive_draws, .025))
    crossed_width = payload["ci_high"] - payload["ci_low"]
    assert np.isclose(payload["estimate"], slope_matrix.mean())
    assert payload["ci_low"] < payload["estimate"] < payload["ci_high"]
    assert crossed_width > 1.5 * naive_width
