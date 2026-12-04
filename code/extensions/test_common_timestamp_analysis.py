from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from common_timestamp_analysis import FAMILIES


def test_smoke_analysis_on_synthetic_curves(tmp_path: Path) -> None:
    results_root = tmp_path / "results"
    for dataset, model, directory_name, full_support in FAMILIES:
        directory = results_root / directory_name
        directory.mkdir(parents=True)
        for support in (20, 40, 80, 160, full_support):
            stem = f"{dataset}_nested_agglomerative_j0.000_h0_{model}_observed_k{support}_seed0"
            shape = (2, 3, support)
            target = np.zeros(shape, dtype=np.float32)
            prediction = np.full(shape, support, dtype=np.float32)
            persistence = np.full(shape, 2 * support, dtype=np.float32)
            mask = np.ones(shape, dtype=bool)
            mask[0, 0, :] = False
            (directory / f"{stem}.result.json").write_text(json.dumps({
                "raw_mae_equal": support,
                "persistence_mae_equal": 2 * support,
            }))
            (directory / f"{stem}.audit.json").write_text("{}")
            (directory / f"{stem}.history.json").write_text("{}")
            np.savez_compressed(
                directory / f"{stem}.prediction.npz",
                prediction=prediction,
                target=target,
                persistence=persistence,
                target_observed=mask,
                target_start_indices=np.array([12, 13], dtype=np.int64),
            )
    output = tmp_path / "common"
    subprocess.run([
        sys.executable,
        str(Path(__file__).with_name("common_timestamp_analysis.py")),
        "--results-root", str(results_root),
        "--output-prefix", str(output),
        "--smoke",
    ], check=True)
    payload = json.loads(output.with_suffix(".json").read_text())
    assert len(payload["families"]) == 4
    for family in payload["families"]:
        assert family["curve_count"] == 1
        assert family["common_window_horizon_pairs_min"] == 5
        assert family["common_window_horizon_pairs_max"] == 5
        assert np.isclose(family["common_timestamp"]["model_slope"], 1.0)
        assert np.isclose(family["common_timestamp"]["persistence_slope"], 1.0)
        assert np.isclose(family["common_timestamp"]["model_minus_persistence"], 0.0)
